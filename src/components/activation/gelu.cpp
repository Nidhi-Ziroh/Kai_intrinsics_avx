#include "gelu.hpp"

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/simd/dispatcher.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <vector>

namespace gelu_shared {

    inline auto scalar_gelu(const float x) noexcept -> float
    {
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float u  = GELU::K * (x + (GELU::COEFF_C * x3));
        return GELU::HALF * x * (GELU::ONE + std::tanh(u));
    }

    // GELU(x) = 0.5 * x * (1 + tanh(K * (x + C * x³)))
    // All SIMD operations are abstracted through Ops so the same kernel
    // compiles for both AVX-512 (x86) and NEON (ARM).
    template <class Ops>
    [[nodiscard]] inline auto gelu_kernel(typename Ops::vec_type x) noexcept ->
        typename Ops::vec_type
    {
        const auto vk    = Ops::set1(GELU::K);
        const auto vc    = Ops::set1(GELU::COEFF_C);
        const auto vhalf = Ops::set1(GELU::HALF);
        const auto vone  = Ops::set1(GELU::ONE);

        const auto x2 = Ops::mul(x, x);
        const auto x3 = Ops::mul(x2, x);
        const auto u  = Ops::mul(vk, Ops::fma(vc, x3, x)); // k*(x + c*x³)
        const auto t  = Ops::tanh(u);
        return Ops::mul(vhalf, Ops::mul(x, Ops::add(vone, t))); // 0.5*x*(1+tanh(u))
    }

    template <class Ops>
    inline auto process_row_float(std::span<float> row_span, const std::size_t active) noexcept
        -> void
    {
        const std::size_t stride = Ops::FP32_LANE_WIDTH;
        const std::size_t end    = active - (active % stride);
        std::size_t col_index    = 0U;

        for (; col_index < end; col_index += stride)
        {
            auto chunk = row_span.subspan(col_index, stride);
            Ops::store(chunk.data(), gelu_kernel<Ops>(Ops::load(chunk.data())));
        }
        for (; col_index < active; ++col_index)
        {
            row_span[col_index] = scalar_gelu(row_span[col_index]);
        }
    }

    template <class Ops>
    inline auto process_row_bf16(std::span<__bf16> row_span, const std::size_t active) noexcept
        -> void
    {
        const std::size_t stride       = Ops::FP32_LANE_WIDTH;
        const std::size_t vector_limit = active - (active % stride);
        std::size_t col_index          = 0U;

        for (; col_index < vector_limit; col_index += stride)
        {
            auto bf16_chunk = row_span.subspan(col_index, stride);
            std::vector<float> fp32(stride);
            for (std::size_t i = 0U; i < stride; ++i)
            {
                fp32[i] = Ops::scalar_to_float(bf16_chunk[i]);
            }
            Ops::store(fp32.data(), gelu_kernel<Ops>(Ops::load(fp32.data())));
            for (std::size_t i = 0U; i < stride; ++i)
            {
                bf16_chunk[i] = Ops::scalar_to_bf16(fp32[i]);
            }
        }
        for (; col_index < active; ++col_index)
        {
            const float f       = Ops::scalar_to_float(row_span[col_index]);
            row_span[col_index] = Ops::scalar_to_bf16(scalar_gelu(f));
        }
    }

} // namespace gelu_shared

// float overloads
auto GELU::apply(basic::matrix_view<float, row_major> mat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t row_count = mat.rows();
    const std::size_t col_count = mat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_span = mat.ith_row(row_index);
        gelu_shared::process_row_float<simd::dispatch::default_fp32_ops>(row_span, col_count);
    }

    return {};
}

auto GELU::apply(tiled::matrix_view<float, row_major, row_major> tmat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t row_count = tmat.rows();
    const std::size_t col_count = tmat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_tiles               = tmat.ith_row(row_index);
        std::size_t used             = 0U;
        const std::size_t tile_count = row_tiles.chunk_count();

        for (std::size_t tile_idx = 0U; tile_idx < tile_count; ++tile_idx)
        {
            auto tile_span               = row_tiles.chunk(tile_idx);
            const std::size_t tile_width = tile_span.size();
            if (used >= col_count) { break; }

            const std::size_t remaining = col_count - used;
            const std::size_t active    = std::min(remaining, tile_width);

            gelu_shared::process_row_float<simd::dispatch::default_fp32_ops>(tile_span, active);

            used += tile_width;
        }
    }

    return {};
}

// __bf16 overloads
auto GELU::apply(basic::matrix_view<__bf16, row_major> mat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t row_count = mat.rows();
    const std::size_t col_count = mat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_span = mat.ith_row(row_index);
        gelu_shared::process_row_bf16<simd::dispatch::default_bf16_ops>(row_span, col_count);
    }

    return {};
}

auto GELU::apply(tiled::matrix_view<__bf16, row_major, row_major> tmat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t row_count = tmat.rows();
    const std::size_t col_count = tmat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_tiles               = tmat.ith_row(row_index);
        std::size_t used             = 0U;
        const std::size_t tile_count = row_tiles.chunk_count();

        for (std::size_t tile_idx = 0U; tile_idx < tile_count; ++tile_idx)
        {
            auto tile_span               = row_tiles.chunk(tile_idx);
            const std::size_t tile_width = tile_span.size();
            if (used >= col_count) { break; }

            const std::size_t remaining = col_count - used;
            const std::size_t active    = std::min(remaining, tile_width);

            gelu_shared::process_row_bf16<simd::dispatch::default_bf16_ops>(tile_span, active);

            used += tile_width;
        }
    }

    return {};
}

auto GELU::apply(std::vector<tiled::row_row_major_numa_bf16>& buffer) noexcept
    -> std::expected<void, error_type>
{
    for (std::size_t p = 0; p < model_planner::partition::input_x_parts; ++p)
    {
        auto result = GELU::apply(buffer[p].view());
        if (!result.has_value()) { return result; }
    }
    return {};
}
