#include "silu.hpp"

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/simd/dispatcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <vector>

namespace silu_shared {

    inline auto scalar_silu(const float x) noexcept -> float
    {
        return x / (SiLU::ONE + std::exp(-x));
    }

    // SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    template <class Ops>
    [[nodiscard]] inline auto silu_kernel(typename Ops::vec_type x) noexcept ->
        typename Ops::vec_type
    {
        const auto vzero = Ops::zero();
        const auto vone  = Ops::set1(SiLU::ONE);
        const auto neg_x = Ops::sub(vzero, x);  // -x
        const auto e     = Ops::exp(neg_x);     // exp(-x)
        const auto den   = Ops::add(vone, e);   // 1 + exp(-x)
        const auto sig   = Ops::div(vone, den); // sigmoid(x)
        return Ops::mul(x, sig);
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
            Ops::store(chunk.data(), silu_kernel<Ops>(Ops::load(chunk.data())));
        }
        for (; col_index < active; ++col_index)
        {
            row_span[col_index] = scalar_silu(row_span[col_index]);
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
            Ops::store(fp32.data(), silu_kernel<Ops>(Ops::load(fp32.data())));
            for (std::size_t i = 0U; i < stride; ++i)
            {
                bf16_chunk[i] = Ops::scalar_to_bf16(fp32[i]);
            }
        }
        for (; col_index < active; ++col_index)
        {
            const float f       = Ops::scalar_to_float(row_span[col_index]);
            row_span[col_index] = Ops::scalar_to_bf16(scalar_silu(f));
        }
    }

} // namespace silu_shared

// float overloads
auto SiLU::apply(basic::matrix_view<float, row_major> mat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t row_count = mat.rows();
    const std::size_t col_count = mat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t ri = 0U; ri < row_count; ++ri)
    {
        auto row_span = mat.ith_row(ri);
        silu_shared::process_row_float<simd::dispatch::default_fp32_ops>(row_span, col_count);
    }

    return {};
}

auto SiLU::apply(tiled::matrix_view<float, row_major, row_major> tmat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t rows = tmat.rows();
    const std::size_t cols = tmat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t ri = 0U; ri < rows; ++ri)
    {
        auto row_tiles               = tmat.ith_row(ri);
        std::size_t used             = 0U;
        const std::size_t tile_count = row_tiles.chunk_count();

        for (std::size_t ti = 0U; ti < tile_count && used < cols; ++ti)
        {
            auto tile_span           = row_tiles.chunk(ti);
            const std::size_t cap    = tile_span.size();
            const std::size_t active = std::min(cols - used, cap);

            silu_shared::process_row_float<simd::dispatch::default_fp32_ops>(tile_span, active);
            used += cap;
        }
    }

    return {};
}

// bf16 overloads
auto SiLU::apply(basic::matrix_view<__bf16, row_major> mat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t rows = mat.rows();
    const std::size_t cols = mat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t ri = 0U; ri < rows; ++ri)
    {
        auto row_span = mat.ith_row(ri);
        silu_shared::process_row_bf16<simd::dispatch::default_bf16_ops>(row_span, cols);
    }

    return {};
}

auto SiLU::apply(tiled::matrix_view<__bf16, row_major, row_major> tmat) noexcept
    -> std::expected<void, error_type>
{
    const std::size_t rows = tmat.rows();
    const std::size_t cols = tmat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t ri = 0U; ri < rows; ++ri)
    {
        auto row_tiles               = tmat.ith_row(ri);
        std::size_t used             = 0U;
        const std::size_t tile_count = row_tiles.chunk_count();

        for (std::size_t ti = 0U; ti < tile_count && used < cols; ++ti)
        {
            auto tile_span           = row_tiles.chunk(ti);
            const std::size_t cap    = tile_span.size();
            const std::size_t active = std::min(cols - used, cap);

            silu_shared::process_row_bf16<simd::dispatch::default_bf16_ops>(tile_span, active);
            used += cap;
        }
    }

    return {};
}
