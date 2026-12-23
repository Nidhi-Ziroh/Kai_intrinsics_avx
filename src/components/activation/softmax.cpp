#include "softmax.hpp"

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
#include <limits>
#include <span>
#include <vector>

namespace softmax_shared {

    inline auto row_max_float(std::span<float> row_span, const std::size_t active) noexcept -> float
    {
        float max_value = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0U; i < active; ++i) { max_value = std::max(row_span[i], max_value); }
        return max_value;
    }

    inline auto row_sum_float(std::span<float> row_span, const std::size_t active) noexcept -> float
    {
        float sum = 0.0F;
        for (std::size_t i = 0U; i < active; ++i) { sum += row_span[i]; }
        return sum;
    }

    // e^(x - max) in-place, vectorised via Ops
    template <class Ops>
    inline auto row_exp_shift_float(
        std::span<float> row_span,
        const std::size_t active,
        const float max_value) noexcept -> void
    {
        const std::size_t stride = Ops::FP32_LANE_WIDTH;
        const std::size_t end    = active - (active % stride);
        const auto vmax          = Ops::set1(max_value);
        std::size_t col_index    = 0U;

        for (; col_index < end; col_index += stride)
        {
            auto chunk     = row_span.subspan(col_index, stride);
            const auto x   = Ops::load(chunk.data());
            const auto adj = Ops::sub(x, vmax);      // x - max
            Ops::store(chunk.data(), Ops::exp(adj)); // exp(x - max)
        }
        for (; col_index < active; ++col_index)
        {
            row_span[col_index] = std::exp(row_span[col_index] - max_value);
        }
    }

    // e_i / sum in-place, vectorised via Ops
    template <class Ops>
    inline auto row_normalize_float(
        std::span<float> row_span,
        const std::size_t active,
        const float inv_sum) noexcept -> void
    {
        const std::size_t stride = Ops::FP32_LANE_WIDTH;
        const std::size_t end    = active - (active % stride);
        const auto vinv          = Ops::set1(inv_sum);
        std::size_t col_index    = 0U;

        for (; col_index < end; col_index += stride)
        {
            auto chunk = row_span.subspan(col_index, stride);
            Ops::store(chunk.data(), Ops::mul(Ops::load(chunk.data()), vinv));
        }
        for (; col_index < active; ++col_index) { row_span[col_index] *= inv_sum; }
    }

    // Convert a bf16 span to float using scalar ops (portable across architectures)
    template <class Ops>
    inline auto bf16_to_float_row(std::span<const __bf16> src, std::span<float> dst) noexcept
        -> void
    {
        for (std::size_t i = 0U; i < src.size(); ++i) { dst[i] = Ops::scalar_to_float(src[i]); }
    }

    template <class Ops>
    inline auto float_to_bf16_row(std::span<const float> src, std::span<__bf16> dst) noexcept
        -> void
    {
        for (std::size_t i = 0U; i < src.size(); ++i) { dst[i] = Ops::scalar_to_bf16(src[i]); }
    }

} // namespace softmax_shared

// float overloads
auto Softmax::apply(basic::matrix_view<float, row_major> mat) noexcept
    -> std::expected<void, error_type>
{
    using Ops = simd::dispatch::default_fp32_ops;

    const std::size_t row_count = mat.rows();
    const std::size_t col_count = mat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_span         = mat.ith_row(row_index);
        const float max_value = softmax_shared::row_max_float(row_span, col_count);

        softmax_shared::row_exp_shift_float<Ops>(row_span, col_count, max_value);

        const float inv_sum = 1.0F / softmax_shared::row_sum_float(row_span, col_count);
        softmax_shared::row_normalize_float<Ops>(row_span, col_count, inv_sum);
    }

    return {};
}

auto Softmax::apply(tiled::matrix_view<float, row_major, row_major> tmat) noexcept
    -> std::expected<void, error_type>
{
    using Ops = simd::dispatch::default_fp32_ops;

    const std::size_t row_count = tmat.rows();
    const std::size_t col_count = tmat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_tiles               = tmat.ith_row(row_index);
        const std::size_t tile_count = row_tiles.chunk_count();
        std::size_t used             = 0U;
        float max_value              = -std::numeric_limits<float>::infinity();

        // Pass 1: max
        for (std::size_t ti = 0U; ti < tile_count && used < col_count; ++ti)
        {
            auto tile           = row_tiles.chunk(ti);
            const std::size_t a = std::min(col_count - used, tile.size());
            max_value           = std::max(max_value, softmax_shared::row_max_float(tile, a));
            used += tile.size();
        }

        // Pass 2: exp(x - max)
        row_tiles = tmat.ith_row(row_index);
        used      = 0U;
        for (std::size_t ti = 0U; ti < tile_count && used < col_count; ++ti)
        {
            auto tile           = row_tiles.chunk(ti);
            const std::size_t a = std::min(col_count - used, tile.size());
            softmax_shared::row_exp_shift_float<Ops>(tile, a, max_value);
            used += tile.size();
        }

        // Pass 3: sum
        row_tiles = tmat.ith_row(row_index);
        used      = 0U;
        float sum = 0.0F;
        for (std::size_t ti = 0U; ti < tile_count && used < col_count; ++ti)
        {
            auto tile           = row_tiles.chunk(ti);
            const std::size_t a = std::min(col_count - used, tile.size());
            sum += softmax_shared::row_sum_float(tile, a);
            used += tile.size();
        }

        // Pass 4: normalize
        row_tiles           = tmat.ith_row(row_index);
        used                = 0U;
        const float inv_sum = 1.0F / sum;
        for (std::size_t ti = 0U; ti < tile_count && used < col_count; ++ti)
        {
            auto tile           = row_tiles.chunk(ti);
            const std::size_t a = std::min(col_count - used, tile.size());
            softmax_shared::row_normalize_float<Ops>(tile, a, inv_sum);
            used += tile.size();
        }
    }

    return {};
}

// __bf16 overloads — convert row to float, apply softmax, convert back
auto Softmax::apply(basic::matrix_view<__bf16, row_major> mat) noexcept
    -> std::expected<void, error_type>
{
    using Ops = simd::dispatch::default_bf16_ops;

    const std::size_t row_count = mat.rows();
    const std::size_t col_count = mat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        auto row_span = mat.ith_row(row_index);
        std::vector<float> fp32_row(col_count);
        auto fp32_span = std::span<float>(fp32_row);

        softmax_shared::bf16_to_float_row<Ops>(row_span, fp32_span);

        const float max_value = softmax_shared::row_max_float(fp32_span, col_count);
        softmax_shared::row_exp_shift_float<simd::dispatch::default_fp32_ops>(
            fp32_span,
            col_count,
            max_value);
        const float inv_sum = 1.0F / softmax_shared::row_sum_float(fp32_span, col_count);
        softmax_shared::row_normalize_float<simd::dispatch::default_fp32_ops>(
            fp32_span,
            col_count,
            inv_sum);

        softmax_shared::float_to_bf16_row<Ops>(fp32_span, row_span);
    }

    return {};
}

auto Softmax::apply(tiled::matrix_view<__bf16, row_major, row_major> tmat) noexcept
    -> std::expected<void, error_type>
{
    using Ops   = simd::dispatch::default_bf16_ops;
    using FpOps = simd::dispatch::default_fp32_ops;

    const std::size_t row_count = tmat.rows();
    const std::size_t col_count = tmat.cols();

#pragma omp parallel for schedule(static)
    for (std::size_t row_index = 0U; row_index < row_count; ++row_index)
    {
        std::vector<float> fp32_row(col_count);
        auto fp32_span = std::span<float>(fp32_row);

        // bf16 -> float
        auto row_tiles               = tmat.ith_row(row_index);
        const std::size_t tile_count = row_tiles.chunk_count();
        std::size_t used             = 0U;

        for (std::size_t ti = 0U; ti < tile_count && used < col_count; ++ti)
        {
            auto tile           = std::span<__bf16>(row_tiles.chunk(ti));
            const std::size_t a = std::min(col_count - used, tile.size());
            softmax_shared::bf16_to_float_row<Ops>(tile.subspan(0, a), fp32_span.subspan(used, a));
            used += tile.size();
        }

        const float max_value = softmax_shared::row_max_float(fp32_span, col_count);
        softmax_shared::row_exp_shift_float<FpOps>(fp32_span, col_count, max_value);
        const float inv_sum = 1.0F / softmax_shared::row_sum_float(fp32_span, col_count);
        softmax_shared::row_normalize_float<FpOps>(fp32_span, col_count, inv_sum);

        // float -> bf16
        row_tiles = tmat.ith_row(row_index);
        used      = 0U;

        for (std::size_t ti = 0U; ti < tile_count && used < col_count; ++ti)
        {
            auto tile           = std::span<__bf16>(row_tiles.chunk(ti));
            const std::size_t a = std::min(col_count - used, tile.size());
            softmax_shared::float_to_bf16_row<Ops>(fp32_span.subspan(used, a), tile.subspan(0, a));
            used += tile.size();
        }
    }

    return {};
}
