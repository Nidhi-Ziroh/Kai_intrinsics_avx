#pragma once

#include "core/kernel/row_ops.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/simd/dispatcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <print>
#include <span>
#include <vector>

namespace kernel {

    [[gnu::always_inline]]
    inline auto col_absmax_bf16(const __bf16* __restrict__ src, std::size_t num_rows) -> float
    {
        using dp = simd::dispatch::default_bf16_ops;

        auto maxv_lo  = dp::zero();
        auto maxv_hi  = dp::zero();
        std::size_t i = 0;

        for (; i + dp::BF16_LANE_WIDTH <= num_rows; i += dp::BF16_LANE_WIDTH)
        {
            const auto [lo, hi] = dp::split_bf16(dp::load_bf16_raw(src + i));

            maxv_lo = dp::max(maxv_lo, dp::abs(dp::bf16_to_f32(lo)));
            maxv_hi = dp::max(maxv_hi, dp::abs(dp::bf16_to_f32(hi)));
        }

        maxv_lo          = dp::max(maxv_lo, maxv_hi);
        float scalar_max = dp::reduce_max(maxv_lo);

        for (; i < num_rows; ++i)
        {
            scalar_max = std::max(scalar_max, std::abs(dp::scalar_to_float(src[i])));
        }

        return scalar_max;
    }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

    [[gnu::always_inline]]
    inline void quantize_col_bf16_to_int8(
        std::int8_t* __restrict__ dst,
        const __bf16* __restrict__ src,
        std::size_t num_rows,
        float inv_scale)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto inv_sc    = dp::set1(inv_scale);
        const auto pos_bound = dp::set1(127.0F);
        const auto neg_bound = dp::set1(-127.0F);

        std::size_t i = 0;
        for (; i + dp::BF16_LANE_WIDTH <= num_rows; i += dp::BF16_LANE_WIDTH)
        {
            const auto [lo, hi] = dp::split_bf16(dp::load_bf16_raw(src + i));

            auto f_lo = dp::mul(dp::bf16_to_f32(lo), inv_sc);
            f_lo      = dp::max(dp::min(f_lo, pos_bound), neg_bound);
            dp::store_i8_saturate(dst + i, dp::cvt_f32_i32(f_lo));

            auto f_hi = dp::mul(dp::bf16_to_f32(hi), inv_sc);
            f_hi      = dp::max(dp::min(f_hi, pos_bound), neg_bound);
            dp::store_i8_saturate(dst + i + dp::FP32_LANE_WIDTH, dp::cvt_f32_i32(f_hi));
        }

        for (; i < num_rows; ++i)
        {
            auto val = dp::scalar_to_float(src[i]) * inv_scale;
            val      = std::clamp(val, -127.0F, 127.0F);
            dst[i]   = static_cast<std::uint8_t>(static_cast<std::int8_t>(std::lroundf(val)));
        }
    }

    inline void quantize_abs_max(
        basic::col_major_numa_int8& destination,
        std::span<float> scale,
        basic::col_major_numa_bf16& source)
    {
        const auto num_cols = source.cols();
        const auto num_rows = source.rows();
        for (std::size_t j = 0; j < num_cols; ++j)
        {
            const auto src_col = source.jth_col(j);
            auto dst_col       = destination.jth_col(j);

            const float absmax = col_absmax_bf16(src_col.data(), num_rows);
            scale[j]           = absmax / 127.0F;

            const float inv_scale = (absmax > 0.0F) ? 127.0F / absmax : 0.0F;
            quantize_col_bf16_to_int8(dst_col.data(), src_col.data(), num_rows, inv_scale);
        }
    }

    inline void quantize_abs_max(
        basic::matrix_view<std::int8_t, row_major> destination,
        std::span<float> scale,
        basic::matrix_view<__bf16, row_major> source)
    {
        const auto num_cols = source.cols();
        const auto num_rows = source.rows();
        for (std::size_t r = 0; r < num_rows; ++r)
        {
            const auto src_row = source.ith_row(r);
            auto dst_col       = destination.ith_row(r);

            const float absmax = col_absmax_bf16(src_row.data(), num_cols);
            scale[r]           = absmax / 127.0F;

            const float inv_scale = (absmax > 0.0F) ? 127.0F / absmax : 0.0F;
            quantize_col_bf16_to_int8(dst_col.data(), src_row.data(), num_cols, inv_scale);
        }
    }

    inline auto quantize_abs_max(
        basic::matrix_view<std::int8_t, row_major> destination,
        basic::matrix_view<__bf16, row_major> source) -> float
    {
        const auto num_cols = source.cols();

        const auto src_col = source.ith_row(0);
        auto dst_col       = destination.ith_row(0);

        const float absmax    = col_absmax_bf16(src_col.data(), num_cols);
        const float scale     = absmax / 127.0F;
        const float inv_scale = (absmax > 0.0F) ? 127.0F / absmax : 0.0F;
        quantize_col_bf16_to_int8(dst_col.data(), src_col.data(), num_cols, inv_scale);

        return scale;
    }
    inline auto quantize_abs_max(std::span<std::int8_t> destination, std::span<__bf16> source)
        -> float
    {
        const auto num_cols = source.size();

        const float absmax = col_absmax_bf16(source.data(), num_cols);
        const float scale  = absmax / 127.0F;

        const float inv_scale = (absmax > 0.0F) ? 127.0F / absmax : 0.0F;
        quantize_col_bf16_to_int8(destination.data(), source.data(), num_cols, inv_scale);

        return scale;
    }
    inline auto
    quantize_abs_max(std::span<std::int8_t> destination, std::span<__bf16> source, float absmax)
        -> float
    {
        const auto num_cols = source.size();

        const float scale = absmax / 127.0F;

        const float inv_scale = (absmax > 0.0F) ? 127.0F / absmax : 0.0F;
        quantize_col_bf16_to_int8(destination.data(), source.data(), num_cols, inv_scale);

        return scale;
    }

    [[gnu::always_inline]]
    inline void dequantize_row_int32_to_bf16(
        __bf16* __restrict__ dst,
        const std::int32_t* __restrict__ src,
        const float* __restrict__ scale_b,
        std::size_t num_cols,
        float scale_a)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto sa_vec = dp::set1(scale_a);
        std::size_t n     = 0;
        for (; n + dp::FP32_LANE_WIDTH <= num_cols; n += dp::FP32_LANE_WIDTH)
        {
            const auto fp32_vec = dp::cvt_i32_f32(dp::load_i32(src + n));
            const auto sb_vec   = dp::load(scale_b + n);
            const auto result   = dp::mul(dp::mul(fp32_vec, sa_vec), sb_vec);

            dp::store_bf16(dst + n, dp::f32_to_bf16(result));
        }

        for (; n < num_cols; ++n)
        {
            dst[n] = dp::scalar_to_bf16(static_cast<float>(src[n]) * scale_a * scale_b[n]);
        }
    }
    [[gnu::always_inline]]
    inline void dequantize_row(
        float* __restrict__ dst,
        const std::int32_t* __restrict__ src,
        const float* __restrict__ scale_b,
        std::size_t num_cols,
        float scale_a)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto sa_vec = dp::set1(scale_a);
        std::size_t n     = 0;
        for (; n + dp::FP32_LANE_WIDTH <= num_cols; n += dp::FP32_LANE_WIDTH)
        {
            const auto fp32_vec = dp::cvt_i32_f32(dp::load_i32(src + n));
            const auto sb_vec   = dp::load(scale_b + n);
            const auto result   = dp::mul(dp::mul(fp32_vec, sa_vec), sb_vec);

            dp::store(dst + n, result);
        }

        for (; n < num_cols; ++n) { dst[n] = (static_cast<float>(src[n]) * scale_a * scale_b[n]); }
    }

    inline void dequantize_matmul_result(
        basic::matrix_view<__bf16, row_major> destination,
        const basic::matrix_view<int32_t, row_major> source,
        std::span<float> scale_a,
        std::span<float> scale_b)
    {
        const auto num_rows = source.rows();
        const auto num_cols = source.cols();
        for (std::size_t m = 0; m < num_rows; ++m)
        {
            const auto src_row = source.ith_row(m);
            auto dst_row       = destination.ith_row(m);

            dequantize_row_int32_to_bf16(
                dst_row.data(),
                src_row.data(),
                scale_b.data(),
                num_cols,
                scale_a[m]);
        }
    }
    [[maybe_unused]] inline void dequantize_matmul_result_merge_out(
        basic::matrix_view<__bf16, row_major> destination,
        const basic::matrix_view<int32_t, row_major> source,
        std::span<float> scale_a,
        std::span<float> scale_b,
        std::size_t out_merging_ptr)
    {
        const auto num_rows = source.rows();
        const auto num_cols = source.cols();
        for (std::size_t m = 0; m < num_rows; ++m)
        {
            const auto src_row = source.ith_row(m);
            auto dst_row       = destination.ith_row(m).subspan(out_merging_ptr, src_row.size());

            dequantize_row_int32_to_bf16(
                dst_row.data(),
                src_row.data(),
                scale_b.data(),
                num_cols,
                scale_a[m]);
        }
    }

    inline void dequantize_matmul_result_row(
        std::span<__bf16> destination,
        const std::span<int32_t> source,
        float scale_a,
        std::span<float> scale_b)
    {
        const auto num_cols = source.size();

        dequantize_row_int32_to_bf16(
            destination.data(),
            source.data(),
            scale_b.data(),
            num_cols,
            scale_a);
    }
#endif
} // namespace kernel
