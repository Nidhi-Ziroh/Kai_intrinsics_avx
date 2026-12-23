#pragma once

#include "core/simd/dispatcher.hpp"
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace kernel {

    inline void apply_rope_half_split(
        std::span<float> row,
        std::span<const float> cos_vals,
        std::span<const float> sin_vals)
    {
        using dp = simd::dispatch::default_fp32_ops;

        const size_t n    = row.size();
        const size_t half = n / 2;

        size_t i = 0;
        for (; i + dp::FP32_LANE_WIDTH <= half; i += dp::FP32_LANE_WIDTH)
        {
            const auto x_lo   = dp::load(row.data() + i);
            const auto x_hi   = dp::load(row.data() + i + half);
            const auto cos_lo = dp::load(cos_vals.data() + i);
            const auto cos_hi = dp::load(cos_vals.data() + i + half);
            const auto sin_lo = dp::load(sin_vals.data() + i);
            const auto sin_hi = dp::load(sin_vals.data() + i + half);

            const auto res_lo = dp::sub(dp::mul(x_lo, cos_lo), dp::mul(x_hi, sin_lo));
            const auto res_hi = dp::fma(x_lo, sin_hi, dp::mul(x_hi, cos_hi));

            dp::store(row.data() + i, res_lo);
            dp::store(row.data() + i + half, res_hi);
        }

        for (; i < half; ++i)
        {
            const float x_lo = row[i];
            const float x_hi = row[i + half];
            row[i]           = (x_lo * cos_vals[i]) - (x_hi * sin_vals[i]);
            row[i + half]    = (x_hi * cos_vals[i + half]) + (x_lo * sin_vals[i + half]);
        }
    }

    /// Interleaved-pair RoPE (LLaMA style).
    /// Rotation pairs adjacent elements:
    ///   result[2k]   = row[2k] * cos[2k]   - row[2k+1] * sin[2k]
    ///   result[2k+1] = row[2k] * sin[2k+1] + row[2k+1] * cos[2k+1]
    /// cos_vals and sin_vals have the same length as row (one per element).
    inline void apply_rope_interleaved(
        std::span<float> row,
        std::span<const float> cos_vals,
        std::span<const float> sin_vals)
    {
        using dp = simd::dispatch::default_fp32_ops;

        const size_t n = row.size();

        // Alternating sign mask [1,-1,1,-1,...] built via dispatcher load so it
        // adapts to FP32_LANE_WIDTH (16 on x86 AVX-512, 4 on ARM NEON).
        alignas(64) static const auto neg_sign_arr = []() -> const float*
        {
            std::vector<float> a(dp::FP32_LANE_WIDTH);

            for (std::size_t k = 0; k < dp::FP32_LANE_WIDTH; ++k)
            {
                a[k] = (k % 2 == 0) ? 1.0F : -1.0F;
            }
            return a.data();
        }();
        const auto neg_mask = dp::load(neg_sign_arr);

        size_t i = 0;
        for (; i + dp::FP32_LANE_WIDTH <= n; i += dp::FP32_LANE_WIDTH)
        {
            const auto x     = dp::load(row.data() + i);
            const auto cos_v = dp::load(cos_vals.data() + i);
            const auto sin_v = dp::load(sin_vals.data() + i);

            const auto x_rot = dp::mul(dp::permute_adjacent_pairs(x), neg_mask);

            dp::store(row.data() + i, dp::fma(x_rot, sin_v, dp::mul(x, cos_v)));
        }

        for (; i + 1 < n; i += 2)
        {
            const float x0 = row[i];
            const float x1 = row[i + 1];
            row[i]         = (x0 * cos_vals[i]) - (x1 * sin_vals[i]);
            row[i + 1]     = (x0 * sin_vals[i + 1]) + (x1 * cos_vals[i + 1]);
        }
    }

    /// Half-split RoPE for bf16 row. Converts bf16 -> fp32, applies rotation, converts back.
    /// cos_vals and sin_vals are fp32, same length as row (values duplicated across halves).
    inline void apply_rope_half_split(
        std::span<__bf16> row,
        std::span<const float> cos_vals,
        std::span<const float> sin_vals)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const size_t n    = row.size();
        const size_t half = n / 2;

        size_t i = 0;
        for (; i + dp::BF16_LANE_WIDTH <= half; i += dp::BF16_LANE_WIDTH)
        {
            const auto [bf_lo_a, bf_lo_b] = dp::split_bf16(dp::load_bf16_raw(row.data() + i));
            const auto x_lo_a             = dp::bf16_to_f32(bf_lo_a);
            const auto x_lo_b             = dp::bf16_to_f32(bf_lo_b);

            const auto [bf_hi_a, bf_hi_b] =
                dp::split_bf16(dp::load_bf16_raw(row.data() + i + half));
            const auto x_hi_a = dp::bf16_to_f32(bf_hi_a);
            const auto x_hi_b = dp::bf16_to_f32(bf_hi_b);

            const auto cos_lo_a = dp::load(cos_vals.data() + i);
            const auto cos_lo_b = dp::load(cos_vals.data() + i + dp::FP32_LANE_WIDTH);
            const auto cos_hi_a = dp::load(cos_vals.data() + i + half);
            const auto cos_hi_b = dp::load(cos_vals.data() + i + half + dp::FP32_LANE_WIDTH);
            const auto sin_lo_a = dp::load(sin_vals.data() + i);
            const auto sin_lo_b = dp::load(sin_vals.data() + i + dp::FP32_LANE_WIDTH);
            const auto sin_hi_a = dp::load(sin_vals.data() + i + half);
            const auto sin_hi_b = dp::load(sin_vals.data() + i + half + dp::FP32_LANE_WIDTH);

            const auto res_lo_a = dp::sub(dp::mul(x_lo_a, cos_lo_a), dp::mul(x_hi_a, sin_lo_a));
            const auto res_lo_b = dp::sub(dp::mul(x_lo_b, cos_lo_b), dp::mul(x_hi_b, sin_lo_b));
            const auto res_hi_a = dp::fma(x_lo_a, sin_hi_a, dp::mul(x_hi_a, cos_hi_a));
            const auto res_hi_b = dp::fma(x_lo_b, sin_hi_b, dp::mul(x_hi_b, cos_hi_b));

            dp::store_bf16(row.data() + i, dp::f32_to_bf16(res_lo_a));
            dp::store_bf16(row.data() + i + dp::FP32_LANE_WIDTH, dp::f32_to_bf16(res_lo_b));
            dp::store_bf16(row.data() + i + half, dp::f32_to_bf16(res_hi_a));
            dp::store_bf16(row.data() + i + half + dp::FP32_LANE_WIDTH, dp::f32_to_bf16(res_hi_b));
        }

        for (; i < half; ++i)
        {
            const float x_lo = dp::scalar_to_float(row[i]);
            const float x_hi = dp::scalar_to_float(row[i + half]);
            row[i]           = dp::scalar_to_bf16((x_lo * cos_vals[i]) - (x_hi * sin_vals[i]));
            row[i + half] =
                dp::scalar_to_bf16((x_hi * cos_vals[i + half]) + (x_lo * sin_vals[i + half]));
        }
    }

    /// Interleaved-pair RoPE for bf16 row. Converts bf16 -> fp32, applies rotation, converts back.
    /// cos_vals and sin_vals are fp32, same length as row (one per element).
    inline void apply_rope_interleaved(
        std::span<__bf16> row,
        std::span<const float> cos_vals,
        std::span<const float> sin_vals)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const size_t n = row.size();

        // Alternating sign mask built via dispatcher load (adapts to FP32_LANE_WIDTH).
        alignas(64) static const auto neg_sign_arr = []() -> const float*
        {
            std::vector<float> a(dp::FP32_LANE_WIDTH);
            for (std::size_t k = 0; k < dp::FP32_LANE_WIDTH; ++k)
            {
                a[k] = (k % 2 == 0) ? 1.0F : -1.0F;
            }
            return a.data();
        }();
        const auto neg_mask = dp::load(neg_sign_arr);

        size_t i = 0;
        for (; i + dp::BF16_LANE_WIDTH <= n; i += dp::BF16_LANE_WIDTH)
        {
            const auto [bf_lo, bf_hi] = dp::split_bf16(dp::load_bf16_raw(row.data() + i));
            const auto x_lo           = dp::bf16_to_f32(bf_lo);
            const auto x_hi           = dp::bf16_to_f32(bf_hi);

            const auto cos_lo = dp::load(cos_vals.data() + i);
            const auto cos_hi = dp::load(cos_vals.data() + i + dp::FP32_LANE_WIDTH);
            const auto sin_lo = dp::load(sin_vals.data() + i);
            const auto sin_hi = dp::load(sin_vals.data() + i + dp::FP32_LANE_WIDTH);

            const auto x_rot_lo = dp::mul(dp::permute_adjacent_pairs(x_lo), neg_mask);
            const auto res_lo   = dp::fma(x_rot_lo, sin_lo, dp::mul(x_lo, cos_lo));

            const auto x_rot_hi = dp::mul(dp::permute_adjacent_pairs(x_hi), neg_mask);
            const auto res_hi   = dp::fma(x_rot_hi, sin_hi, dp::mul(x_hi, cos_hi));

            dp::store_bf16(row.data() + i, dp::f32_to_bf16(res_lo));
            dp::store_bf16(row.data() + i + dp::FP32_LANE_WIDTH, dp::f32_to_bf16(res_hi));
        }

        for (; i + 1 < n; i += 2)
        {
            const float x0 = dp::scalar_to_float(row[i]);
            const float x1 = dp::scalar_to_float(row[i + 1]);
            row[i]         = dp::scalar_to_bf16((x0 * cos_vals[i]) - (x1 * sin_vals[i]));
            row[i + 1]     = dp::scalar_to_bf16((x0 * sin_vals[i + 1]) + (x1 * cos_vals[i + 1]));
        }
    }

} // namespace kernel
