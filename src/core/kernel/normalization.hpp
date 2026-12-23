#pragma once
#include "core/simd/dispatcher.hpp"
#include <cmath>
#include <cstddef>
#include <span>

namespace kernel {

    inline void rms_norm_bf16(
        std::span<const __bf16> row,
        std::span<const __bf16> gamma,
        float rms_eps,
        float dim_inverse,
        std::span<__bf16> result)
    {
        using dp = simd::dispatch::default_bf16_ops;

        /**
        * @brief calculate RMS row  wise
        * Step 1: sum_squares= (x0^2 + x1^2 + ... xn^2)
        * Step 2: rms=(1/n(sqrt(sum_squares))
        * Step 3: result[ele]=
        x[ele]*gamma[ele]*rms[row]
        */

        /// Step 1 – Accumulate sum-of-squares over a BF16 row using AVX-512 BF16
        ///          dot-product (_mm512_dpbf16_ps).  Processes 32 BF16 elements
        ///          per iteration.
        auto acc = dp::zero();
        for (std::size_t r = 0; r < row.size(); r += dp::BF16_LANE_WIDTH)
        {
            const auto data_bf16 = dp::load_bf16(row.data() + r);
            acc                  = dp::dpbf16(acc, data_bf16, data_bf16);
        }

        auto rms_scalar = dp::reduce_add(acc);

        /// Step 2 – Compute the reciprocal RMS scalar:  1 / sqrt(sum_sq/n + eps)
        rms_scalar = rms_scalar * dim_inverse;
        rms_scalar = 1.0F / std::sqrt(rms_scalar + rms_eps);

        /// Step 3 – Element-wise:  result[i] = x[i] * gamma[i] * rms_scalar
        ///          BF16 → FP32, multiply, FP32 → BF16.
        ///          Processes 32 BF16 elements (two 16-wide FP32 chunks) per iteration.
        const auto broadcasted_scale = dp::set1(rms_scalar);
        for (std::size_t r = 0; r < row.size(); r += dp::BF16_LANE_WIDTH)
        {
            // --- Load 32×BF16, split into two 16×BF16 halves ---
            const auto [row_lo, row_hi]     = dp::split_bf16(dp::load_bf16_raw(row.data() + r));
            const auto [gamma_lo, gamma_hi] = dp::split_bf16(dp::load_bf16_raw(gamma.data() + r));

            // --- Upcast BF16 → FP32 ---
            const auto data_row_fp32_lo  = dp::bf16_to_f32(row_lo);
            const auto data_row_fp32_hi  = dp::bf16_to_f32(row_hi);
            const auto gamma_row_fp32_lo = dp::bf16_to_f32(gamma_lo);
            const auto gamma_row_fp32_hi = dp::bf16_to_f32(gamma_hi);

            // --- x[i] * rms_scalar ---
            const auto scaled_lo = dp::mul(data_row_fp32_lo, broadcasted_scale);
            const auto scaled_hi = dp::mul(data_row_fp32_hi, broadcasted_scale);

            // --- scaled * gamma[i] ---
            const auto result_lo = dp::mul(scaled_lo, gamma_row_fp32_lo);
            const auto result_hi = dp::mul(scaled_hi, gamma_row_fp32_hi);

            // --- Downcast FP32 → BF16 ---
            const auto bf16_result_lo = dp::f32_to_bf16(result_lo);
            const auto bf16_result_hi = dp::f32_to_bf16(result_hi);

            // --- Store ---
            dp::store_bf16(result.data() + r, (bf16_result_lo));
            dp::store_bf16(result.data() + r + dp::FP32_LANE_WIDTH, (bf16_result_hi));
        }
    }

    inline void layer_norm_bf16(
        std::span<const __bf16> row,
        std::span<const __bf16> gamma,
        std::span<const __bf16> beta,
        float layernorm_eps,
        float dim_inverse,
        std::span<__bf16> result)
    {
        using dp = simd::dispatch::default_bf16_ops;

        auto sum_acc   = dp::zero();
        auto sumsq_acc = dp::zero();

        for (std::size_t r = 0; r < row.size(); r += dp::BF16_LANE_WIDTH)
        {
            const auto data_bf16 = dp::load_bf16(row.data() + r);

            sumsq_acc = dp::dpbf16(sumsq_acc, data_bf16, data_bf16);

            const auto packed = dp::load_bf16_raw(row.data() + r);
            const auto halves = dp::split_bf16(packed);

            const auto lo_f32 = dp::bf16_to_f32(halves.lo);
            const auto hi_f32 = dp::bf16_to_f32(halves.hi);

            sum_acc = dp::add(sum_acc, lo_f32);
            sum_acc = dp::add(sum_acc, hi_f32);
        }

        const float sum_scalar   = dp::reduce_add(sum_acc);
        const float sumsq_scalar = dp::reduce_add(sumsq_acc);

        const float mean = sum_scalar * dim_inverse;

        float variance = sumsq_scalar * dim_inverse;
        variance -= mean * mean;

        const float inv_std = 1.0F / std::sqrt(variance + layernorm_eps);

        const auto mean_vec    = dp::set1(mean);
        const auto inv_std_vec = dp::set1(inv_std);

        for (std::size_t r = 0; r < row.size(); r += dp::BF16_LANE_WIDTH)
        {
            const auto packed_row   = dp::load_bf16_raw(row.data() + r);
            const auto packed_gamma = dp::load_bf16_raw(gamma.data() + r);
            const auto packed_beta  = dp::load_bf16_raw(beta.data() + r);

            const auto row_halves   = dp::split_bf16(packed_row);
            const auto gamma_halves = dp::split_bf16(packed_gamma);
            const auto beta_halves  = dp::split_bf16(packed_beta);

            const auto x_lo = dp::bf16_to_f32(row_halves.lo);
            const auto x_hi = dp::bf16_to_f32(row_halves.hi);

            const auto g_lo = dp::bf16_to_f32(gamma_halves.lo);
            const auto g_hi = dp::bf16_to_f32(gamma_halves.hi);

            const auto b_lo = dp::bf16_to_f32(beta_halves.lo);
            const auto b_hi = dp::bf16_to_f32(beta_halves.hi);

            const auto centered_lo = dp::sub(x_lo, mean_vec);
            const auto centered_hi = dp::sub(x_hi, mean_vec);

            const auto norm_lo = dp::mul(centered_lo, inv_std_vec);
            const auto norm_hi = dp::mul(centered_hi, inv_std_vec);

            const auto scaled_lo = dp::mul(norm_lo, g_lo);
            const auto scaled_hi = dp::mul(norm_hi, g_hi);

            const auto out_lo = dp::add(scaled_lo, b_lo);
            const auto out_hi = dp::add(scaled_hi, b_hi);

            const auto bf16_lo = dp::f32_to_bf16(out_lo);
            const auto bf16_hi = dp::f32_to_bf16(out_hi);

            dp::store_bf16(result.data() + r, bf16_lo);
            dp::store_bf16(result.data() + r + dp::FP32_LANE_WIDTH, bf16_hi);
        }
    }

    inline void rms_norm_bf16(
        std::span<__bf16> row,
        std::span<const __bf16> gamma,
        float rms_eps,
        float dim_inverse)
    {
        using dp = simd::dispatch::default_bf16_ops;

        /**
        * @brief calculate RMS row  wise
        * Step 1: sum_squares= (x0^2 + x1^2 + ... xn^2)
        * Step 2: rms=(1/n(sqrt(sum_squares))
        * Step 3: result[ele]=
        x[ele]*gamma[ele]*rms[row]
        */

        /// Step 1 – Accumulate sum-of-squares over a BF16 row using AVX-512 BF16
        ///          dot-product (_mm512_dpbf16_ps).  Processes 32 BF16 elements
        ///          per iteration.
        auto acc = dp::zero();
        for (std::size_t r = 0; r < row.size(); r += dp::BF16_LANE_WIDTH)
        {
            const auto data_bf16 = dp::load_bf16(row.data() + r);
            acc                  = dp::dpbf16(acc, data_bf16, data_bf16);
        }

        auto rms_scalar = dp::reduce_add(acc);

        /// Step 2 – Compute the reciprocal RMS scalar:  1 / sqrt(sum_sq/n + eps)
        rms_scalar = rms_scalar * dim_inverse;
        rms_scalar = 1.0F / std::sqrt(rms_scalar + rms_eps);

        /// Step 3 – Element-wise:  result[i] = x[i] * gamma[i] * rms_scalar
        ///          BF16 → FP32, multiply, FP32 → BF16.
        ///          Processes 32 BF16 elements (two 16-wide FP32 chunks) per iteration.
        const auto broadcasted_scale = dp::set1(rms_scalar);
        for (std::size_t r = 0; r < row.size(); r += dp::BF16_LANE_WIDTH)
        {
            // --- Load 32×BF16, split into two 16×BF16 halves ---
            const auto [row_lo, row_hi]     = dp::split_bf16(dp::load_bf16_raw(row.data() + r));
            const auto [gamma_lo, gamma_hi] = dp::split_bf16(dp::load_bf16_raw(gamma.data() + r));

            // --- Upcast BF16 → FP32 ---
            const auto data_row_fp32_lo  = dp::bf16_to_f32(row_lo);
            const auto data_row_fp32_hi  = dp::bf16_to_f32(row_hi);
            const auto gamma_row_fp32_lo = dp::bf16_to_f32(gamma_lo);
            const auto gamma_row_fp32_hi = dp::bf16_to_f32(gamma_hi);

            // --- x[i] * rms_scalar ---
            const auto scaled_lo = dp::mul(data_row_fp32_lo, broadcasted_scale);
            const auto scaled_hi = dp::mul(data_row_fp32_hi, broadcasted_scale);

            // --- scaled * gamma[i] ---
            const auto result_lo = dp::mul(scaled_lo, gamma_row_fp32_lo);
            const auto result_hi = dp::mul(scaled_hi, gamma_row_fp32_hi);

            // --- Downcast FP32 → BF16 ---
            const auto bf16_result_lo = dp::f32_to_bf16(result_lo);
            const auto bf16_result_hi = dp::f32_to_bf16(result_hi);

            // --- Store ---
            dp::store_bf16(row.data() + r, (bf16_result_lo));
            dp::store_bf16(row.data() + r + dp::FP32_LANE_WIDTH, (bf16_result_hi));
        }
    }
} // namespace kernel