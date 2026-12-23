#pragma once

#include "core/kernel/approximation.hpp"
#include "core/simd/dispatcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace kernel {

    static const std::size_t VEC_WIDTH =
        static_cast<std::size_t>(simd::dispatch::default_fp32_ops::FP32_LANE_WIDTH);
    static const std::size_t VEC_WIDTH2 = VEC_WIDTH * 2;

    /// Emit a software prefetch hint to bring the cache line containing @p addr into L1.
    template <typename T>
    inline void prefetch_l1(const T* addr)
    {
        __builtin_prefetch(addr, 0, 3); // read, high temporal locality
    }

    [[gnu::always_inline]]
    inline auto row_max_simd(std::span<float> row, std::size_t size) -> float
    {
        using dp = simd::dispatch::default_fp32_ops;

        const float* __restrict__ ptr = row.data();
        std::size_t i                 = 0;
        auto maxv0                    = dp::set1(-std::numeric_limits<float>::infinity());
        auto maxv1                    = maxv0;

        while (i + VEC_WIDTH2 - 1 < size)
        {
            prefetch_l1(ptr + i + VEC_WIDTH2);
            maxv0 = dp::max(dp::load(ptr + i), maxv0);
            maxv1 = dp::max(dp::load(ptr + i + VEC_WIDTH), maxv1);
            i += VEC_WIDTH2;
        }
        maxv0 = dp::max(maxv0, maxv1);

        if (i + VEC_WIDTH - 1 < size)
        {
            maxv0 = dp::max(dp::load(ptr + i), maxv0);
            i += VEC_WIDTH;
        }

        float scalar = dp::reduce_max(maxv0);
        for (; i < size; ++i) { scalar = std::max(scalar, ptr[i]); }
        return scalar;
    }

    [[gnu::always_inline]]
    inline auto exp_subtract_simd(std::span<float> row, float sub_value, std::size_t size) -> float
    {
        using dp = simd::dispatch::default_fp32_ops;

        if (sub_value == -std::numeric_limits<float>::infinity()) { sub_value = 0.0F; }

        float* __restrict__ ptr  = row.data();
        std::size_t i            = 0;
        const auto sub_value_vec = dp::set1(sub_value);
        auto sum_vec0            = dp::zero();
        auto sum_vec1            = dp::zero();

        while (i + VEC_WIDTH2 - 1 < size)
        {
            prefetch_l1(ptr + i + VEC_WIDTH2);
            auto r0 = calculate_exp_m512(dp::sub(dp::load(ptr + i), sub_value_vec));
            auto r1 = calculate_exp_m512(dp::sub(dp::load(ptr + i + VEC_WIDTH), sub_value_vec));
            dp::store(ptr + i, r0);
            dp::store(ptr + i + VEC_WIDTH, r1);
            sum_vec0 = dp::add(sum_vec0, r0);
            sum_vec1 = dp::add(sum_vec1, r1);
            i += VEC_WIDTH2;
        }
        sum_vec0 = dp::add(sum_vec0, sum_vec1);

        if (i + VEC_WIDTH - 1 < size)
        {
            auto r0 = calculate_exp_m512(dp::sub(dp::load(ptr + i), sub_value_vec));
            dp::store(ptr + i, r0);
            sum_vec0 = dp::add(sum_vec0, r0);
            i += VEC_WIDTH;
        }

        float sum = dp::reduce_add(sum_vec0);
        for (; i < size; ++i)
        {
            const float val = calculate_exp(ptr[i] - sub_value);
            ptr[i]          = val;
            sum += val;
        }
        return sum;
    }

    [[gnu::always_inline]]
    inline auto
    exp_subtract_simd_reduce_sequential(std::span<float> row, float sub_value, std::size_t size)
        -> float
    {
        using dp = simd::dispatch::default_fp32_ops;

        if (sub_value == -std::numeric_limits<float>::infinity()) { sub_value = 0.0F; }

        float* __restrict__ ptr  = row.data();
        std::size_t i            = 0;
        const auto sub_value_vec = dp::set1(sub_value);

        float sum = 0.0F;

        while (i + VEC_WIDTH2 - 1 < size)
        {
            prefetch_l1(ptr + i + VEC_WIDTH2);

            auto r0 = calculate_exp_m512(dp::sub(dp::load(ptr + i), sub_value_vec));
            auto r1 = calculate_exp_m512(dp::sub(dp::load(ptr + i + VEC_WIDTH), sub_value_vec));

            dp::store(ptr + i, r0);
            dp::store(ptr + i + VEC_WIDTH, r1);

            sum += dp::reduce_add(r0);
            sum += dp::reduce_add(r1);

            i += VEC_WIDTH2;
        }

        if (i + VEC_WIDTH - 1 < size)
        {
            auto r0 = calculate_exp_m512(dp::sub(dp::load(ptr + i), sub_value_vec));
            dp::store(ptr + i, r0);

            sum += dp::reduce_add(r0);

            i += VEC_WIDTH;
        }

        for (; i < size; ++i)
        {
            const float val = calculate_exp(ptr[i] - sub_value);
            ptr[i]          = val;
            sum += val;
        }

        return sum;
    }

    [[gnu::always_inline]]
    inline void exp_div_simd(std::span<float> row, float divisor, std::size_t size)
    {
        using dp = simd::dispatch::default_fp32_ops;

        float* __restrict__ ptr = row.data();
        const auto inv_vec      = dp::set1(1.0F / divisor);
        std::size_t i           = 0;

        while (i + VEC_WIDTH2 - 1 < size)
        {
            prefetch_l1(ptr + i + VEC_WIDTH2);
            dp::store(ptr + i, dp::mul(dp::load(ptr + i), inv_vec));
            dp::store(ptr + i + VEC_WIDTH, dp::mul(dp::load(ptr + i + VEC_WIDTH), inv_vec));
            i += VEC_WIDTH2;
        }

        if (i + VEC_WIDTH - 1 < size)
        {
            dp::store(ptr + i, dp::mul(dp::load(ptr + i), inv_vec));
            i += VEC_WIDTH;
        }

        const float inv = 1.0F / divisor;
        for (; i < size; ++i) { ptr[i] *= inv; }
    }

    [[gnu::always_inline]]
    inline void
    softmax_scale_to_bf16(std::span<float> in, std::span<__bf16> out, float scale, std::size_t size)
    {
        using dp  = simd::dispatch::default_fp32_ops;
        using cvt = simd::dispatch::default_bf16_ops; // native (AVX-512BF16) conversion

        // Pass 1: row max. scale > 0, so max(scale·x) == scale·max(x); take the
        // max of the raw inputs and fold the scaling into the exponent below.
        const float max_val = row_max_simd(in, size);

        // Pass 2: exp(scale·(x - max)) in-place, accumulating the sum. Written as
        // fma(x, scale, -scale·max) so each lane costs one FMA plus the exp.
        float* __restrict__ ptr = in.data();
        const auto scale_vec    = dp::set1(scale);
        const auto bias_vec     = dp::set1(-scale * max_val);
        std::size_t i           = 0;
        auto sum_vec0           = dp::zero();
        auto sum_vec1           = dp::zero();

        while (i + VEC_WIDTH2 - 1 < size)
        {
            prefetch_l1(ptr + i + VEC_WIDTH2);
            auto r0 = calculate_exp_m512(dp::fma(dp::load(ptr + i), scale_vec, bias_vec));
            auto r1 =
                calculate_exp_m512(dp::fma(dp::load(ptr + i + VEC_WIDTH), scale_vec, bias_vec));
            dp::store(ptr + i, r0);
            dp::store(ptr + i + VEC_WIDTH, r1);
            sum_vec0 = dp::add(sum_vec0, r0);
            sum_vec1 = dp::add(sum_vec1, r1);
            i += VEC_WIDTH2;
        }
        sum_vec0 = dp::add(sum_vec0, sum_vec1);

        if (i + VEC_WIDTH - 1 < size)
        {
            auto r0 = calculate_exp_m512(dp::fma(dp::load(ptr + i), scale_vec, bias_vec));
            dp::store(ptr + i, r0);
            sum_vec0 = dp::add(sum_vec0, r0);
            i += VEC_WIDTH;
        }

        float sum            = dp::reduce_add(sum_vec0);
        const float bias_scl = -scale * max_val;
        for (; i < size; ++i)
        {
            const float val = calculate_exp((ptr[i] * scale) + bias_scl);
            ptr[i]          = val;
            sum += val;
        }

        // Pass 3: normalise by 1/sum and convert to bf16 in a single pass.
        const float inv_sum = 1.0F / sum;
        const auto inv_vec  = dp::set1(inv_sum);
        i                   = 0;
        while (i + VEC_WIDTH - 1 < size)
        {
            cvt::store_bf16(out.data() + i, cvt::f32_to_bf16(dp::mul(dp::load(ptr + i), inv_vec)));
            i += VEC_WIDTH;
        }
        for (; i < size; ++i) { out[i] = cvt::scalar_to_bf16(ptr[i] * inv_sum); }
    }

    inline void softmax_scale_to_bf16_libm(
        std::span<float> in,
        std::span<__bf16> out,
        float scale,
        std::size_t size)
    {
        using dp  = simd::dispatch::default_fp32_ops;
        using cvt = simd::dispatch::default_bf16_ops;

        float* __restrict__ ptr = in.data();

        // Pass 1: scale in place, and take the max of the scaled values. Max is
        // exact and order-independent, so this vector reduction agrees with the
        // scalar std::ranges::max_element bit-for-bit.
        const auto scale_vec = dp::set1(scale);
        auto maxv            = dp::set1(-std::numeric_limits<float>::infinity());
        std::size_t i        = 0;
        while (i + VEC_WIDTH - 1 < size)
        {
            const auto v = dp::mul(dp::load(ptr + i), scale_vec);
            dp::store(ptr + i, v);
            maxv = dp::max(v, maxv);
            i += VEC_WIDTH;
        }
        float max_val = dp::reduce_max(maxv);
        for (; i < size; ++i)
        {
            ptr[i] *= scale;
            max_val = std::max(max_val, ptr[i]);
        }

        // Pass 2: scalar expf with the reference's sequential accumulation.
        float sum = 0.0F;
        for (std::size_t j = 0; j < size; ++j)
        {
            const float val = std::exp(ptr[j] - max_val);
            ptr[j]          = val;
            sum += val;
        }

        // Pass 3: normalise by 1/sum and convert to bf16 in a single pass.
        const float inv_sum = 1.0F / sum;
        const auto inv_vec  = dp::set1(inv_sum);
        i                   = 0;
        while (i + VEC_WIDTH - 1 < size)
        {
            cvt::store_bf16(out.data() + i, cvt::f32_to_bf16(dp::mul(dp::load(ptr + i), inv_vec)));
            i += VEC_WIDTH;
        }
        for (; i < size; ++i) { out[i] = cvt::scalar_to_bf16(ptr[i] * inv_sum); }
    }

} // namespace kernel
