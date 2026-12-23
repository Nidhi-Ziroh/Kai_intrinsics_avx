#pragma once
#include "core/simd/dispatcher.hpp"
#include <cmath>
#include <limits>
#include <numbers>

namespace kernel {
    constexpr float c0        = 1.0F;
    constexpr float c1        = 1.0F;
    constexpr float c2        = 0.5F;
    constexpr float c3        = 0.16666666666666F;
    constexpr float c4        = 0.04166666666666F;
    constexpr float c5        = 0.00833333333333F;
    constexpr float INV_LN2   = std::numbers::log2e_v<float>;
    constexpr float LN2       = std::numbers::ln2_v<float>;
    constexpr float OneUpon16 = 0.0625F;

    static auto _taylor_upto5_intel(simd::dispatch::default_fp32_ops::vec_type r_data)
        -> simd::dispatch::default_fp32_ops::vec_type
    {
        using dp = simd::dispatch::default_fp32_ops;

        auto c0_data = dp::set1(c0);
        auto c1_data = dp::set1(c1);
        auto c2_data = dp::set1(c2);
        auto c3_data = dp::set1(c3);
        auto c4_data = dp::set1(c4);
        auto c5_data = dp::set1(c5);

        return dp::add(
            c0_data,
            dp::mul(
                r_data,
                (dp::add(
                    c1_data,
                    dp::mul(
                        r_data,
                        (dp::add(
                            c2_data,
                            dp::mul(
                                r_data,
                                (dp::add(
                                    c3_data,
                                    dp::mul(
                                        r_data,
                                        (dp::add(c4_data, dp::mul(r_data, c5_data))))))))))))));
    }
    static auto _taylor_upto5(float r) -> float
    {
        return c0 + (r * (c1 + r * (c2 + r * (c3 + r * (c4 + r * c5)))));
    }
    static auto calculate_exp_m512(simd::dispatch::default_fp32_ops::vec_type input)
        -> simd::dispatch::default_fp32_ops::vec_type
    {
        using dp = simd::dispatch::default_fp32_ops;
// Runs on any backend providing floor/scale/mask_mov/cmp_*. That is now AVX-512,
// SVE and NEON. Sharing the path is what makes this bit-identical across the
// backends — the dp::exp() fallback uses a different polynomial and diverged by
// 1 ULP on ~17% of inputs.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||                                 \
    defined(__aarch64__) || defined(__ARM_NEON)
        // Range guards. Without them the reduction n = floor(x*log2e) grows large
        // enough that r = x - n*ln2 cancels catastrophically and the polynomial
        // returns garbage: exp(FLT_MAX) came out as -inf and exp(-FLT_MAX) as NaN.
        // The two architectures then disagreed on the wreckage as well, because
        // Intel SCALEF and Arm FSCALE differ on (NaN, +inf) — that is what made
        // exp(+inf) return NaN here on SVE while x86 returned +inf.
        //
        // kOverflow is ln(FLT_MAX), the last input with a finite result; below
        // kUnderflow the result is zero even as a denormal. Ordered compares are
        // false for NaN, so NaN falls through both selects and is preserved. The
        // underflow guard also subsumes the old is_neg_inf special case.
        constexpr float kOverflow  = 88.72283935546875F;
        constexpr float kUnderflow = -103.972084F;

        const auto overflow   = dp::cmp_gt(input, dp::set1(kOverflow));
        const auto underflow  = dp::cmp_lt(input, dp::set1(kUnderflow));
        const auto inv_ln2    = dp::set1(INV_LN2);
        const auto n          = dp::floor(dp::mul(input, inv_ln2));
        const auto ln2        = dp::set1(LN2);
        const auto r          = dp::sub(input, dp::mul(n, ln2));
        const auto exp_r      = _taylor_upto5_intel(r);
        auto result           = dp::scale(exp_r, n);
        result                = dp::mask_mov(result, underflow, dp::zero());
        result = dp::mask_mov(result, overflow, dp::set1(std::numeric_limits<float>::infinity()));
        return result;
#else
        return dp::exp(input);
#endif
    }

    static auto calculate_tanh_m512(simd::dispatch::default_fp32_ops::vec_type input)
        -> simd::dispatch::default_fp32_ops::vec_type
    {
        using dp = simd::dispatch::default_fp32_ops;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        const auto two = dp::set1(2.0F);
        const auto one = dp::set1(1.0F);

        const auto two_x  = dp::mul(input, two);
        const auto exp_2x = calculate_exp_m512(two_x);

        const auto numerator   = dp::sub(exp_2x, one);
        const auto denominator = dp::add(exp_2x, one);

        return dp::div(numerator, denominator);
#else
        return dp::tanh(input);
#endif
    }

    static auto calculate_exp(float x) -> float
    {
        if (x == -std::numeric_limits<float>::infinity()) { return 0.0F; }
        const int n   = static_cast<int>(x * INV_LN2) - static_cast<int>(x < 0.0F);
        const float r = x - (static_cast<float>(n) * LN2);

        const float exp_val = _taylor_upto5(r);
        return ldexpf(exp_val, n);
    }
} // namespace kernel
