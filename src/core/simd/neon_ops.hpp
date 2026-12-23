#pragma once

#if defined(__aarch64__) || defined(__ARM_NEON)

    #include <arm_neon.h>
    #include <bit>
    #include <cstddef>
    #include <cstdint>
    #include <climits>
    #include <cstring>

namespace simd {
    namespace neon {

        inline constexpr std::size_t FP32_LANE_WIDTH = 4U;
        inline constexpr std::size_t BF16_LANE_WIDTH = 8U;

        // ---- Load / Store ----
        inline auto load(const float* p) -> float32x4_t { return vld1q_f32(p); }
        inline void store(float* p, float32x4_t v) { vst1q_f32(p, v); }
        inline void stream_store(float* p, float32x4_t v) { vst1q_f32(p, v); }
        inline auto set1(float v) -> float32x4_t { return vdupq_n_f32(v); }
        inline auto zero() -> float32x4_t { return vdupq_n_f32(0.0F); }
        inline auto broadcast_fp32(const float* row, std::size_t k) -> float32x4_t
        {
            return vdupq_n_f32(row[k]);
        }
        // ---- INT32 Load / Store ----
        inline constexpr std::size_t INT32_LANE_WIDTH = 4U;
        inline auto load_i32(const std::int32_t* p) -> int32x4_t { return vld1q_s32(p); }
        inline void store_i32(std::int32_t* p, int32x4_t v) { vst1q_s32(p, v); }

        inline auto cvt_i32_f32(int32x4_t v) -> float32x4_t { return vcvtq_f32_s32(v); }

        /// fp32 -> int32, round to nearest even, matching x86 _mm512_cvtps_epi32.
        ///
        /// FCVTNS already rounds to nearest even, but its out-of-range behaviour
        /// differs from x86: it yields 0 for NaN and saturates to INT32_MAX on
        /// positive overflow, where x86 returns the "integer indefinite" value
        /// INT32_MIN for both. vcaltq is false for NaN and for |v| >= 2^31, so one
        /// compare plus a select covers the two cases. (The SVE backend does the
        /// same thing; see simd::sve::cvt_f32_i32.)
        inline auto cvt_f32_i32(float32x4_t v) -> int32x4_t
        {
            const int32x4_t conv   = vcvtnq_s32_f32(v);
            const uint32x4_t valid = vcaltq_f32(v, vdupq_n_f32(2147483648.0F));
            return vbslq_s32(valid, conv, vdupq_n_s32(INT32_MIN));
        }

        /// Saturate int32 lanes to int8 and store FP32_LANE_WIDTH bytes.
        inline void store_i8_saturate(std::int8_t* p, int32x4_t v)
        {
            const int16x4_t narrowed16 = vqmovn_s32(v);
            const int8x8_t narrowed8   = vqmovn_s16(vcombine_s16(narrowed16, narrowed16));
            std::int8_t buf[8];
            vst1_s8(buf, narrowed8);
            std::memcpy(p, buf, FP32_LANE_WIDTH);
        }

        // ---- Arithmetic ----
        inline auto add_f32(float32x4_t a, float32x4_t b) -> float32x4_t { return vaddq_f32(a, b); }
        inline auto sub_f32(float32x4_t a, float32x4_t b) -> float32x4_t { return vsubq_f32(a, b); }
        inline auto mul_f32(float32x4_t a, float32x4_t b) -> float32x4_t { return vmulq_f32(a, b); }
        inline auto div_f32(float32x4_t a, float32x4_t b) -> float32x4_t { return vdivq_f32(a, b); }
        inline auto max_f32(float32x4_t a, float32x4_t b) -> float32x4_t { return vmaxq_f32(a, b); }
        inline auto min_f32(float32x4_t a, float32x4_t b) -> float32x4_t { return vminq_f32(a, b); }
        inline auto abs_f32(float32x4_t v) -> float32x4_t { return vabsq_f32(v); }

        /// Round toward -inf, matching x86 _mm512_floor_ps.
        inline auto floor(float32x4_t v) -> float32x4_t { return vrndmq_f32(v); }

        /// mask ? dst : src, matching x86 _mm512_mask_mov_ps argument order.
        inline auto mask_mov(float32x4_t src, uint32x4_t mask, float32x4_t dst) -> float32x4_t
        {
            return vbslq_f32(mask, dst, src);
        }
        /// Ordered compares (false for NaN), returning the NEON-native mask type.
        inline auto cmp_eq(float32x4_t a, float32x4_t b) -> uint32x4_t { return vceqq_f32(a, b); }
        inline auto cmp_gt(float32x4_t a, float32x4_t b) -> uint32x4_t { return vcgtq_f32(a, b); }
        inline auto cmp_lt(float32x4_t a, float32x4_t b) -> uint32x4_t { return vcltq_f32(a, b); }

        /// 2^e by exponent injection. Valid for e in [-126, 127]; scale() below
        /// splits its exponent in half so each call stays inside that range.
        inline auto p_pow2_i32(int32x4_t e) -> float32x4_t
        {
            const int32x4_t biased = vaddq_s32(e, vdupq_n_s32(127));
            return vreinterpretq_f32_s32(vshlq_n_s32(biased, 23));
        }

        /// scale(a, b) == a * 2^floor(b), matching x86 _mm512_scalef_ps.
        ///
        /// NEON has no FSCALE, so the power of two is built directly. A single
        /// exponent injection would break as soon as floor(b) leaves [-126, 127]
        /// (the biased field would under/overflow and produce garbage rather than
        /// a denormal or an infinity), so the exponent is halved and applied in two
        /// multiplies. That covers |floor(b)| <= 252, which brackets the full range
        /// over which the result is representable at all.
        inline auto scale(float32x4_t a, float32x4_t b) -> float32x4_t
        {
            const int32x4_t n    = vcvtq_s32_f32(vrndmq_f32(b));
            const int32x4_t half = vshrq_n_s32(n, 1);
            const int32x4_t rest = vsubq_s32(n, half);
            return vmulq_f32(vmulq_f32(a, p_pow2_i32(half)), p_pow2_i32(rest));
        }
        // acc + a*b  (matches _mm512_fmadd_ps semantics)
        inline auto mul_acc_f32(float32x4_t a, float32x4_t b, float32x4_t acc) -> float32x4_t
        {
            return vfmaq_f32(acc, a, b);
        }
        inline auto add_i32(int32x4_t a, int32x4_t b) -> int32x4_t { return vaddq_s32(a, b); }

        // ---- Reductions ----
        inline auto reduce_add_f32(float32x4_t v) -> float { return vaddvq_f32(v); }
        inline auto reduce_max_f32(float32x4_t v) -> float { return vmaxvq_f32(v); }

        inline auto exp_f32(float32x4_t x) noexcept -> float32x4_t
        {
            constexpr float INV_LN2 = 1.4426950408889634F;
            constexpr float LN2     = 0.6931471805599453F;
            constexpr float LOWER   = -103.972084F;
            constexpr float UPPER   = 88.3762626F;

            const float32x4_t lower_v = vdupq_n_f32(LOWER);
            const float32x4_t upper_v = vdupq_n_f32(UPPER);

            // exp(x) is zero below the FP32 representable range.
            // <= is important at the boundary because exp(LOWER)
            // rounds to zero in FP32.
            const uint32x4_t underflow = vcleq_f32(x, lower_v);
            // Above UPPER the true result exceeds FLT_MAX. Clamping keeps the range
            // reduction sane, but the clamped value must not be the answer: this
            // used to return exp(88.3762626) = 2.4e38 for every larger input,
            // including +inf. Select the true limit back in below.
            const uint32x4_t overflow = vcgtq_f32(x, upper_v);
            const float32x4_t clamped = vmaxq_f32(lower_v, vminq_f32(x, upper_v));

            // n = floor(x * log2(e))
            const float32x4_t n = vrndmq_f32(vmulq_f32(clamped, vdupq_n_f32(INV_LN2)));
            // Deliberately an unfused multiply then subtract. The AVX-512 backend
            // this is meant to match computes r the same way, and the parity harness
            // builds -ffp-contract=off so it stays unfused there; vfmsq_f32 would
            // round r differently and lose bit-parity on every input.
            const float32x4_t r = vsubq_f32(clamped, vmulq_f32(n, vdupq_n_f32(LN2)));

            float32x4_t acc = vdupq_n_f32(0.00833333333333F);
            acc             = vfmaq_f32(vdupq_n_f32(0.04166666666666F), acc, r);
            acc             = vfmaq_f32(vdupq_n_f32(0.16666666666666F), acc, r);
            acc             = vfmaq_f32(vdupq_n_f32(0.5F), acc, r);
            acc             = vfmaq_f32(vdupq_n_f32(1.0F), acc, r);
            acc             = vfmaq_f32(vdupq_n_f32(1.0F), acc, r);

            const int32x4_t n_i          = vcvtq_s32_f32(n);
            const uint32x4_t normal_mask = vcgeq_s32(n_i, vdupq_n_s32(-126));

            const int32x4_t normal_bits    = vshlq_n_s32(vaddq_s32(n_i, vdupq_n_s32(127)), 23);
            const int32x4_t sub_shift      = vaddq_s32(n_i, vdupq_n_s32(149));
            const int32x4_t subnormal_bits = vshlq_s32(vdupq_n_s32(1), sub_shift);
            const int32x4_t scale_bits     = vbslq_s32(normal_mask, normal_bits, subnormal_bits);
            const float32x4_t scale        = vreinterpretq_f32_s32(scale_bits);
            const float32x4_t result       = vmulq_f32(acc, scale);

            // NaN satisfies neither compare and falls through both selects.
            const float32x4_t under_applied = vbslq_f32(underflow, vdupq_n_f32(0.0F), result);
            return vbslq_f32(overflow, vdupq_n_f32(__builtin_inff()), under_applied);
        }

        // ---- tanh(x) via exp ----
        // tanh(x) = 1 - 2/(exp(2x)+1); clamped at ±9 where |tanh| ≈ 1.
        inline auto tanh_f32(float32x4_t x) noexcept -> float32x4_t
        {
            x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(9.0F)), vdupq_n_f32(-9.0F));

            const float32x4_t k1  = vdupq_n_f32(1.0F);
            const float32x4_t k2  = vdupq_n_f32(2.0F);
            const float32x4_t e2x = exp_f32(vmulq_f32(k2, x));         // exp(2x)
            const float32x4_t inv = vdivq_f32(k2, vaddq_f32(e2x, k1)); // 2/(e^2x+1)
            return vsubq_f32(k1, inv);
        }

        // ---- Permute: swap adjacent pairs [a,b,c,d] → [b,a,d,c] ----
        // Matches x86 _mm512_permute_ps(v, 0xB1) semantics within 64-bit groups.
        inline auto permute_adjacent_pairs(float32x4_t v) -> float32x4_t { return vrev64q_f32(v); }

        // ---- BF16 scalar conversions (portable bit manipulation) ----
        inline auto scalar_to_bf16(float v) -> __bf16
        {
            if (v != v) { return std::bit_cast<__bf16>(static_cast<std::uint16_t>(0x7FC0U)); }
            const std::uint32_t bits    = std::bit_cast<std::uint32_t>(v);
            const std::uint32_t lsb     = (bits >> 16U) & 1U;
            const std::uint32_t rounded = bits + lsb + 0x7FFFU;
            return std::bit_cast<__bf16>(static_cast<std::uint16_t>(rounded >> 16U));
        }

        inline auto scalar_to_float(__bf16 v) -> float
        {
            const auto raw = static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(v));
            return std::bit_cast<float>(raw << 16U);
        }

        // ---- BF16 vector operations (software emulation via NEON bit manipulation) ----

        // Return type for split_bf16: two halves of a BF16 register.
        struct bf16_pair
        {
            uint16x4_t lo; // lower 4 BF16 elements
            uint16x4_t hi; // upper 4 BF16 elements
        };

        // Load 8 BF16 elements as raw uint16 (for split_bf16 / dpbf16 input).
        inline auto load_bf16_raw(const void* p) -> uint16x8_t
        {
            return vld1q_u16(static_cast<const std::uint16_t*>(p));
        }

        // Load 8 BF16 elements as raw uint16 (alias used for dpbf16 accumulation input).
        inline auto load_bf16(const void* p) -> uint16x8_t { return load_bf16_raw(p); }

        inline auto zero_bf16() -> uint16x4_t { return vdup_n_u16(0); }

        // Store 4 BF16 elements (result of f32_to_bf16).
        inline void store_bf16(void* p, uint16x4_t v)
        {
            vst1_u16(static_cast<std::uint16_t*>(p), v);
        }

        inline void store_bf16_raw(void* p, uint16x4_t v) { store_bf16(p, v); }
        // Split 8 BF16 (uint16x8_t) into low and high halves of 4 BF16 each.
        inline auto split_bf16(uint16x8_t packed) -> bf16_pair
        {
            return { .lo = vget_low_u16(packed), .hi = vget_high_u16(packed) };
        }

        // Upcast 4 BF16 to 4 FP32 (BF16 = upper 16 bits of FP32, lower 16 zeroed).
        inline auto bf16_to_f32(uint16x4_t v) -> float32x4_t
        {
            return vreinterpretq_f32_u32(vshll_n_u16(v, 16));
        }

        inline auto fp32_to_bf16(float v) -> __bf16 { return scalar_to_bf16(v); }
        // Downcast 4 FP32 to 4 BF16 with round-to-nearest-even and NaN canonicalization.
        inline auto f32_to_bf16(float32x4_t v) -> uint16x4_t
        {
            const uint32x4_t bits    = vreinterpretq_u32_f32(v);
            const uint32x4_t lsb     = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1U));
            const uint32x4_t rounded = vaddq_u32(vaddq_u32(bits, lsb), vdupq_n_u32(0x7FFFU));
            uint32x4_t result        = vshrq_n_u32(rounded, 16);
            // Canonicalise NaN lanes to 0x7FC0 (v != v is true only for NaN)
            const uint32x4_t not_nan = vceqq_f32(v, v);
            result                   = vbslq_u32(not_nan, result, vdupq_n_u32(0x7FC0U));
            return vmovn_u32(result);
        }

        inline auto dpbf16(float32x4_t acc, uint16x8_t a, uint16x8_t b) -> float32x4_t
        {
    #if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
            return vbfdotq_f32(acc, vreinterpretq_bf16_u16(a), vreinterpretq_bf16_u16(b));
    #else
            // Software fallback for older NEON CPUs.
            const float32x4_t a_lo = bf16_to_f32(vget_low_u16(a));
            const float32x4_t a_hi = bf16_to_f32(vget_high_u16(a));
            const float32x4_t b_lo = bf16_to_f32(vget_low_u16(b));
            const float32x4_t b_hi = bf16_to_f32(vget_high_u16(b));
            const float32x4_t p_lo = vmulq_f32(a_lo, b_lo);
            const float32x4_t p_hi = vmulq_f32(a_hi, b_hi);
            const float32x2_t s_lo = vpadd_f32(vget_low_f32(p_lo), vget_high_f32(p_lo));
            const float32x2_t s_hi = vpadd_f32(vget_low_f32(p_hi), vget_high_f32(p_hi));

            return vaddq_f32(acc, vcombine_f32(s_lo, s_hi));
    #endif
        }

        inline auto broadcast_bf16_pair(const __bf16* row, std::size_t k) -> uint16x8_t
        {
            std::uint32_t pair = 0;
            std::memcpy(&pair, row + k, sizeof(pair));

            return vreinterpretq_u16_u32(vdupq_n_u32(pair));
        }
    } // namespace neon
} // namespace simd

#endif // __aarch64__ || __ARM_NEON