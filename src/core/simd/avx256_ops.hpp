#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <numbers>

namespace simd {
    namespace avx256 {

        inline constexpr int FP32_LANE_WIDTH = 8;
        inline constexpr int BF16_LANE_WIDTH = 16; 

        struct bf16_pair
        {
            __m128i lo;
            __m128i hi;
        };

        // ---- FP32 Load / Store ----
        inline auto load(const float* ptr) -> __m256 { return _mm256_loadu_ps(ptr); }
        inline void store(float* ptr, __m256 v) { _mm256_storeu_ps(ptr, v); }
        inline auto set1(float val) -> __m256 { return _mm256_set1_ps(val); }
        inline auto zero() -> __m256 { return _mm256_setzero_ps(); }
        inline void stream_store(float* ptr, __m256 v) { _mm256_stream_ps(ptr, v); }

        // ============================================================
        //  FP32 Arithmetic
        // ============================================================
        inline auto mul_f32(__m256 a, __m256 b) -> __m256 { return _mm256_mul_ps(a, b); }
        inline auto div_f32(__m256 a, __m256 b) -> __m256 { return _mm256_div_ps(a, b); }
        inline auto add_f32(__m256 a, __m256 b) -> __m256 { return _mm256_add_ps(a, b); }
        inline auto sub_f32(__m256 a, __m256 b) -> __m256 { return _mm256_sub_ps(a, b); }
        inline auto max_f32(__m256 a, __m256 b) -> __m256 { return _mm256_max_ps(a, b); }
        inline auto min_f32(__m256 a, __m256 b) -> __m256 { return _mm256_min_ps(a, b); }

        inline auto abs_f32(__m256 v) -> __m256
        {
            const __m256i sign_mask = _mm256_set1_epi32(0x7FFFFFFF);
            return _mm256_and_ps(v, _mm256_castsi256_ps(sign_mask));
        }

        inline auto mul_acc_f32(__m256 a, __m256 b, __m256 acc) -> __m256
        {
            return _mm256_fmadd_ps(a, b, acc);
        }

        // ============================================================
        //  Math Operations
        // ============================================================
        inline auto floor(__m256 v) -> __m256 { return _mm256_floor_ps(v); }

        inline auto set1_epi32(int v) -> __m256i { return _mm256_set1_epi32(v); }

        inline auto or_si256(__m256i a, __m256i b) -> __m256i
        {
            return _mm256_or_si256(a, b);
        }

        template <int imm>
        inline auto slli_epi32(__m256i v) -> __m256i
        {
            return _mm256_slli_epi32(v, imm);
        }

        inline __attribute__((always_inline)) auto broadcast(const float* row, std::size_t k) -> __m256
        {
            return _mm256_set1_ps(row[k]);
        }

        // ---- Permute: swap adjacent pairs ----
        inline auto permute_adjacent_pairs(__m256 v) -> __m256
        {
            return _mm256_permute_ps(v, 0xB1);
        }

        // ---- Reductions ----
        inline auto reduce_add_f32(__m256 v) -> float
        {
            __m128 lo  = _mm256_castps256_ps128(v);
            __m128 hi  = _mm256_extractf128_ps(v, 1);
            __m128 sum = _mm_add_ps(lo, hi);
            sum        = _mm_hadd_ps(sum, sum);
            sum        = _mm_hadd_ps(sum, sum);
            return _mm_cvtss_f32(sum);
        }

        inline auto reduce_max_f32(__m256 v) -> float
        {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 m  = _mm_max_ps(lo, hi);
            m         = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m         = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            return _mm_cvtss_f32(m);
        }

        // ---- tanh (scalar fallback) ----
        inline auto tanh_f32(__m256 v) -> __m256
        {
            std::array<float, 8> buf{};
            _mm256_storeu_ps(buf.data(), v);
            for (auto& f : buf) { f = std::tanh(f); }
            return _mm256_loadu_ps(buf.data());
        }

        // ---- exp (range-reduced Taylor) ----
        inline auto exp_f32(__m256 v) -> __m256
        {
            constexpr float INV_LN2 = std::numbers::log2e_v<float>;
            constexpr float LN2     = std::numbers::ln2_v<float>;
            const __m256 clamped = _mm256_max_ps(v, _mm256_set1_ps(-88.0F));

            const __m256 n = _mm256_floor_ps(_mm256_mul_ps(clamped, _mm256_set1_ps(INV_LN2)));
            const __m256 r = _mm256_sub_ps(v, _mm256_mul_ps(n, _mm256_set1_ps(LN2)));

            __m256 acc = _mm256_set1_ps(0.00833333333333F);
            acc        = _mm256_fmadd_ps(r, acc, _mm256_set1_ps(0.04166666666666F));
            acc        = _mm256_fmadd_ps(r, acc, _mm256_set1_ps(0.16666666666666F));
            acc        = _mm256_fmadd_ps(r, acc, _mm256_set1_ps(0.5F));
            acc        = _mm256_fmadd_ps(r, acc, _mm256_set1_ps(1.0F));
            acc        = _mm256_fmadd_ps(r, acc, _mm256_set1_ps(1.0F));

            // scalef equivalent: result * 2^n
            const __m256i ni    = _mm256_cvttps_epi32(n);
            const __m256i bias  = _mm256_set1_epi32(127);
            const __m256i scale = _mm256_slli_epi32(_mm256_add_epi32(ni, bias), 23);
            return _mm256_mul_ps(acc, _mm256_castsi256_ps(scale));
        }

        // ============================================================
        //  BF16 software shim
        // ============================================================

        // Convert 8 BF16 elements (packed in __m128i) to 8 FP32 (__m256)
        inline auto bf16_to_f32_x8(__m128i v) -> __m256
        {
            __m256i widened = _mm256_cvtepu16_epi32(v);
            widened         = _mm256_slli_epi32(widened, 16);
            return _mm256_castsi256_ps(widened);
        }


        inline auto f32_to_bf16_x8(__m256 v) -> __m128i
        {

            const __m256i bits = _mm256_castps_si256(v);
            const __m256i round_bias = _mm256_set1_epi32(0x7FFF);
            const __m256i lsb        = _mm256_and_si256(_mm256_srli_epi32(bits, 16),
                                                        _mm256_set1_epi32(1));
            const __m256i rounded    = _mm256_add_epi32(bits, _mm256_add_epi32(round_bias, lsb));

            __m256i bf16 = _mm256_srli_epi32(rounded, 16);

            const __m256i nan_mask = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            bf16 = _mm256_blendv_epi8(bf16, _mm256_set1_epi32(0x7FC0), nan_mask);

            const __m128i lo = _mm256_castsi256_si128(bf16);
            const __m128i hi = _mm256_extracti128_si256(bf16, 1);
            return _mm_packus_epi32(lo, hi);
        }
        

        inline auto load_bf16_raw(const void* p) -> __m256i
        {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        }

        // ---- Split 16 BF16 elements into two groups of 8 ----
        // lo = elements [0..7], hi = elements [8..15]
        inline auto split_bf16(const __m256i packed) -> bf16_pair
        {
            return{
                .lo = _mm256_castsi256_si128(packed),
                .hi = _mm256_extracti128_si256(packed, 1),
            };
        }

        // ---- bf16_to_f32: takes one half (8 BF16 in __m128i) → __m256 ----
        inline auto bf16_to_f32(__m128i v) -> __m256
        {
            return bf16_to_f32_x8(v);
        }

        // ---- f32_to_bf16: takes 8 FP32 → 8 BF16 packed in __m128i ----
        inline auto f32_to_bf16(__m256 v) -> __m128i
        {
            return f32_to_bf16_x8(v);
        }

        // ---- store_bf16: stores 8 BF16 from __m128i ----
        inline void store_bf16(void* p, __m128i v)
        {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
        }

        // ---- Scalar BF16 conversions ----
        inline auto scalar_to_bf16(float v) -> __bf16
        {
            if (v != v) { return std::bit_cast<__bf16>(static_cast<std::uint16_t>(0x7FC0)); }
            const std::uint32_t bits    = std::bit_cast<std::uint32_t>(v);
            const std::uint32_t lsb     = (bits >> 16) & 1u;
            const std::uint32_t rounded = bits + lsb + 0x7FFFu;
            return std::bit_cast<__bf16>(static_cast<std::uint16_t>(rounded >> 16));
        }

        inline auto scalar_to_float(__bf16 v) -> float
        {
            const auto raw = static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(v));
            return std::bit_cast<float>(raw << 16);
        }

        // ---- Bulk BF16 <-> FP32 conversion ----
        inline void convert_bf16_to_fp32(const __bf16* src, float* dst, std::size_t total) noexcept
        {
            std::size_t i = 0;
            for (; i + 8 <= total; i += 8)
            {
                const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                const __m256  fp32 = bf16_to_f32_x8(raw);
                _mm256_storeu_ps(dst + i, fp32);
            }
            for (; i < total; ++i)
                dst[i] = scalar_to_float(src[i]);
        }

        inline void convert_fp32_to_bf16(const float* src, __bf16* dst, std::size_t total) noexcept
        {
            std::size_t i = 0;
            for (; i + 8 <= total; i += 8)
            {
                const __m128i packed = f32_to_bf16_x8(_mm256_loadu_ps(src + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
            }
            for (; i < total; ++i)
                dst[i] = scalar_to_bf16(src[i]);
        }

static auto dpbf16(__m256 acc, __m256i a, __m256i b) -> __m256
{
    const __m256i mask_high = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));

    const __m256 a_even = _mm256_castsi256_ps(_mm256_slli_epi32(a, 16));
    const __m256 b_even = _mm256_castsi256_ps(_mm256_slli_epi32(b, 16));

    const __m256 a_odd  = _mm256_castsi256_ps(_mm256_and_si256(a, mask_high));
    const __m256 b_odd  = _mm256_castsi256_ps(_mm256_and_si256(b, mask_high));

    acc = _mm256_fmadd_ps(a_even, b_even, acc);
    acc = _mm256_fmadd_ps(a_odd,  b_odd,  acc);

    return acc;
}

    }
}