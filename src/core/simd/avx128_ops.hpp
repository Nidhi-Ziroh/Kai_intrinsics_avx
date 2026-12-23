#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <numbers>

namespace simd {
    namespace avx128 {

        inline constexpr int FP32_LANE_WIDTH = 4;
        inline constexpr int BF16_LANE_WIDTH = 8;

        // lo/hi each carry 4 bf16 values packed into the low 64 bits of an
        // __m128i (upper 64 bits undefined/zero depending on producer).
        struct bf16_pair
        {
            __m128i lo;
            __m128i hi;
        };

        // ---- FP32 Load / Store ----
        inline auto load(const float* ptr) -> __m128 { return _mm_loadu_ps(ptr); }
        inline void store(float* ptr, __m128 v) { _mm_storeu_ps(ptr, v); }
        inline auto set1(float val) -> __m128 { return _mm_set1_ps(val); }
        inline auto zero() -> __m128 { return _mm_setzero_ps(); }
        inline void stream_store(float* ptr, __m128 v) { _mm_stream_ps(ptr, v); }

        // ============================================================
        //  FP32 Arithmetic
        // ============================================================
        inline auto mul_f32(__m128 a, __m128 b) -> __m128 { return _mm_mul_ps(a, b); }
        inline auto div_f32(__m128 a, __m128 b) -> __m128 { return _mm_div_ps(a, b); }
        inline auto add_f32(__m128 a, __m128 b) -> __m128 { return _mm_add_ps(a, b); }
        inline auto sub_f32(__m128 a, __m128 b) -> __m128 { return _mm_sub_ps(a, b); }
        inline auto max_f32(__m128 a, __m128 b) -> __m128 { return _mm_max_ps(a, b); }
        inline auto min_f32(__m128 a, __m128 b) -> __m128 { return _mm_min_ps(a, b); }

        inline auto abs_f32(__m128 v) -> __m128
        {
            const __m128i sign_mask = _mm_set1_epi32(0x7FFFFFFF);
            return _mm_and_ps(v, _mm_castsi128_ps(sign_mask));
        }

        inline auto mul_acc_f32(__m128 a, __m128 b, __m128 acc) -> __m128
        {
            return _mm_fmadd_ps(a, b, acc);
        }

        // ============================================================
        //  Math Operations
        // ============================================================
        inline auto floor(__m128 v) -> __m128 { return _mm_floor_ps(v); }

        inline auto set1_epi32(int v) -> __m128i { return _mm_set1_epi32(v); }

        inline auto or_si128(__m128i a, __m128i b) -> __m128i
        {
            return _mm_or_si128(a, b);
        }

        template <int imm>
        inline auto slli_epi32(__m128i v) -> __m128i
        {
            return _mm_slli_epi32(v, imm);
        }

        inline __attribute__((always_inline)) auto broadcast(const float* row, std::size_t k) -> __m128
        {
            return _mm_set1_ps(row[k]);
        }

        // ---- Permute: swap adjacent pairs ----
        inline auto permute_adjacent_pairs(__m128 v) -> __m128
        {
            return _mm_shuffle_ps(v, v, 0xB1);
        }

        // ---- Reductions ----
        inline auto reduce_add_f32(__m128 v) -> float
        {
            __m128 sum = _mm_hadd_ps(v, v);
            sum        = _mm_hadd_ps(sum, sum);
            return _mm_cvtss_f32(sum);
        }

        inline auto reduce_max_f32(__m128 v) -> float
        {
            __m128 m = _mm_max_ps(v, _mm_movehl_ps(v, v));
            m        = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            return _mm_cvtss_f32(m);
        }

        // ---- tanh (scalar fallback) ----
        inline auto tanh_f32(__m128 v) -> __m128
        {
            std::array<float, 4> buf{};
            _mm_storeu_ps(buf.data(), v);
            for (auto& f : buf) { f = std::tanh(f); }
            return _mm_loadu_ps(buf.data());
        }

        // ---- exp (range-reduced Taylor) ----
        inline auto exp_f32(__m128 v) -> __m128
        {
            constexpr float INV_LN2 = std::numbers::log2e_v<float>;
            constexpr float LN2     = std::numbers::ln2_v<float>;
            const __m128 clamped = _mm_max_ps(v, _mm_set1_ps(-88.0F));

            const __m128 n = _mm_floor_ps(_mm_mul_ps(clamped, _mm_set1_ps(INV_LN2)));
            const __m128 r = _mm_sub_ps(v, _mm_mul_ps(n, _mm_set1_ps(LN2)));

            __m128 acc = _mm_set1_ps(0.00833333333333F);
            acc        = _mm_fmadd_ps(r, acc, _mm_set1_ps(0.04166666666666F));
            acc        = _mm_fmadd_ps(r, acc, _mm_set1_ps(0.16666666666666F));
            acc        = _mm_fmadd_ps(r, acc, _mm_set1_ps(0.5F));
            acc        = _mm_fmadd_ps(r, acc, _mm_set1_ps(1.0F));
            acc        = _mm_fmadd_ps(r, acc, _mm_set1_ps(1.0F));

            // scalef equivalent: result * 2^n
            const __m128i ni    = _mm_cvttps_epi32(n);
            const __m128i bias  = _mm_set1_epi32(127);
            const __m128i scale = _mm_slli_epi32(_mm_add_epi32(ni, bias), 23);
            return _mm_mul_ps(acc, _mm_castsi128_ps(scale));
        }

        // ============================================================
        //  BF16 software shim
        // ============================================================

        // Convert 4 BF16 elements (packed in the low 64 bits of a __m128i)
        // to 4 FP32 (__m128).
        inline auto bf16_to_f32_x4(__m128i v) -> __m128
        {
            __m128i widened = _mm_cvtepu16_epi32(v);
            widened         = _mm_slli_epi32(widened, 16);
            return _mm_castsi128_ps(widened);
        }

        inline auto f32_to_bf16_x4(__m128 v) -> __m128i
        {
            const __m128i bits       = _mm_castps_si128(v);
            const __m128i round_bias = _mm_set1_epi32(0x7FFF);
            const __m128i lsb        = _mm_and_si128(_mm_srli_epi32(bits, 16),
                                                       _mm_set1_epi32(1));
            const __m128i rounded    = _mm_add_epi32(bits, _mm_add_epi32(round_bias, lsb));

            __m128i bf16 = _mm_srli_epi32(rounded, 16);

            const __m128i nan_mask = _mm_castps_si128(_mm_cmpunord_ps(v, v));
            bf16 = _mm_blendv_epi8(bf16, _mm_set1_epi32(0x7FC0), nan_mask);

            // pack 4x32-bit lanes down to 4x16-bit, low 64 bits of the result
            return _mm_packus_epi32(bf16, _mm_setzero_si128());
        }

        inline auto load_bf16_raw(const void* p) -> __m128i
        {
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        }

        // ---- Split 8 BF16 elements into two groups of 4 ----
        // lo = elements [0..3], hi = elements [4..7], each in the low
        // 64 bits of the returned __m128i.
        inline auto split_bf16(const __m128i packed) -> bf16_pair
        {
            return{
                .lo = packed,
                .hi = _mm_srli_si128(packed, 8),
            };
        }

        // ---- bf16_to_f32: takes one half (4 BF16 in __m128i) → __m128 ----
        inline auto bf16_to_f32(__m128i v) -> __m128
        {
            return bf16_to_f32_x4(v);
        }

        // ---- f32_to_bf16: takes 4 FP32 → 4 BF16 packed in __m128i ----
        inline auto f32_to_bf16(__m128 v) -> __m128i
        {
            return f32_to_bf16_x4(v);
        }

        // ---- store_bf16: stores 4 BF16 from the low 64 bits of __m128i ----
        inline void store_bf16(void* p, __m128i v)
        {
            _mm_storel_epi64(reinterpret_cast<__m128i*>(p), v);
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
            for (; i + 4 <= total; i += 4)
            {
                const __m128i raw  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
                const __m128  fp32 = bf16_to_f32_x4(raw);
                _mm_storeu_ps(dst + i, fp32);
            }
            for (; i < total; ++i)
                dst[i] = scalar_to_float(src[i]);
        }

        inline void convert_fp32_to_bf16(const float* src, __bf16* dst, std::size_t total) noexcept
        {
            std::size_t i = 0;
            for (; i + 4 <= total; i += 4)
            {
                const __m128i packed = f32_to_bf16_x4(_mm_loadu_ps(src + i));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), packed);
            }
            for (; i < total; ++i)
                dst[i] = scalar_to_bf16(src[i]);
        }

// a, b each carry 4x32-bit lanes, where every 32-bit lane packs a pair of
// adjacent BF16 values (8 BF16 total per register), matching BF16_LANE_WIDTH.
static auto dpbf16(__m128 acc, __m128i a, __m128i b) -> __m128
{
    const __m128i mask_high = _mm_set1_epi32(static_cast<int>(0xFFFF0000u));

    const __m128 a_even = _mm_castsi128_ps(_mm_slli_epi32(a, 16));
    const __m128 b_even = _mm_castsi128_ps(_mm_slli_epi32(b, 16));

    const __m128 a_odd  = _mm_castsi128_ps(_mm_and_si128(a, mask_high));
    const __m128 b_odd  = _mm_castsi128_ps(_mm_and_si128(b, mask_high));

    acc = _mm_fmadd_ps(a_even, b_even, acc);
    acc = _mm_fmadd_ps(a_odd,  b_odd,  acc);

    return acc;
}

    }
}