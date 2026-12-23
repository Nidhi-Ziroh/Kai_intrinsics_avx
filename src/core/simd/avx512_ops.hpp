#pragma once
#ifdef __AVX512F__
    #include <bit>
    #include <cmath>
    #include <cstdint>
    #include <immintrin.h>
    #include <numbers>

namespace simd {
    namespace avx512 {

        // ============================================================
        //  Constants
        // ============================================================
        inline constexpr int FP32_LANE_WIDTH = 16;
        inline constexpr int BF16_LANE_WIDTH = 32;

        // ---- Load / Store ----
        inline auto load(const float* ptr) -> __m512 { return _mm512_loadu_ps(ptr); }
        inline void store(float* ptr, __m512 v) { _mm512_storeu_ps(ptr, v); }
        inline void stream_store(float* ptr, __m512 v) { _mm512_stream_ps(ptr, v); }
        inline auto set1(float val) -> __m512 { return _mm512_set1_ps(val); }
        inline auto zero() -> __m512 { return _mm512_setzero_ps(); }

        // ---- INT32 load/store + arithmetic ----
        inline constexpr int INT32_LANE_WIDTH = 16;
        inline auto load_i32(const std::int32_t* ptr) -> __m512i { return _mm512_loadu_si512(ptr); }
        inline void store_i32(std::int32_t* ptr, __m512i v) { _mm512_storeu_si512(ptr, v); }
        inline auto add_i32(__m512i a, __m512i b) -> __m512i { return _mm512_add_epi32(a, b); }
        inline auto cvt_i32_f32(__m512i v) -> __m512 { return _mm512_cvtepi32_ps(v); }
        // fp32 -> int32, round to nearest even (default MXCSR mode).
        inline auto cvt_f32_i32(__m512 v) -> __m512i { return _mm512_cvtps_epi32(v); }
        // Saturate 16 int32 lanes to int8 and store FP32_LANE_WIDTH bytes.
        inline void store_i8_saturate(std::int8_t* ptr, __m512i v)
        {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr), _mm512_cvtsepi32_epi8(v));
        }

        // ============================================================
        //  BF16 Load / Store
        // ============================================================
        inline auto load_bf16_raw(const void* ptr) -> __m512i { return _mm512_loadu_epi16(ptr); }
        inline auto load_bf16(const void* ptr) -> __m512bh
        {
            auto raw = _mm512_loadu_epi16(ptr);
            return std::bit_cast<__m512bh>(raw);
        }
        inline void store_bf16(void* ptr, __m256bh v)
        {
            _mm256_storeu_epi16(ptr, std::bit_cast<__m256i>(v));
        }
        inline void store_bf16_raw(void* ptr, __m256i v) { _mm256_storeu_epi16(ptr, v); }
        inline auto zero_bf16() -> __m256i { return _mm256_setzero_si256(); }
        inline auto scalar_to_bf16(float v) -> __bf16 { return _mm_cvtness_sbh(v); }
        inline auto scalar_to_float(__bf16 v) -> float { return _mm_cvtsbh_ss(v); }
        
        inline auto bf16_to_float_portable(__bf16 v) -> float
        {
            std::uint32_t bits = static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(v));
            bits               = bits << 16;
            return std::bit_cast<float>(bits);
        }

        // ============================================================
        //  BF16 <-> FP32 Conversion
        // ============================================================

        /// Split a 512-bit register of 32×BF16 into two 256-bit BF16 halves
        struct bf16_pair
        {
            __m256bh lo;
            __m256bh hi;
        };

        inline auto split_bf16(const __m512i packed) -> bf16_pair
        {
            return {
                .lo = std::bit_cast<__m256bh>(_mm512_castsi512_si256(packed)),
                .hi = std::bit_cast<__m256bh>(_mm512_extracti64x4_epi64(packed, 1)),
            };
        }

        inline auto bf16_to_f32(__m256bh v) -> __m512 { return _mm512_cvtpbh_ps(v); }
        inline auto f32_to_bf16(__m512 v) -> __m256bh { return _mm512_cvtneps_pbh(v); }

        // ============================================================
        //  BF16 Dot-Product Accumulate  (AVX-512 BF16 extension)
        // ============================================================
        inline auto dpbf16(__m512 acc, __m512bh a, __m512bh b) -> __m512
        {
            return _mm512_dpbf16_ps(acc, a, b);
        }
        inline auto dpbf16_shim(__m512 acc, __m512bh a, __m512bh b) -> __m512
        {
            const __m512i mask_high = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
            const __m512i a_raw     = std::bit_cast<__m512i>(a);
            const __m512i b_raw     = std::bit_cast<__m512i>(b);

            // Even lane: low 16 bits → shift left to occupy fp32 exponent/mantissa.
            const __m512 a_even = std::bit_cast<__m512>(_mm512_slli_epi32(a_raw, 16));
            const __m512 b_even = std::bit_cast<__m512>(_mm512_slli_epi32(b_raw, 16));
            // Odd lane: high 16 bits → zero the low half.
            const __m512 a_odd = std::bit_cast<__m512>(_mm512_and_si512(a_raw, mask_high));
            const __m512 b_odd = std::bit_cast<__m512>(_mm512_and_si512(b_raw, mask_high));

            acc = _mm512_fmadd_ps(a_even, b_even, acc);
            acc = _mm512_fmadd_ps(a_odd, b_odd, acc);
            return acc;
        }

        // ============================================================
        //  FP32 Horizontal Reduction
        // ============================================================
        inline auto reduce_add_f32(__m512 v) -> float { return _mm512_reduce_add_ps(v); }
        inline auto reduce_max_f32(__m512 v) -> float { return _mm512_reduce_max_ps(v); }

        // ============================================================
        //  FP32 Arithmetic
        // ============================================================
        inline auto mul_f32(__m512 a, __m512 b) -> __m512 { return _mm512_mul_ps(a, b); }
        inline auto div_f32(__m512 a, __m512 b) -> __m512 { return _mm512_div_ps(a, b); }
        inline auto add_f32(__m512 a, __m512 b) -> __m512 { return _mm512_add_ps(a, b); }
        inline auto sub_f32(__m512 a, __m512 b) -> __m512 { return _mm512_sub_ps(a, b); }
        inline auto max_f32(__m512 a, __m512 b) -> __m512 { return _mm512_max_ps(a, b); }
        inline auto min_f32(__m512 a, __m512 b) -> __m512 { return _mm512_min_ps(a, b); }
        inline auto abs_f32(__m512 v) -> __m512 { return _mm512_abs_ps(v); }
        inline auto mul_acc_f32(__m512 a, __m512 b, __m512 acc) -> __m512
        {
            return _mm512_fmadd_ps(a, b, acc);
        }

        // ============================================================
        //  Math Operations
        // ============================================================
        inline auto floor(__m512 v) -> __m512 { return _mm512_floor_ps(v); }
        inline auto scale(__m512 a, __m512 b) -> __m512 { return _mm512_scalef_ps(a, b); }
        inline auto mask_mov(__m512 src, __mmask16 mask, __m512 dst) -> __m512
        {
            return _mm512_mask_mov_ps(src, mask, dst);
        }

        // ============================================================
        //  FP32 Exponential  (range-reduced 5-term Taylor)
        // ============================================================
        inline auto exp_f32(__m512 v) -> __m512
        {
            constexpr float INV_LN2 = std::numbers::log2e_v<float>;
            constexpr float LN2     = std::numbers::ln2_v<float>;

            const __mmask16 is_neg_inf =
                _mm512_cmp_ps_mask(v, _mm512_set1_ps(-INFINITY), _CMP_EQ_OQ);

            const __m512 n = _mm512_floor_ps(_mm512_mul_ps(v, _mm512_set1_ps(INV_LN2)));
            const __m512 r = _mm512_sub_ps(v, _mm512_mul_ps(n, _mm512_set1_ps(LN2)));

            __m512 acc = _mm512_set1_ps(0.00833333333333F);
            acc        = _mm512_fmadd_ps(r, acc, _mm512_set1_ps(0.04166666666666F));
            acc        = _mm512_fmadd_ps(r, acc, _mm512_set1_ps(0.16666666666666F));
            acc        = _mm512_fmadd_ps(r, acc, _mm512_set1_ps(0.5F));
            acc        = _mm512_fmadd_ps(r, acc, _mm512_set1_ps(1.0F));
            acc        = _mm512_fmadd_ps(r, acc, _mm512_set1_ps(1.0F));

            const __m512 result = _mm512_scalef_ps(acc, n);
            return _mm512_mask_mov_ps(result, is_neg_inf, _mm512_setzero_ps());
        }

        // TODO: refactor
        //  broadcast a bf16 pair at position k from a row into all 16 lanes
        //  reads 4 bytes at &row[k] as int32 and broadcasts: lane = [bf16_k, bf16_k1]
        inline __attribute__((always_inline)) auto
        broadcast_bf16_pair(const __bf16* row, std::size_t k) -> __m512bh
        {
            return std::bit_cast<__m512bh>(
                _mm512_set1_epi32(*reinterpret_cast<const int*>(&row[k])));
        }
        //  broadcast a single fp32 value at position k from a row into all 16 lanes
        inline __attribute__((always_inline)) auto broadcast_fp32(const float* row, std::size_t k)
            -> __m512
        {
            return std::bit_cast<__m512>(_mm512_set1_ps(*reinterpret_cast<const float*>(&row[k])));
        }
    } // namespace avx512
} // namespace simd

#endif
