#pragma once

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    #include "core/simd/amx_ops.hpp"
    #include "core/simd/avx512_fma.hpp"
    #include "core/simd/avx512_ops.hpp"
#elif defined(__aarch64__) || defined(__ARM_NEON)
    #include "core/simd/neon_fma.hpp"
    #include "core/simd/neon_ops.hpp"
    // sve_ops.hpp is written in SVE sizeless vector types, which the compiler
    // rejects outright on a target without +sve -- so it cannot be included
    // unconditionally on aarch64. Guarding it (and the three SVE structs below)
    // is what lets ops<neon_tag> be built on its own.
    #if defined(__ARM_FEATURE_SVE)
        #include "core/simd/sve_ops.hpp"
    #endif
#endif

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace simd {
    namespace dispatch {

        // ============================================================
        //  Backend enum + compile-time tag types (architecture-agnostic)
        // ============================================================
        enum class backend : std::uint8_t
        {
            none       = 0,
            avx512     = 1,
            avx512_fma = 2, // AVX-512 + AVX-512BF16 (dpbf16 path)
            amx        = 3,
            sve        = 4, // ARM SVE (Scalable Vector Extension)
            neon       = 5, // ARM NEON
        };

        struct avx512_tag
        {
            static constexpr backend value = backend::avx512;
        };
        struct avx512_fma_tag
        {
            static constexpr backend value = backend::avx512_fma;
        };
        struct amx_tag
        {
            static constexpr backend value = backend::amx;
        };
        struct sve_tag
        {
            static constexpr backend value = backend::sve;
        };
        struct neon_tag
        {
            static constexpr backend value = backend::neon;
        };

        // Tag-dispatched ops surface — primary template intentionally undefined.
        // Platform-specific specialisations follow in guarded sections below.
        template <class Tag>
        struct ops;

#if defined(__x86_64__) || defined(_M_X64) ||                                                      \
    defined(__i386__) // 64 bit linux||64 bit win||32 bit linux

        // ============================================================
        //  Runtime feature flags (x86 only)
        //  Detected once at startup via __builtin_cpu_supports(); the
        //  binary must still be compiled with the matching -m flags so
        //  the relevant ops<Tag> specialisations are emitted. The flags
        //  fully determine the backend: pack_b/update_column pick the
        //  matching B layout at weight load and the entry points below
        //  pick the matching kernels, so AMX machines run AMX and
        //  AVX-512-only machines run the dpbf16/VNNI path.
        // ============================================================
        inline const bool kHasAmxBf16 =
            __builtin_cpu_supports("amx-bf16") && amx::set_tiledata_use();
        inline const bool kHasAmxInt8    = __builtin_cpu_supports("amx-int8");
        inline const bool kHasAvx512Bf16 = __builtin_cpu_supports("avx512bf16");
        inline const bool kHasAvx512Vnni = __builtin_cpu_supports("avx512vnni");
        inline const bool kHasAvx512F    = __builtin_cpu_supports("avx512f");

        // ============================================================
        //  Core primitives: AVX-512F + AVX-512BW (no BF16 instructions).
        //  Every supported tag inherits these; the BF16↔FP32 conversion
        //  helpers live in a separate mixin so they can be specialised
        //  per backend (native intrinsics vs software shim).
        // ============================================================
        struct primitives_avx512
        {
            using vec_type = __m512;

            // ---- Lane widths ----
            static constexpr std::size_t FP32_LANE_WIDTH = avx512::FP32_LANE_WIDTH;
            static constexpr std::size_t BF16_LANE_WIDTH = avx512::BF16_LANE_WIDTH;

            // ---- FP32 load/store ----
            static auto load(const float* p) -> __m512 { return avx512::load(p); }
            static void store(float* p, __m512 v) { avx512::store(p, v); }
            static void stream_store(float* p, __m512 v) { avx512::stream_store(p, v); }
            static auto set1(float v) -> __m512 { return avx512::set1(v); }
            static auto zero() -> __m512 { return avx512::zero(); }

            // ---- INT32 load/store + arithmetic ----
            static constexpr std::size_t INT32_LANE_WIDTH = avx512::INT32_LANE_WIDTH;
            static auto load_i32(const std::int32_t* p) -> __m512i { return avx512::load_i32(p); }
            static void store_i32(std::int32_t* p, __m512i v) { avx512::store_i32(p, v); }
            static auto add_i32(__m512i a, __m512i b) -> __m512i { return avx512::add_i32(a, b); }
            static auto cvt_i32_f32(__m512i v) -> __m512 { return avx512::cvt_i32_f32(v); }
            static auto cvt_f32_i32(__m512 v) -> __m512i { return avx512::cvt_f32_i32(v); }
            static void store_i8_saturate(std::int8_t* p, __m512i v)
            {
                avx512::store_i8_saturate(p, v);
            }

            // ---- BF16 raw load/store (no conversion — pure AVX-512BW) ----
            static auto load_bf16(const void* p) -> __m512bh { return avx512::load_bf16(p); }
            static auto load_bf16_raw(const void* p) -> __m512i { return avx512::load_bf16_raw(p); }
            static void store_bf16(void* p, __m256bh v) { avx512::store_bf16(p, v); }
            static void store_bf16_raw(void* p, __m256i v) { avx512::store_bf16_raw(p, v); }
            static auto zero_bf16() -> __m256i { return avx512::zero_bf16(); }
            // bf16 elements written by one store_bf16_raw(). Note this is NOT
            // BF16_LANE_WIDTH: the AVX-512 bf16 API computes on __m512bh (32
            // elements) but stores through __m256i (16). On SVE the same call
            // writes a full register, so the two backends disagree and callers
            // must stride by this rather than by either lane-width constant.
            inline static constexpr std::size_t BF16_STORE_WIDTH = 16;
            static auto split_bf16(__m512i packed) -> avx512::bf16_pair
            {
                return avx512::split_bf16(packed);
            }

            // ---- Arithmetic ----
            static auto add(__m512 a, __m512 b) -> __m512 { return avx512::add_f32(a, b); }
            static auto sub(__m512 a, __m512 b) -> __m512 { return avx512::sub_f32(a, b); }
            static auto mul(__m512 a, __m512 b) -> __m512 { return avx512::mul_f32(a, b); }
            static auto div(__m512 a, __m512 b) -> __m512 { return avx512::div_f32(a, b); }
            static auto max(__m512 a, __m512 b) -> __m512 { return avx512::max_f32(a, b); }
            static auto min(__m512 a, __m512 b) -> __m512 { return avx512::min_f32(a, b); }
            static auto abs(__m512 v) -> __m512 { return avx512::abs_f32(v); }
            static auto fma(__m512 a, __m512 b, __m512 acc) -> __m512
            {
                return avx512::mul_acc_f32(a, b, acc);
            }
            static auto scale(__m512 a, __m512 b) -> __m512 { return avx512::scale(a, b); }
            static auto mask_mov(__m512 src, __mmask16 mask, __m512 dst) -> __m512
            {
                return avx512::mask_mov(src, mask, dst);
            }
            // Ordered, non-signalling equality. Returns the backend's native mask
            // type, so callers must pass the result straight to mask_mov.
            static auto cmp_eq(__m512 a, __m512 b) -> __mmask16
            {
                return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ);
            }
            static auto cmp_gt(__m512 a, __m512 b) -> __mmask16
            {
                return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ);
            }
            static auto cmp_lt(__m512 a, __m512 b) -> __mmask16
            {
                return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ);
            }

            // ---- Reductions / math ----
            static auto reduce_add(__m512 v) -> float { return avx512::reduce_add_f32(v); }
            static auto reduce_max(__m512 v) -> float { return avx512::reduce_max_f32(v); }
            static auto exp(__m512 v) -> __m512 { return avx512::exp_f32(v); }
            static auto floor(__m512 v) -> __m512 { return avx512::floor(v); }
            // ---- Permute: swap adjacent pairs [a,b,c,d,...] → [b,a,d,c,...] ----
            static auto permute_adjacent_pairs(__m512 v) -> __m512
            {
                return _mm512_permute_ps(v, 0xB1);
            }
            static auto tanh(vec_type v) noexcept -> vec_type
            {
    #if defined(__INTEL_COMPILER) || defined(__INTEL_LLVM_COMPILER)
                return _mm512_tanh_ps(v);
    #else
                std::array<float, FP32_LANE_WIDTH> buf{};
                avx512::store(buf.data(), v);
                for (auto& f : buf) { f = std::tanh(f); }
                return avx512::load(buf.data());
    #endif
            }
        };

        // ============================================================
        //  BF16↔FP32 conversion + dpbf16 — software shim.
        //  Pure AVX-512F: bit-manipulation conversions and two FMAs in
        //  place of the dpbf16 instruction. Used by ops<avx512_tag>.
        // ============================================================
        struct bf16_conv_shim_avx512
        {
            static auto bf16_to_f32(__m256bh v) -> __m512
            {
                __m512i widened = _mm512_cvtepu16_epi32(std::bit_cast<__m256i>(v));
                widened         = _mm512_slli_epi32(widened, 16);
                return std::bit_cast<__m512>(widened);
            }
            static auto f32_to_bf16(__m512 v) -> __m256bh
            {
                const __m512i bits = std::bit_cast<__m512i>(v);
                // Round-to-nearest-even: bits += ((bits >> 16) & 1) + 0x7FFF; then >> 16.
                const __m512i lsb =
                    _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
                const __m512i rounded =
                    _mm512_add_epi32(_mm512_add_epi32(bits, lsb), _mm512_set1_epi32(0x7FFF));
                __m512i bf16_32 = _mm512_srli_epi32(rounded, 16);
                // Replace NaN with canonical 0x7FC0.
                const __mmask16 is_nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
                bf16_32 = _mm512_mask_blend_epi32(is_nan, bf16_32, _mm512_set1_epi32(0x7FC0));
                return std::bit_cast<__m256bh>(_mm512_cvtepi32_epi16(bf16_32));
            }
            static auto scalar_to_bf16(float v) -> __bf16
            {
                if (v != v) { return std::bit_cast<__bf16>(static_cast<std::uint16_t>(0x7FC0)); }
                const std::uint32_t bits    = std::bit_cast<std::uint32_t>(v);
                const std::uint32_t lsb     = (bits >> 16) & 1u;
                const std::uint32_t rounded = bits + lsb + 0x7FFFu;
                return std::bit_cast<__bf16>(static_cast<std::uint16_t>(rounded >> 16));
            }
            static auto scalar_to_float(__bf16 v) -> float
            {
                const auto raw = static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(v));
                return std::bit_cast<float>(raw << 16);
            }
            // Software fallback for _mm512_dpbf16_ps.
            // Matches the hardware semantics: for i in 0..15,
            //   acc[i] += bf16_to_f32(a[2i]) * bf16_to_f32(b[2i])
            //           + bf16_to_f32(a[2i+1]) * bf16_to_f32(b[2i+1])
            // Two FMAs instead of one dpbf16 — roughly 2× the latency.
            static auto dpbf16(__m512 acc, __m512bh a, __m512bh b) -> __m512
            {
                const __m512i mask_high = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
                const __m512i a_raw     = std::bit_cast<__m512i>(a);
                const __m512i b_raw     = std::bit_cast<__m512i>(b);

                // Even BF16 lane → low 16 of each dword. Shift left 16 to materialise it
                // as the upper half of a fp32 (BF16 = fp32 with the low 16 bits zeroed).
                const __m512 a_even = std::bit_cast<__m512>(_mm512_slli_epi32(a_raw, 16));
                const __m512 b_even = std::bit_cast<__m512>(_mm512_slli_epi32(b_raw, 16));
                // Odd BF16 lane → high 16 of each dword. Zero the low 16.
                const __m512 a_odd = std::bit_cast<__m512>(_mm512_and_si512(a_raw, mask_high));
                const __m512 b_odd = std::bit_cast<__m512>(_mm512_and_si512(b_raw, mask_high));

                acc = _mm512_fmadd_ps(a_even, b_even, acc);
                acc = _mm512_fmadd_ps(a_odd, b_odd, acc);
                return acc;
            }
        };

        // ============================================================
        //  BF16↔FP32 conversion + dpbf16 — native (AVX-512BF16).
        //  Used by ops<avx512_fma_tag> and ops<amx_tag>; both rely on
        //  the BF16 instruction set being available.
        // ============================================================
        struct bf16_conv_native_avx512
        {
            static auto bf16_to_f32(__m256bh v) -> __m512 { return avx512::bf16_to_f32(v); }
            static auto f32_to_bf16(__m512 v) -> __m256bh { return avx512::f32_to_bf16(v); }
            static auto scalar_to_bf16(float v) -> __bf16 { return avx512::scalar_to_bf16(v); }
            static auto scalar_to_float(__bf16 v) -> float { return avx512::scalar_to_float(v); }
            static auto dpbf16(__m512 acc, __m512bh a, __m512bh b) -> __m512
            {
                return avx512::dpbf16(acc, a, b);
            }
            static auto broadcast_bf16_pair(const __bf16* row, std::size_t k) -> __m512bh
            {
                return avx512::broadcast_bf16_pair(row, k);
            }
        };

        // ---------- AVX512 (no bf16 dot, no AMX) ----------
        template <>
        struct ops<avx512_tag> : primitives_avx512, bf16_conv_shim_avx512
        {
            static void gemm_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
            }

            static void gemv_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
            }

            static void gemm_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                // To be implemented
            }

            static void gemv_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                // To be implemented
            }

            static void gemm_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
            }

            static void gemv_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
            }
        };

        // ---------- AVX512 + AVX512BF16 (dpbf16) ----------
        template <>
        struct ops<avx512_fma_tag> : primitives_avx512, bf16_conv_native_avx512
        {
            static void gemm_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                avx512::gemm_rm_rm_pack(
                    out,
                    a,
                    b,
                    m_rows,
                    a_col_cap,
                    out_col_cap,
                    k_cols,
                    n_cols,
                    accumulate);
            }

            static void gemv_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                avx512::gemv_rm_rm_pack(out, a, b, k_cols, n_cols, accumulate);
            }

            static void gemm_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                avx512::gemm_rm_rm_pack_bias(
                    out,
                    a,
                    b,
                    bias,
                    m_rows,
                    a_col_cap,
                    k_cols,
                    n_cols,
                    accumulate);
            }

            static void gemv_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                avx512::gemv_rm_rm_pack_bias(out, a, b, bias, k_cols, n_cols, accumulate);
            }

    #ifdef __AVX512VNNI__
            // int8 x int8 -> int32 over the K-quad interleaved layout
            // (interleave_row_quad); the VNNI counterpart of the AMX int8 ops.
            static void gemv_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                avx512::gemv_rm_rm_pack(out, a, b, k_cols, n_cols, accumulate);
            }

            static void gemm_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                avx512::gemm_rm_rm_pack(
                    out,
                    a,
                    b,
                    m_rows,
                    a_col_cap,
                    out_col_cap,
                    k_cols,
                    n_cols,
                    accumulate);
            }
    #endif

            static void gemm_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
            }

            static void gemv_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
            }
        };

        // ---------- AMX (bf16 tiles) ----------
        // Forwards to simd::amx::* which already match the AMX-style
        // signature used by the dispatcher.
        template <>
        struct ops<amx_tag> : primitives_avx512, bf16_conv_native_avx512
        {
            static void gemm_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                amx::gemm_rm_rm_tm(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }

            static void gemv_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                amx::gemv_rm_rm_tm(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
            }

            // int8 × int8 → int32 GEMV (AMX-INT8). No AVX512 fallback
            // in this codebase — call sites must build with -mamx-int8.
            static void gemv_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                amx::gemv_rm_rm_tm(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
            }

            static void gemm_i8(
                std::int32_t* out,
                const int8_t* a,
                const int8_t* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                amx::gemm_rm_rm_tm(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }

            static void gemm_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                amx::gemm_rm_rm_tm_bias(
                    out,
                    a,
                    b,
                    bias,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }

            static void gemv_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                amx::gemv_rm_rm_tm_bias(
                    out,
                    a,
                    b,
                    bias,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
            }

            // fp32 falls back to AVX512 — AMX has no native fp32 multiply.
            static void gemm_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
            }

            static void gemv_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
            }
        };

        // ============================================================
        //  Runtime-dispatching default ops types
        //  Drop-in replacements for the removed compile-time aliases.
        //  Primitive ops come from primitives_avx512 (identical across all
        //  backends). BF16 conversion and dpbf16 branch at runtime.
        // ============================================================
        struct default_bf16_ops : primitives_avx512
        {
            static auto bf16_to_f32(__m256bh v) -> __m512
            {
    #ifdef __AVX512BF16__
                if (kHasAvx512Bf16) { return bf16_conv_native_avx512::bf16_to_f32(v); }
    #endif
                return bf16_conv_shim_avx512::bf16_to_f32(v);
            }
            static auto f32_to_bf16(__m512 v) -> __m256bh
            {
    #ifdef __AVX512BF16__
                if (kHasAvx512Bf16) { return bf16_conv_native_avx512::f32_to_bf16(v); }
    #endif
                return bf16_conv_shim_avx512::f32_to_bf16(v);
            }
            static auto scalar_to_bf16(float v) -> __bf16
            {
    #ifdef __AVX512BF16__
                if (kHasAvx512Bf16) { return bf16_conv_native_avx512::scalar_to_bf16(v); }
    #endif
                return bf16_conv_shim_avx512::scalar_to_bf16(v);
            }
            static auto scalar_to_float(__bf16 v) -> float
            {
    #ifdef __AVX512BF16__
                if (kHasAvx512Bf16) { return bf16_conv_native_avx512::scalar_to_float(v); }
    #endif
                return bf16_conv_shim_avx512::scalar_to_float(v);
            }
            static auto dpbf16(__m512 acc, __m512bh a, __m512bh b) -> __m512
            {
    #ifdef __AVX512BF16__
                if (kHasAvx512Bf16) { return bf16_conv_native_avx512::dpbf16(acc, a, b); }
    #endif
                return bf16_conv_shim_avx512::dpbf16(acc, a, b);
            }
    #ifdef __AVX512BF16__
            static auto broadcast_bf16_pair(const __bf16* row, std::size_t k) -> __m512bh
            {
                return bf16_conv_native_avx512::broadcast_bf16_pair(row, k);
            }
    #endif
        };

        using default_fp32_ops = ops<avx512_tag>;

        // ============================================================
        //  Runtime-dispatched entry points
        //  Select the strongest backend the CPU actually supports.
        //  Override per-call with ops<Tag>::… if you need a specific backend.
        // ============================================================
        inline void gemm_bf16(
            float* out,
            const __bf16* a,
            const __bf16* b,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
    #ifdef __AMX_BF16__
            if (kHasAmxBf16)
            {
                ops<amx_tag>::gemm_bf16(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
                return;
            }
    #endif
    #ifdef __AVX512BF16__
            if (kHasAvx512Bf16)
            {
                ops<avx512_fma_tag>::gemm_bf16(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
                return;
            }
    #endif
            ops<avx512_tag>::gemm_bf16(
                out,
                a,
                b,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_bf16(
            float* out,
            const __bf16* a,
            const __bf16* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
    #ifdef __AMX_BF16__
            if (kHasAmxBf16)
            {
                ops<amx_tag>::gemv_bf16(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
                return;
            }
    #endif
    #ifdef __AVX512BF16__
            if (kHasAvx512Bf16)
            {
                ops<avx512_fma_tag>::gemv_bf16(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
                return;
            }
    #endif
            ops<avx512_tag>::gemv_bf16(
                out,
                a,
                b,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

        inline void gemm_fp32(
            float* out,
            const float* a,
            const float* b,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
            ops<avx512_tag>::gemm_fp32(
                out,
                a,
                b,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_fp32(
            float* out,
            const float* a,
            const float* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
            ops<avx512_tag>::gemv_fp32(
                out,
                a,
                b,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

        // int8 GEMV — needs AMX-INT8 or AVX512-VNNI at build time; callers on
        // builds with neither get an "undeclared identifier" error.
    #if defined(__AMX_INT8__) || defined(__AVX512VNNI__)
        inline void gemv_i8(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
        #ifdef __AMX_INT8__
            if (kHasAmxInt8)
            {
                ops<amx_tag>::gemv_i8(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
                return;
            }
        #endif
        #ifdef __AVX512VNNI__
            // Non-AMX machines: pack_b quad-interleaves int8 B, and the VNNI
            // kernels consume that layout.
            if (kHasAvx512Vnni)
            {
                ops<avx512_fma_tag>::gemv_i8(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
            }
        #endif
        }
    #endif
        inline void gemm_i8(
            std::int32_t* out,
            const int8_t* a,
            const int8_t* b,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
    #ifdef __AMX_INT8__
            if (kHasAmxInt8)
            {
                ops<amx_tag>::gemm_i8(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
                return;
            }
    #endif
    #ifdef __AVX512VNNI__
            // Non-AMX machines: pack_b quad-interleaves int8 B, and the VNNI
            // kernels consume that layout.
            if (kHasAvx512Vnni)
            {
                ops<avx512_fma_tag>::gemm_i8(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
                return;
            }
    #endif
        }

        // Bias variants — only AMX has native bias kernels. For other
        // backends, pre-fill the output with bias then accumulate.
        inline void gemm_bf16_bias(
            float* out,
            const __bf16* a,
            const __bf16* b,
            float* bias,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
    #ifdef __AMX_BF16__
            if (kHasAmxBf16)
            {
                ops<amx_tag>::gemm_bf16_bias(
                    out,
                    a,
                    b,
                    bias,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
                return;
            }
    #endif
    #ifdef __AVX512BF16__
            if (kHasAvx512Bf16)
            {
                ops<avx512_fma_tag>::gemm_bf16_bias(
                    out,
                    a,
                    b,
                    bias,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
                return;
            }
    #endif
            ops<avx512_tag>::gemm_bf16_bias(
                out,
                a,
                b,
                bias,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_bf16_bias(
            float* out,
            const __bf16* a,
            const __bf16* b,
            float* bias,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
    #ifdef __AMX_BF16__
            if (kHasAmxBf16)
            {
                ops<amx_tag>::gemv_bf16_bias(
                    out,
                    a,
                    b,
                    bias,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
                return;
            }
    #endif
    #ifdef __AVX512BF16__
            if (kHasAvx512Bf16)
            {
                ops<avx512_fma_tag>::gemv_bf16_bias(
                    out,
                    a,
                    b,
                    bias,
                    k_cols,
                    n_cols,
                    a_cap,
                    b_col_cap,
                    out_cap,
                    accumulate);
                return;
            }
    #endif
            ops<avx512_tag>::gemv_bf16_bias(
                out,
                a,
                b,
                bias,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

#endif // x86

        // ============================================================
        //  ARM NEON backend
        // ============================================================
#if defined(__aarch64__) || defined(__ARM_NEON)
    #if defined(__ARM_FEATURE_SVE)
        struct primitives_sve
        {
            using vec_type = svfloat32_t;

            inline static const std::size_t FP32_LANE_WIDTH_CONSTEXPR = 4; // 128b Register
            inline static const std::size_t FP32_LANE_WIDTH           = svcntw();
            inline static const std::size_t BF16_LANE_WIDTH           = svcnth();

            static auto load(const float* p) -> svfloat32_t { return sve::load(p); }
            static auto load(const float* p, svbool_t pg) -> svfloat32_t
            {
                return sve::load(p, pg);
            }
            static void store(float* p, svfloat32_t v) { sve::store(p, v); }
            static void stream_store(float* p, svfloat32_t v) { sve::stream_store(p, v); }
            static auto set1(float v) -> svfloat32_t { return sve::set1(v); }
            static auto zero() -> svfloat32_t { return sve::zero(); }

            // ---- INT32 load/store + arithmetic ----
            // Sizeless like FP32_LANE_WIDTH: SVE's vector length is a runtime
            // property, so this cannot be constexpr the way the AVX-512 and NEON
            // backends declare it.
            inline static const std::size_t INT32_LANE_WIDTH = svcntw();

            static auto load_i32(const std::int32_t* p) -> svint32_t { return sve::load_i32(p); }
            static void store_i32(std::int32_t* p, svint32_t v) { sve::store_i32(p, v); }
            static auto add_i32(svint32_t a, svint32_t b) -> svint32_t
            {
                return sve::add_i32(a, b);
            }
            static auto cvt_i32_f32(svint32_t v) -> svfloat32_t { return sve::cvt_i32_f32(v); }
            static auto cvt_f32_i32(svfloat32_t v) -> svint32_t { return sve::cvt_f32_i32(v); }
            static void store_i8_saturate(std::int8_t* p, svint32_t v)
            {
                sve::store_i8_saturate(p, v);
            }
            static auto add(svfloat32_t a, svfloat32_t b) -> svfloat32_t { return sve::add(a, b); }
            static auto sub(svfloat32_t a, svfloat32_t b) -> svfloat32_t { return sve::sub(a, b); }
            static auto mul(svfloat32_t a, svfloat32_t b) -> svfloat32_t { return sve::mul(a, b); }
            static auto div(svfloat32_t a, svfloat32_t b) -> svfloat32_t { return sve::div(a, b); }
            static auto max(svfloat32_t a, svfloat32_t b) -> svfloat32_t { return sve::max(a, b); }
            static auto min(svfloat32_t a, svfloat32_t b) -> svfloat32_t { return sve::min(a, b); }
            static auto abs(svfloat32_t a) -> svfloat32_t { return sve::abs(a); }
            static auto fma(svfloat32_t a, svfloat32_t b, svfloat32_t acc) -> svfloat32_t
            {
                return sve::fma(a, b, acc);
            }
            static auto floor(svfloat32_t a) -> svfloat32_t { return sve::floor(a); }
            static auto scale(svfloat32_t a, svfloat32_t b) -> svfloat32_t
            {
                return sve::scale(a, b);
            }
            static auto mask_mov(svfloat32_t src, svbool_t mask, svfloat32_t dst) -> svfloat32_t
            {
                return sve::mask_mov(src, mask, dst);
            }
            static auto cmp_eq(svfloat32_t a, svfloat32_t b) -> svbool_t
            {
                return svcmpeq_f32(svptrue_b32(), a, b);
            }
            static auto cmp_gt(svfloat32_t a, svfloat32_t b) -> svbool_t
            {
                return svcmpgt_f32(svptrue_b32(), a, b);
            }
            static auto cmp_lt(svfloat32_t a, svfloat32_t b) -> svbool_t
            {
                return svcmplt_f32(svptrue_b32(), a, b);
            }
            static auto exp(svfloat32_t a) -> svfloat32_t { return sve::exp_f32(a); }
            static auto tanh(svfloat32_t a) -> svfloat32_t { return sve::tanh_f32(a); }
            static auto permute_adjacent_pairs(svfloat32_t v) -> svfloat32_t
            {
                return sve::permute_adjacent_pairs(v);
            }
            static auto reduce_add(svfloat32_t a) -> float32_t { return sve::reduce_add(a); }
            static auto reduce_max(svfloat32_t a) -> float32_t { return sve::reduce_max(a); }
            static auto load(const bfloat16_t* p) -> svbfloat16_t { return sve::load(p); }
            static auto load_bf16(const bfloat16_t* p) -> svbfloat16_t { return sve::load(p); }
            // void* overloads: ops<avx512_tag> and ops<neon_tag> both take raw
            // pointers here, and callers that hold bf16 as std::uint16_t rely on
            // that. Keep the SVE surface identical or those call sites stop
            // compiling only on this backend.
            static auto load_bf16(const void* p) -> svbfloat16_t { return sve::load_bf16_raw(p); }
            static auto store(bfloat16_t* p, svbfloat16_t a) -> void { sve::store_bf16(p, a); }
            static auto store_bf16(bfloat16_t* p, svbfloat16_t a) -> void { sve::store_bf16(p, a); }
            static auto store_bf16(void* p, svbfloat16_t a) -> void { sve::store_bf16_raw(p, a); }
            static auto store_bf16(bfloat16_t* p, svbfloat16_t a, svbool_t pg) -> void
            {
                sve::store_bf16(p, a, pg);
            }
            static auto store_bf16_raw(void* p, svbfloat16_t a) -> void
            {
                sve::store_bf16_raw(p, a);
            }
            static auto set1(bfloat16_t v) -> svbfloat16_t { return sve::set1(v); }
            static auto zero_bf16() -> svbfloat16_t { return sve::zero_bf16(); }
            // See the AVX-512 note: store_bf16_raw writes a full SVE register here,
            // so this is svcnth() and not FP32_LANE_WIDTH.
            inline static const std::size_t BF16_STORE_WIDTH = svcnth();
            static auto split_bf16(svbfloat16_t p) -> sve::svbf16_pair
            {
                return sve::split_bf16(p);
            }
            static auto load_bf16_raw(const void* p) -> svbfloat16_t
            {
                return sve::load_bf16_raw(p);
            }
            static auto dpbf16(svfloat32_t acc, svbfloat16_t a, svbfloat16_t b) -> svfloat32_t
            {
                return sve::dpbf16(acc, a, b);
            }
            static auto bf16_to_fp32(const __bf16* bf16_value) -> svfloat32_t
            {
                return sve::bf16_to_fp32(bf16_value);
            }
            static auto bf16_to_f32(const __bf16* bf16_value) -> svfloat32_t
            {
                return sve::bf16_to_fp32(bf16_value);
            }
            static auto bf16_to_fp32(const __bf16 bf16_value) noexcept -> float
            {
                return sve::bf16_to_fp32(bf16_value);
            }
            static auto bf16_to_f32(const __bf16 bf16_value) noexcept -> float
            {
                return sve::bf16_to_fp32(bf16_value);
            }

            static auto fp32_to_bf16(const float fp32_value) noexcept -> bfloat16_t
            {
                return sve::fp32_to_bf16(fp32_value);
            }
            static auto fp32_to_bf16(svfloat32_t v) -> svbfloat16_t { return sve::fp32_to_bf16(v); }
            static auto f32_to_bf16(svfloat32_t v) -> svbfloat16_t { return sve::fp32_to_bf16(v); }
            static auto fp32_to_bf16(svfloat32_t v, svfloat32_t w) -> svbfloat16_t
            {
                return sve::fp32_to_bf16(v, w);
            }
        };
    #endif // __ARM_FEATURE_SVE

        struct primitives_neon
        {
            using vec_type = float32x4_t;

            static constexpr std::size_t FP32_LANE_WIDTH = neon::FP32_LANE_WIDTH;
            static constexpr std::size_t BF16_LANE_WIDTH = neon::BF16_LANE_WIDTH;

            static auto load(const float* p) -> float32x4_t { return neon::load(p); }
            static void store(float* p, float32x4_t v) { neon::store(p, v); }
            static void stream_store(float* p, float32x4_t v) { neon::stream_store(p, v); }
            static auto set1(float v) -> float32x4_t { return neon::set1(v); }
            static auto zero() -> float32x4_t { return neon::zero(); }

            // // ---- INT32 load/store + arithmetic ----
            // static constexpr std::size_t INT32_LANE_WIDTH = neon::INT32_LANE_WIDTH;
            // static auto load_i32(const std::int32_t* p) -> int32x4_t { return neon::load_i32(p);
            // } static void store_i32(std::int32_t* p, int32x4_t v) { neon::store_i32(p, v); }
            // static auto add_i32(int32x4_t a, int32x4_t b) -> int32x4_t
            // {
            //     return neon::add_i32(a, b);
            // }
            // static auto cvt_i32_f32(int32x4_t v) -> float32x4_t { return neon::cvt_i32_f32(v); }
            // static auto cvt_f32_i32(float32x4_t v) -> int32x4_t { return neon::cvt_f32_i32(v); }
            // static void store_i8_saturate(std::int8_t* p, int32x4_t v)
            // {
            //     neon::store_i8_saturate(p, v);
            // }

            static auto add(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::add_f32(a, b);
            }
            static auto sub(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::sub_f32(a, b);
            }
            static auto mul(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::mul_f32(a, b);
            }
            static auto div(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::div_f32(a, b);
            }
            static auto max(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::max_f32(a, b);
            }
            static auto min(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::min_f32(a, b);
            }
            static auto abs(float32x4_t v) -> float32x4_t { return neon::abs_f32(v); }
            static auto fma(float32x4_t a, float32x4_t b, float32x4_t acc) -> float32x4_t
            {
                return neon::mul_acc_f32(a, b, acc);
            }
            static auto exp(float32x4_t v) -> float32x4_t { return neon::exp_f32(v); }
            static auto tanh(float32x4_t v) -> float32x4_t { return neon::tanh_f32(v); }

            static auto reduce_add(float32x4_t v) -> float { return neon::reduce_add_f32(v); }
            static auto reduce_max(float32x4_t v) -> float { return neon::reduce_max_f32(v); }

            // ---- Permute: swap adjacent pairs ----
            static auto permute_adjacent_pairs(float32x4_t v) -> float32x4_t
            {
                return neon::permute_adjacent_pairs(v);
            }

            // ---- BF16 vector ops (software emulation) ----
            static auto load_bf16_raw(const void* p) -> uint16x8_t
            {
                return neon::load_bf16_raw(p);
            }
            static auto zero_bf16() -> uint16x4_t { return neon::zero_bf16(); }
            // bf16 elements written by one store_bf16_raw(). Three backends, three
            // different values: 16 on AVX-512 (__m256i), svcnth() on SVE, and 4
            // here because zero_bf16() is a uint16x4_t.
            inline static constexpr std::size_t BF16_STORE_WIDTH = 4U;
            static auto load_bf16(const void* p) -> uint16x8_t { return neon::load_bf16(p); }
            static void store_bf16(void* p, uint16x4_t v) { neon::store_bf16(p, v); }
            static auto split_bf16(uint16x8_t packed) -> neon::bf16_pair
            {
                return neon::split_bf16(packed);
            }
            static void store_bf16_raw(void* p, uint16x4_t v) { neon::store_bf16_raw(p, v); }
            static auto bf16_to_f32(uint16x4_t v) -> float32x4_t { return neon::bf16_to_f32(v); }
            static auto f32_to_bf16(float32x4_t v) -> uint16x4_t { return neon::f32_to_bf16(v); }
            static auto dpbf16(float32x4_t acc, uint16x8_t a, uint16x8_t b) -> float32x4_t
            {
                return neon::dpbf16(acc, a, b);
            }
            static auto bf16_to_fp32(const __bf16* ptr) -> float32x4_t
            {
                const auto packed = neon::load_bf16_raw(ptr);
                return neon::bf16_to_f32(vget_low_u16(packed));
            }

            static auto fp32_to_bf16(float v) -> __bf16 { return neon::fp32_to_bf16(v); }
            static auto fp32_to_bf16(float32x4_t v) -> uint16x4_t { return neon::f32_to_bf16(v); }
            static constexpr std::size_t INT32_LANE_WIDTH = neon::FP32_LANE_WIDTH;

            static auto load_i32(const std::int32_t* p) -> int32x4_t { return neon::load_i32(p); }

            static void store_i32(std::int32_t* p, int32x4_t v) { neon::store_i32(p, v); }

            static auto add_i32(int32x4_t a, int32x4_t b) -> int32x4_t
            {
                return neon::add_i32(a, b);
            }

            // simd::neon implements all three; they were simply never exposed on
            // the dispatcher surface, so int.cvt_f32_i32 / int.cvt_i32_f32 /
            // int.store_i8_saturate reported MISSING on this backend.
            static auto cvt_i32_f32(int32x4_t v) -> float32x4_t { return neon::cvt_i32_f32(v); }
            static auto cvt_f32_i32(float32x4_t v) -> int32x4_t { return neon::cvt_f32_i32(v); }
            static void store_i8_saturate(std::int8_t* p, int32x4_t v)
            {
                neon::store_i8_saturate(p, v);
            }

            static auto floor(float32x4_t v) -> float32x4_t { return neon::floor(v); }
            static auto scale(float32x4_t a, float32x4_t b) -> float32x4_t
            {
                return neon::scale(a, b);
            }
            static auto mask_mov(float32x4_t src, uint32x4_t mask, float32x4_t dst) -> float32x4_t
            {
                return neon::mask_mov(src, mask, dst);
            }
            static auto cmp_eq(float32x4_t a, float32x4_t b) -> uint32x4_t
            {
                return neon::cmp_eq(a, b);
            }
            static auto cmp_gt(float32x4_t a, float32x4_t b) -> uint32x4_t
            {
                return neon::cmp_gt(a, b);
            }
            static auto cmp_lt(float32x4_t a, float32x4_t b) -> uint32x4_t
            {
                return neon::cmp_lt(a, b);
            }
        };
    #if defined(__ARM_FEATURE_SVE)
        struct bf16_conv_sve
        {
            static auto scalar_to_bf16(float v) -> __bf16 { return sve::fp32_to_bf16(v); }
            static auto scalar_to_float(__bf16 v) -> float { return sve::bf16_to_fp32(v); }
        };
    #endif

        struct bf16_conv_neon
        {
            static auto scalar_to_bf16(float v) -> __bf16 { return neon::scalar_to_bf16(v); }
            static auto scalar_to_float(__bf16 v) -> float { return neon::scalar_to_float(v); }
        };
    #if defined(__ARM_FEATURE_SVE)
        template <>
        struct ops<sve_tag> : primitives_sve, bf16_conv_sve
        {
            static void gemm_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                gemm_kernels::arm_sve::gemm_sve(
                    a,
                    b,
                    out,
                    m_rows,
                    n_cols,
                    k_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }

            static void gemv_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                gemm_kernels::arm_sve::gemv_sve(a, b, out, k_cols, n_cols, b_col_cap, accumulate);
            }

            static void gemm_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                gemm_kernels::arm_sve::gemm_sve(
                    a,
                    b,
                    out,
                    m_rows,
                    n_cols,
                    k_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate,
                    bias);
            }

            static void gemv_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                gemm_kernels::arm_sve::gemv_sve(
                    a,
                    b,
                    out,
                    k_cols,
                    n_cols,
                    b_col_cap,
                    accumulate,
                    bias);
            }

            static void gemm_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                gemm_kernels::arm_sve::gemm_i8_sve(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }

            static void gemv_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                gemm_kernels::arm_sve::gemv_i8_sve(
                    out,
                    a,
                    b,
                    k_cols,
                    n_cols,
                    b_col_cap,
                    accumulate);
            }

            static void gemm_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
            }

            static void gemv_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
            }
        };
    #endif // __ARM_FEATURE_SVE

        template <>
        struct ops<neon_tag> : primitives_neon, bf16_conv_neon
        {
            static void gemm_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                neon::gemm_rm_rm_pack(
                    out,
                    a,
                    b,
                    m_rows,
                    a_col_cap,
                    out_col_cap,
                    k_cols,
                    n_cols,
                    accumulate);
            }

            static void gemv_bf16(
                float* out,
                const __bf16* a,
                const __bf16* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                neon::gemv_rm_rm_pack(out, a, b, k_cols, n_cols, accumulate);
            }

            static void gemm_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                neon::gemm_rm_rm_pack_bias(
                    out,
                    a,
                    b,
                    bias,
                    m_rows,
                    a_col_cap,
                    out_col_cap,
                    k_cols,
                    n_cols,
                    accumulate);
            }

            static void gemv_bf16_bias(
                float* out,
                const __bf16* a,
                const __bf16* b,
                float* bias,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                neon::gemv_rm_rm_pack_bias(out, a, b, bias, k_cols, n_cols, accumulate);
            }

            static void gemm_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
            }

            static void gemv_fp32(
                float* out,
                const float* a,
                const float* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
            }

            static void gemm_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                std::size_t out_col_cap,
                bool accumulate)
            {
                neon::gemm_i8_neon(
                    out,
                    a,
                    b,
                    m_rows,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }

            static void gemv_i8(
                std::int32_t* out,
                const std::int8_t* a,
                const std::int8_t* b,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_cap,
                std::size_t b_col_cap,
                std::size_t out_cap,
                bool accumulate)
            {
                neon::gemv_i8_neon(out, a, b, k_cols, n_cols, b_col_cap, accumulate);
            }
        };

    #if defined(__ARM_FEATURE_SVE)
        using default_bf16_ops = ops<sve_tag>;
        using default_fp32_ops = ops<sve_tag>;
        using default_i8_ops   = ops<sve_tag>;
    #else
        using default_bf16_ops = ops<neon_tag>;
        using default_fp32_ops = ops<neon_tag>;
        using default_i8_ops   = ops<neon_tag>;
    #endif

        // ============================================================
        //  Runtime-dispatched entry points (ARM)
        //  Same signatures as the x86 section; forward to the neon
        //  dummy stubs so shared call sites compile unchanged.
        // ============================================================
        inline void gemm_bf16(
            float* out,
            const __bf16* a,
            const __bf16* b,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
            default_bf16_ops::gemm_bf16(
                out,
                a,
                b,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_bf16(
            float* out,
            const __bf16* a,
            const __bf16* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
            default_bf16_ops::gemv_bf16(
                out,
                a,
                b,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

        inline void gemm_bf16_bias(
            float* out,
            const __bf16* a,
            const __bf16* b,
            float* bias,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
            default_bf16_ops::gemm_bf16_bias(
                out,
                a,
                b,
                bias,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_bf16_bias(
            float* out,
            const __bf16* a,
            const __bf16* b,
            float* bias,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
            default_bf16_ops::gemv_bf16_bias(
                out,
                a,
                b,
                bias,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

        inline void gemm_i8(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
            default_i8_ops::gemm_i8(
                out,
                a,
                b,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_i8(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
            default_i8_ops::gemv_i8(
                out,
                a,
                b,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

        inline void gemm_fp32(
            float* out,
            const float* a,
            const float* b,
            std::size_t m_rows,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
            ops<neon_tag>::gemm_fp32(
                out,
                a,
                b,
                m_rows,
                k_cols,
                n_cols,
                a_col_cap,
                b_col_cap,
                out_col_cap,
                accumulate);
        }

        inline void gemv_fp32(
            float* out,
            const float* a,
            const float* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_cap,
            std::size_t b_col_cap,
            std::size_t out_cap,
            bool accumulate)
        {
            ops<neon_tag>::gemv_fp32(
                out,
                a,
                b,
                k_cols,
                n_cols,
                a_cap,
                b_col_cap,
                out_cap,
                accumulate);
        }

#endif // arm

        // ============================================================
        //  Active kernel path
        //  Mirrors the selection the runtime-dispatched entry points
        //  above make: the same compile-time guards and runtime flags
        //  in the same order, so the reported name is the backend the
        //  kernels actually run on. Purely informational.
        // ============================================================
        inline auto active_backend() -> backend
        {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    #ifdef __AMX_BF16__
            if (kHasAmxBf16) { return backend::amx; }
    #endif
    #ifdef __AVX512BF16__
            if (kHasAvx512Bf16) { return backend::avx512_fma; }
    #endif
            return backend::avx512;
#elif defined(__aarch64__) || defined(__ARM_NEON)
    #if defined(__ARM_FEATURE_SVE)
            return backend::sve;
    #else
            return backend::neon;
    #endif
#else
            return backend::none;
#endif
        }

        inline auto backend_name(backend b) -> const char*
        {
            switch (b)
            {
            case backend::avx512:
                return "AVX-512";
            case backend::avx512_fma:
                return "AVX-512 + BF16 (dpbf16)";
            case backend::amx:
                return "AMX-BF16";
            case backend::sve:
                return "SVE";
            case backend::neon:
                return "NEON";
            case backend::none:
                break;
            }
            return "none";
        }

    } // namespace dispatch
} // namespace simd
