#pragma once

#include <algorithm>
#include <arm_bf16.h>
#include <arm_sve.h>
#include <bit>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <numbers>

namespace simd {
    namespace sve {

        inline auto bf16_to_fp32(const __bf16 bf16_value) noexcept -> float
        {
            // Convert bf16 to fp32 through bitwise operations
            return std::bit_cast<float>(
                static_cast<uint32_t>(std::bit_cast<uint16_t>(bf16_value)) << 16);
        }
        /* SVE intrensics */
        inline auto bf16_to_fp32(svbfloat16_t v) -> svfloat32x2_t
        {
            const auto zero_bf16 = svdup_n_bf16(static_cast<bfloat16_t>(0.0F));
            auto lo              = svzip1_bf16(zero_bf16, v);
            auto hi              = svzip2_bf16(zero_bf16, v);
            return svcreate2(svreinterpret_f32_bf16(lo), svreinterpret_f32_bf16(hi));
        }
        inline auto fp32_to_bf16(const float fp32_value) noexcept -> bfloat16_t
        {
            if (std::isnan(fp32_value))
            {
                return std::bit_cast<bfloat16_t>(static_cast<uint16_t>(0x7FC0U));
            }

            const auto bits = std::bit_cast<uint32_t>(fp32_value);
            const auto lsb  = (bits >> 16U) & 1U;
            return std::bit_cast<bfloat16_t>(static_cast<uint16_t>((bits + 0x7FFFU + lsb) >> 16U));
        }
        inline auto fp32_to_bf16(svfloat32_t v) -> svbfloat16_t
        {
            auto pg = svptrue_b32();
            return svuzp1_bf16(
                svcvt_bf16_f32_z(pg, v),
                svdup_n_bf16(static_cast<bfloat16_t>(0.0F)));
        }
        inline auto fp32_to_bf16(svfloat32_t v, svfloat32_t w) -> svbfloat16_t
        {
            auto pg = svptrue_b32();
            return svuzp1_bf16(svcvt_bf16_f32_z(pg, v), svcvt_bf16_f32_z(pg, w));
        }
        inline auto set1(float v) -> decltype(svdup_f32(v)) { return svdup_f32(v); }
        inline auto zero() -> svfloat32_t { return svdup_f32(0.0F); }
        inline auto load(const float* ptr, svbool_t pg = svptrue_b32())
            -> decltype(svld1_f32(pg, ptr))
        {
            return svld1_f32(pg, ptr);
        }
        inline auto store(float* ptr, svfloat32_t v, svbool_t pg = svptrue_b32()) -> void
        {
            svst1_f32(pg, ptr, v);
        }
        inline auto add(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svadd_f32_m(svptrue_b32(), a, b);
        }
        inline auto add(svfloat32_t a, float32_t b) -> svfloat32_t
        {
            return svadd_n_f32_x(svptrue_b32(), a, b);
        }
        inline auto sub(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svsub_f32_m(svptrue_b32(), a, b);
        }
        inline auto mul(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svmul_f32_x(svptrue_b32(), a, b);
        }
        inline auto mul(svfloat32_t a, float32_t b) -> svfloat32_t
        {
            return svmul_n_f32_x(svptrue_b32(), a, b);
        }
        inline auto div(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svdiv_f32_x(svptrue_b32(), a, b);
        }
        inline auto max(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svmax_f32_x(svptrue_b32(), a, b);
        }
        inline auto min(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svmin_f32_x(svptrue_b32(), a, b);
        }
        inline auto abs(svfloat32_t a) -> svfloat32_t { return svabs_f32_x(svptrue_b32(), a); }
        inline auto fma(svfloat32_t a, svfloat32_t b, svfloat32_t acc) -> svfloat32_t
        {
            return svmad_f32_x(svptrue_b32(), a, b, acc);
        }
        inline auto floor(svfloat32_t v) -> svfloat32_t { return svrintm_f32_x(svptrue_b32(), v); }

        // Non-temporal store. Unlike _mm512_stream_ps, STNT1W has no alignment
        // requirement, so no staging buffer is needed on this side.
        inline void stream_store(float* ptr, svfloat32_t v, svbool_t pg = svptrue_b32())
        {
            svstnt1_f32(pg, ptr, v);
        }

        // ---- INT32 load/store + arithmetic ----
        inline auto load_i32(const std::int32_t* ptr, svbool_t pg = svptrue_b32()) -> svint32_t
        {
            return svld1_s32(pg, ptr);
        }
        inline void store_i32(std::int32_t* ptr, svint32_t v, svbool_t pg = svptrue_b32())
        {
            svst1_s32(pg, ptr, v);
        }
        inline auto add_i32(svint32_t a, svint32_t b) -> svint32_t
        {
            return svadd_s32_x(svptrue_b32(), a, b);
        }
        inline auto cvt_i32_f32(svint32_t v) -> svfloat32_t
        {
            return svcvt_f32_s32_x(svptrue_b32(), v);
        }
        // fp32 -> int32, round to nearest even, matching x86 _mm512_cvtps_epi32.
        //
        // Two places where the obvious SVE spelling is not the x86 one:
        //   * FCVTZS truncates, so round explicitly with FRINTN first rather than
        //     relying on the conversion's rounding mode.
        //   * On NaN or |v| >= 2^31, x86 yields the "integer indefinite" value
        //     INT32_MIN, whereas FCVTZS gives 0 for NaN and saturates to INT32_MAX
        //     for positive overflow. FACLT is false for NaN and for |v| >= 2^31, so
        //     one compare plus one select covers both cases.
        //     (simd::neon::cvt_f32_i32 still has the unpatched behaviour; its
        //     "matches x86" comment holds only for in-range finite inputs.)
        inline auto cvt_f32_i32(svfloat32_t v) -> svint32_t
        {
            const svbool_t pg    = svptrue_b32();
            const svint32_t conv = svcvt_s32_f32_x(pg, svrintn_f32_x(pg, v));
            const svbool_t valid = svaclt_n_f32(pg, v, 2147483648.0F);
            return svsel_s32(valid, conv, svdup_n_s32(INT32_MIN));
        }
        // Saturate int32 lanes to int8 and store FP32_LANE_WIDTH bytes. Clamping in
        // int32 before the narrowing store gives signed saturation; ST1B then writes
        // the low byte of each lane.
        inline void store_i8_saturate(std::int8_t* ptr, svint32_t v)
        {
            const svbool_t pg       = svptrue_b32();
            const svint32_t clamped = svmin_n_s32_x(pg, svmax_n_s32_x(pg, v, -128), 127);
            svst1b_s32(pg, ptr, clamped);
        }
        inline auto exp_f32(svfloat32_t x_vec) -> svfloat32_t
        {
            // Match the AVX-512 backend's range reduction and polynomial so
            // attention and SwiGLU have the same numerical behavior on Arm.
            constexpr float INV_LN2 = std::numbers::log2e_v<float>;
            constexpr float LN2     = std::numbers::ln2_v<float>;

            // Range limits. Above kOverflow exp(x) exceeds FLT_MAX; below kUnderflow
            // it is zero even as a denormal. Clamping keeps the range reduction sane
            // (a huge n makes r = x - n*ln2 lose all precision), but the saturated
            // value must NOT be the answer for out-of-range input — the previous
            // version returned exp(88.3762626) = 2.4e38 for every x above the clamp,
            // including +inf. Clamp for the polynomial, then select the true limit
            // back in below.
            //
            // kOverflow is ln(FLT_MAX), i.e. the last input with a finite result;
            // the old clamp sat below it, so inputs in (88.376, 88.723] were wrong
            // by more than just the saturation.
            constexpr float kOverflow  = 88.72283935546875F;
            constexpr float kUnderflow = -103.972084F;

            const auto pg        = svptrue_b32();
            const auto underflow = svcmplt_f32(pg, x_vec, set1(kUnderflow));
            const auto overflow  = svcmpgt_f32(pg, x_vec, set1(kOverflow));
            const auto clamped   = max(set1(kUnderflow), min(x_vec, set1(kOverflow)));
            const auto n         = floor(mul(clamped, set1(INV_LN2)));
            const auto r         = sub(clamped, mul(n, set1(LN2)));

            auto acc = set1(0.00833333333333F);
            acc      = fma(r, acc, set1(0.04166666666666F));
            acc      = fma(r, acc, set1(0.16666666666666F));
            acc      = fma(r, acc, set1(0.5F));
            acc      = fma(r, acc, set1(1.0F));
            acc      = fma(r, acc, set1(1.0F));

            const auto scaled = svscale_f32_x(pg, acc, svcvt_s32_f32_x(pg, n));

            // NaN falls through both selects (every comparison against NaN is false)
            // and stays NaN, matching x86.
            auto result = svsel_f32(underflow, zero(), scaled);
            return svsel_f32(overflow, set1(INFINITY), result);
        }
        inline auto tanh_f32(svfloat32_t x) -> svfloat32_t
        {
            const auto pg = svptrue_b32();

            // Split point between the series and the exp identity, chosen by
            // measuring both branches against a double reference:
            //
            //     |x|      0.35   0.50   0.65   0.70   0.80   0.95   1.00
            //     poly ulp    0      2     23     55    261   1825   3217
            //     exp  ulp    0     13    235      1      0     63    155
            //
            // The truncated Maclaurin series is only accurate well inside its
            // |x| < pi/2 radius, and the exp identity is erratic below ~0.35 where
            // exp_f32's range reduction bins change. 0.70 puts the handover in the
            // window where both are cheap, giving a worst case of 155 ULP over
            // [-20, 20] versus 234 at 0.50 and 596 at 0.30.
            //
            // 155 ULP is the floor for an exp-based tanh here: it is inherited from
            // exp_f32, whose polynomial is deliberately bit-matched to the AVX-512
            // backend (vec.exp is OK against the golden) and so must not be
            // "improved". Beating it needs a dedicated minimax tanh, not a better
            // crossover.
            constexpr float kSwitch = 0.70F;

            const auto use_exp = svacge_n_f32(pg, x, kSwitch); // |x| >= kSwitch

            // |x| >= kSwitch: tanh(|x|) = 1 - 2 / (e^(2|x|) + 1), sign restored after.
            //
            // Evaluating on |x| rather than x matters twice over. tanh is odd, but
            // the raw identity is not symmetric in floating point: for x = -9,
            // e^(2x) is ~1.5e-8, so the denominator rounds to exactly 1.0 and
            // 1 - 2/1 cancels to -1.0, while x = +9 gives 0.99999994. Working on
            // |x| keeps the denominator large, so there is no cancellation and the
            // two signs agree by construction.
            //
            // No input clamp is needed: exp_f32 now overflows to +inf, so a large
            // |x| gives 2/inf = 0 and a result of exactly 1.0 — which is the
            // correctly rounded float answer for |x| >~ 9.011. The old +-9 clamp
            // capped every large input one ULP short, at 0.99999994.
            const auto ax   = abs(x);
            const auto e2x  = exp_f32(mul(ax, 2.0F));
            const auto magn = sub(set1(1.0F), div(set1(2.0F), add(e2x, 1.0F)));
            const auto exp_result =
                svsel_f32(svcmplt_n_f32(pg, x, 0.0F), svneg_f32_x(pg, magn), magn);

            // |x| < kSwitch: tanh(x) ~= x * p(x^2), Horner. Odd by construction, so
            // -0.0 falls out of here with the right sign.
            auto t           = mul(x, x);
            auto p           = set1(-0.0005100832F);
            p                = fma(t, p, set1(0.0028372407F));
            p                = fma(t, p, set1(-0.0088259145F));
            p                = fma(t, p, set1(0.0218694116F));
            p                = fma(t, p, set1(-0.0539682540F));
            p                = fma(t, p, set1(0.1333333507F));
            p                = fma(t, p, set1(-0.3333333333F));
            p                = fma(t, p, set1(1.0000000000F));
            auto poly_result = mul(x, p);

            // NaN takes the poly branch (svacge is false for NaN) and stays NaN.
            return svsel_f32(use_exp, exp_result, poly_result);
        }
        inline auto scale(svfloat32_t a, svfloat32_t b) -> svfloat32_t
        {
            return svscale_f32_m(svptrue_b32(), a, svcvt_s32_f32_x(svptrue_b32(), floor(b)));
        }
        inline auto mask_mov(svfloat32_t src, svbool_t mask, svfloat32_t dst) -> svfloat32_t
        {
            return svsel_f32(mask, dst, src);
        }
        inline auto reduce_max(svfloat32_t v, svbool_t pg = svptrue_b32()) -> float
        {
            return svmaxv_f32(pg, v);
        }
        inline auto reduce_add(svfloat32_t v, svbool_t pg = svptrue_b32()) -> float
        {
            return svaddv_f32(pg, v);
        }
        inline auto permute_adjacent_pairs(svfloat32_t x) -> svfloat32_t
        {
            return svreinterpret_f32_u64(svrevw_u64_x(svptrue_b64(), svreinterpret_u64_f32(x)));
        }
        // BF16 Methods
        inline auto set1(bfloat16_t v) -> svbfloat16_t { return svdup_n_bf16(v); }
        inline auto zero_bf16() -> svbfloat16_t
        {
            return svdup_n_bf16(static_cast<bfloat16_t>(0.0F));
        }
        inline auto load(const bfloat16_t* ptr, svbool_t pg = svptrue_b16()) -> svbfloat16_t
        {
            return svld1_bf16(pg, ptr);
        }
        inline auto load_bf16_raw(const void* _ptr, svbool_t pg = svptrue_b16()) -> svbfloat16_t
        {
            auto* ptr = reinterpret_cast<const bfloat16_t*>(_ptr);
            return svld1_bf16(pg, ptr);
        }
        inline auto store_bf16(bfloat16_t* ptr, svbfloat16_t v, svbool_t pg = svptrue_b16()) -> void
        {
            pg = svwhilelt_b16(
                0,
                static_cast<int>(
                    svcnth() /
                    2)); // Kept to store half register only since values come from svfloat32_t
            svst1_bf16(pg, ptr, v);
        }
        inline auto store(float32_t* ptr, svbfloat16_t v, svbool_t pg = svptrue_b16()) -> void
        {
            svst2q_f32(pg, ptr, bf16_to_fp32(v));
        }
        inline auto store_bf16_raw(void* _ptr, svbfloat16_t v, svbool_t pg = svptrue_b16()) -> void
        {
            auto* ptr = reinterpret_cast<bfloat16_t*>(_ptr);
            svst1_bf16(pg, ptr, v);
        }
        inline auto add(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        {
            return svadd_bf16_x(svptrue_b16(), a, b);
        }
        inline auto add(svbfloat16_t a, bfloat16_t b) -> svbfloat16_t
        {
            return svadd_n_bf16_x(svptrue_b16(), a, b);
        }
        inline auto sub(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        {
            return svsub_bf16_x(svptrue_b16(), a, b);
        }
        inline auto mul(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        {
            return svmul_bf16_x(svptrue_b16(), a, b);
        }
        inline auto mul(svbfloat16_t a, bfloat16_t b) -> svbfloat16_t
        {
            return svmul_n_bf16_x(svptrue_b16(), a, b);
        }
        inline auto div(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        { // No native SVE (or even NEON) intrensic avaiable
            auto _a     = bf16_to_fp32(a);
            auto _b     = bf16_to_fp32(b);
            auto div_lo = div(svget2_f32(_a, 0), svget2_f32(_b, 0));
            auto div_hi = div(svget2_f32(_a, 1), svget2_f32(_b, 1));
            return fp32_to_bf16(div_lo, div_hi);
        }
        inline auto max(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        {
            return svmax_bf16_x(svptrue_b16(), a, b);
        }
        inline auto min(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        {
            return svmin_bf16_x(svptrue_b16(), a, b);
        }
        inline auto abs(svbfloat16_t a) -> svbfloat16_t
        {
            auto _a = bf16_to_fp32(a);
            return fp32_to_bf16(abs(svget2(_a, 0)), abs(svget2(_a, 1)));
        }
        inline auto floor(svbfloat16_t v) -> svbfloat16_t
        {
            const auto fp32 = bf16_to_fp32(v);
            return fp32_to_bf16(
                svrintm_f32_x(svptrue_b32(), svget2(fp32, 0)),
                svrintm_f32_x(svptrue_b32(), svget2(fp32, 1)));
        }
        inline auto scale(svbfloat16_t a, svbfloat16_t b) -> svbfloat16_t
        {
            const auto a_fp32 = bf16_to_fp32(a);
            const auto b_fp32 = bf16_to_fp32(b);
            const auto lo     = svscale_f32_m(
                svptrue_b32(),
                svget2(a_fp32, 0),
                svcvt_s32_f32_x(svptrue_b32(), svrintm_f32_x(svptrue_b32(), svget2(b_fp32, 0))));
            const auto hi = svscale_f32_m(
                svptrue_b32(),
                svget2(a_fp32, 1),
                svcvt_s32_f32_x(svptrue_b32(), svrintm_f32_x(svptrue_b32(), svget2(b_fp32, 1))));
            return fp32_to_bf16(lo, hi);
        }
        inline auto mask_mov(svbfloat16_t src, svbool_t mask, svbfloat16_t dst) -> svbfloat16_t
        {
            return svsel_bf16(mask, dst, src);
        }
        inline auto reduce_max(svbfloat16_t v, svbool_t pg = svptrue_b16()) -> float
        {
            const auto fp32   = bf16_to_fp32(v);
            const auto pg_lo  = svunpklo_b(pg);
            const auto pg_hi  = svunpkhi_b(pg);
            const auto max_lo = svmaxv_f32(pg_lo, svget2(fp32, 0));
            const auto max_hi = svmaxv_f32(pg_hi, svget2(fp32, 1));
            return max_lo > max_hi ? max_lo : max_hi;
        }
        inline auto reduce_add(svbfloat16_t v, svbool_t pg = svptrue_b16()) -> float
        {
            const auto fp32 = bf16_to_fp32(v);
            return svaddv_f32(svunpklo_b(pg), svget2(fp32, 0)) +
                   svaddv_f32(svunpkhi_b(pg), svget2(fp32, 1));
        }

        struct svbf16_pair
        {
            bfloat16_t lo[16] = { 0 };
            bfloat16_t hi[16] = { 0 };
        };
        inline auto split_bf16(svbfloat16_t x) -> svbf16_pair
        {
            uint64_t vl_half = svcnth() / 2;

            // Create an all-zero vector to clear out unused lanes safely
            auto zero = zero_bf16();

            // --- First Half Partition ---
            // Generate a predicate covering only the first half: [0, vl_half)
            auto pg_first   = svwhilelt_b16_u64(0ULL, vl_half);
            auto first_half = svsel_bf16(pg_first, x, zero);

            // --- Second Half Partition ---
            // Generate a sequence of indices starting at vl_half: {vl_half, vl_half+1, ...}
            // Indices exceeding the hardware vector length will automatically map to 0
            auto idx_second  = svindex_u16(vl_half, 1);
            auto x_u16       = svreinterpret_u16_bf16(x);
            auto shifted_u16 = svtbl_u16(x_u16, idx_second);
            auto second_half = svreinterpret_bf16_u16(shifted_u16);
            svbf16_pair result;
            store_bf16((&result.lo[0]), first_half);
            store_bf16((&result.hi[0]), second_half);
            return result;
        }
        inline auto bf16_to_fp32(const __bf16* bf16_value) -> svfloat32_t
        {
            return svget2_f32(bf16_to_fp32(load(&bf16_value[0])), 0);
        }
        inline auto dpbf16(svfloat32_t acc, svbfloat16_t a, svbfloat16_t b)
        {
            return svbfdot_f32(acc, a, b);
        }
    } // namespace sve
} // namespace simd

namespace gemm_kernels {
    namespace arm_sve {

        struct CacheInfo
        {
            std::size_t l1_cache_size;
            std::size_t l2_cache_size;
            std::size_t sve_v1_bits;
            CacheInfo()
            {
                l1_cache_size = 64 * 1024;   // 64 KB
                l2_cache_size = 2048 * 1024; // 2 MB
                sve_v1_bits   = svcntb() * 8;
            }
        };

        // Blocking and micro-kernel shape for the BF16 SVE GEMM path.
        //
        // MR is fixed at four rows because the micro-kernel accumulates two
        // row-pairs: rows 0/1 in one SVE accumulator and rows 2/3 in another.
        // NR is derived from the number of float32 lanes.  Each svbfmmla result
        // lane represents one output column for one of the two rows in a row-pair,
        // so a 256-bit SVE machine has svcntw() == 8 and NR == 4 columns.
        //
        // KC/NC/MC are initial cache-blocking heuristics.  The current GEMM wrapper
        // packs whole matrices, but these values describe the intended panel sizes
        // for a blocked implementation.
        template <typename T = bfloat16_t, typename AccT = float>
        struct MatrixPackingInfo
        {
            CacheInfo CCInfo;
            std::size_t NR; // Columns computed by one micro-kernel call.
            std::size_t MR; // Rows computed by one micro-kernel call.
            std::size_t KC; // Preferred K block length, rounded to a multiple of 4.
            std::size_t NC; // Preferred N block length, rounded to a multiple of NR.
            std::size_t MC; // Preferred M block length.
            MatrixPackingInfo()
                : MatrixPackingInfo(0, 0, 0)
            {
            }
            MatrixPackingInfo(std::size_t M, std::size_t N, std::size_t K)
                : NR(svcntw() / 2), MR(4), MC(64)
            {
                (void)M;
                (void)N;
                (void)K;
                CCInfo = CacheInfo();
                {
                    // Leave most of L1 available for the C tile, loop state, and
                    // other working data while keeping packed A and B nearby.
                    KC = (CCInfo.l1_cache_size * 0.4) / ((MR + NR) * (sizeof(T)));
                    KC = (KC / 4) * 4; // svbfmmla consumes K in groups of 4 bf16 values
                    if (KC == 0) { KC = 4; }
                }
                {
                    // Keep the packed B slab resident in L2 across several A
                    // panels.  Round down so panel starts stay NR-aligned.
                    NC = (CCInfo.l2_cache_size * 0.35) / (KC * (sizeof(T)));
                    NC = (NC / NR) * NR;
                }
                // 64 rows for A, can be tuned based on experiments
            }
        };

        // Small owning/non-owning matrix view used for both original row-major
        // buffers and packed buffers.
        //
        // The two-argument constructor allocates a 64-byte aligned buffer and owns
        // it.  The three-argument constructor only wraps an external row-major
        // buffer; for example, PackedMatrix<float>(M, N, c) lets gemm_sve write
        // directly into the caller's C matrix without taking ownership.
        template <typename T = bfloat16_t>
        struct PackedMatrix
        {
            T* data{ nullptr };
            std::size_t rows{};
            std::size_t cols{};   // logical/valid column count
            std::size_t stride{}; // elements between successive rows (>= cols); defaults to cols
            bool owns_data{};
            PackedMatrix() = default;
            PackedMatrix(std::size_t r, std::size_t c)
                : rows(r), cols(c), stride(c)
            {
                const std::size_t bytes         = rows * cols * sizeof(T);
                const std::size_t aligned_bytes = (bytes + 63) & ~std::size_t(63);
                data =
                    bytes == 0 ? nullptr : static_cast<T*>(std::aligned_alloc(64, aligned_bytes));
                if (bytes != 0 && data == nullptr) { throw std::bad_alloc(); }
                owns_data = true;
            }
            PackedMatrix(std::size_t r, std::size_t c, T* data_ptr)
                : data(data_ptr), rows(r), cols(c), stride(c), owns_data(false)
            {
                ;
            }
            // Wrap an external buffer whose row stride differs from its logical
            // column count (e.g. a sub-block/tile of a larger row-major matrix).
            PackedMatrix(std::size_t r, std::size_t c, std::size_t row_stride, T* data_ptr)
                : data(data_ptr), rows(r), cols(c), stride(row_stride), owns_data(false)
            {
                ;
            }
            PackedMatrix(const PackedMatrix& other)            = delete; // No copy
            PackedMatrix& operator=(const PackedMatrix& other) = delete; // No copy assignment
            PackedMatrix(PackedMatrix&& other) noexcept
                : data(other.data),
                  rows(other.rows),
                  cols(other.cols),
                  stride(other.stride),
                  owns_data(other.owns_data)
            {
                other.data      = nullptr;
                other.rows      = 0;
                other.cols      = 0;
                other.stride    = 0;
                other.owns_data = false;
            }
            PackedMatrix& operator=(PackedMatrix&& other) noexcept
            {
                if (this != &other)
                {
                    clear();
                    data            = other.data;
                    rows            = other.rows;
                    cols            = other.cols;
                    stride          = other.stride;
                    owns_data       = other.owns_data;
                    other.data      = nullptr;
                    other.rows      = 0;
                    other.cols      = 0;
                    other.stride    = 0;
                    other.owns_data = false;
                }
                return *this;
            }
            inline void clear() noexcept
            {
                if (data && owns_data) { std::free(data); }
                data      = nullptr;
                rows      = 0;
                cols      = 0;
                stride    = 0;
                owns_data = false;
            }
            ~PackedMatrix() { clear(); }
        };

        inline auto packed_pair_row0(svfloat32_t acc) -> svfloat32_t
        {
            // svbfmmla produces a row-major 2x2 result [C00, C01, C10, C11] within
            // every 128-bit segment of the accumulator (verified empirically: for
            // VL=128 the four lanes are exactly [C00,C01,C10,C11]). Row 0 is
            // therefore the LOW 64 bits (lanes 0,1) of each 128-bit segment, and
            // row 1 is the HIGH 64 bits (lanes 2,3). Unzip at 64-bit granularity —
            // NOT 32-bit — to pull out all the row-0 halves across every segment.
            const auto acc_u64 = svreinterpret_u64_f32(acc);
            return svreinterpret_f32_u64(svuzp1_u64(acc_u64, acc_u64));
        }

        inline auto packed_pair_row1(svfloat32_t acc) -> svfloat32_t
        {
            // Companion to packed_pair_row0(): extract the high 64 bits (row 1) of
            // every 128-bit segment.
            const auto acc_u64 = svreinterpret_u64_f32(acc);
            return svreinterpret_f32_u64(svuzp2_u64(acc_u64, acc_u64));
        }

        inline void interleave_pack_bfloat16(
            const arm_sve::PackedMatrix<bfloat16_t>& input,
            arm_sve::PackedMatrix<bfloat16_t>& output,
            const arm_sve::MatrixPackingInfo<bfloat16_t, float>& MPInfo)
        {
            // Pack B from row-major K x N into the RHS layout consumed by svbfmmla.
            // For each NR-column panel, K is rounded up to groups of four.  Within each
            // K group, columns are written in 2-column segments:
            //   [B(k+0,n), B(k+1,n), B(k+2,n), B(k+3,n),
            //    B(k+0,n+1), ... B(k+3,n+1)]
            // This matches the eight BF16 values used by one 128-bit segment of the
            // RHS operand.  Out-of-range rows/columns are zero-filled so the kernel can
            // use unconditional vector loads and rely on predicates only when storing C.
            if (input.data == nullptr) { return; }
            const size_t K   = input.rows;
            const size_t N   = input.cols;
            const size_t ldb = input.stride; // row stride of the source (raw) B buffer
            const size_t NR  = MPInfo.NR;

            const size_t K_padded = (K + 3) & ~size_t(3);
            const size_t N_padded = ((N + NR - 1) / NR) * NR;

            output = PackedMatrix<bfloat16_t>(K_padded, N_padded);

            for (size_t n_panel = 0; n_panel < N_padded; n_panel += NR)
            {
                const size_t panel     = n_panel / NR;
                bfloat16_t* panel_out  = output.data + panel * K_padded * NR;
                const size_t cols      = std::min(N - n_panel, NR);
                const svbool_t pg_cols = svwhilelt_b16(uint64_t{ 0 }, static_cast<uint64_t>(cols));

                for (size_t k = 0; k < K_padded; k += 4)
                {
                    // svcnth() is the number of BF16 lanes in one SVE vector.  Because
                    // NR == svcntw()/2 and each segment contributes eight BF16 values,
                    // one packed K tile occupies exactly svcnth() BF16 elements.
                    bfloat16_t* k_tile_out = panel_out + (k / 4) * svcnth();
                    const svbfloat16_t z   = svdup_n_bf16(static_cast<bfloat16_t>(0.0F));
                    const svbfloat16_t r0 =
                        k < K ? svld1_bf16(pg_cols, input.data + k * ldb + n_panel) : z;
                    const svbfloat16_t r1 =
                        k + 1 < K ? svld1_bf16(pg_cols, input.data + (k + 1) * ldb + n_panel) : z;
                    const svbfloat16_t r2 =
                        k + 2 < K ? svld1_bf16(pg_cols, input.data + (k + 2) * ldb + n_panel) : z;
                    const svbfloat16_t r3 =
                        k + 3 < K ? svld1_bf16(pg_cols, input.data + (k + 3) * ldb + n_panel) : z;

                    // First interleave K rows in pairs, then interleave those
                    // pairs as 32-bit units.  The result is the BFMMLA RHS order
                    // [k0n0,k1n0,k2n0,k3n0,k0n1,...] for every two-column segment.
                    const svbfloat16_t r01    = svzip1_bf16(r0, r1);
                    const svbfloat16_t r23    = svzip1_bf16(r2, r3);
                    const svbfloat16_t packed = svreinterpret_bf16_u32(
                        svzip1_u32(svreinterpret_u32_bf16(r01), svreinterpret_u32_bf16(r23)));
                    svst1_bf16(svptrue_b16(), k_tile_out, packed);
                }
            }
        }

        inline void pack_bfloat16(
            const arm_sve::PackedMatrix<bfloat16_t>& input,
            arm_sve::PackedMatrix<bfloat16_t>& output,
            const arm_sve::MatrixPackingInfo<bfloat16_t, float>& MPInfo)
        {
            // Pack A from row-major M x K into four-row panels.  Each panel stores a
            // 4x4 BF16 tile for every K block:
            //   [row0 k0..k3, row1 k0..k3, row2 k0..k3, row3 k0..k3]
            // The two row-pairs map directly to the two replicated A operands loaded
            // by gemm_bfmmla_4xnr().
            const size_t M        = input.rows;
            const size_t K        = input.cols;
            const size_t lda      = input.stride; // row stride of the source (raw) A buffer
            const size_t M_padded = ((M + MPInfo.MR - 1) / MPInfo.MR) * MPInfo.MR;
            const size_t K_padded = (K + 3) & ~size_t(3);

            output                 = PackedMatrix<bfloat16_t>(M_padded, K_padded);
            const svbool_t pg_four = svwhilelt_b16(uint64_t{ 0 }, uint64_t{ 4 });
            const svbfloat16_t z   = svdup_n_bf16(static_cast<bfloat16_t>(0.0F));

            for (size_t m_panel = 0; m_panel < M_padded; m_panel += MPInfo.MR)
            {
                const size_t panel    = m_panel / MPInfo.MR;
                bfloat16_t* panel_out = output.data + panel * MPInfo.MR * K_padded;

                for (size_t k = 0; k < K_padded; k += 4)
                {
                    bfloat16_t* tile_out = panel_out + (k / 4) * 16;
                    const size_t valid_k = std::min(K - k, size_t{ 4 });
                    const svbool_t pg_k =
                        svwhilelt_b16(uint64_t{ 0 }, static_cast<uint64_t>(valid_k));

                    for (size_t row = 0; row < MPInfo.MR; ++row)
                    {
                        const size_t src_m = m_panel + row;
                        const svbfloat16_t values =
                            src_m < M ? svld1_bf16(pg_k, input.data + src_m * lda + k) : z;
                        svst1_bf16(pg_four, tile_out + row * 4, values);
                    }
                }
            }
        }

        inline auto gemm_bfmmla_4xnr_hotkernel(
            const bfloat16_t* a_panel,
            const bfloat16_t* b_panel,
            std::size_t reduction_dim_k) -> svfloat32x2_t
        {
            // Micro-kernel for one MR x NR C tile.  Each svbfmmla consumes four K
            // values from A and a packed RHS vector, then accumulates two output rows.
            // acc01 holds rows 0/1; acc23 holds rows 2/3.  Edge rows are computed from
            // zero-padded A and skipped at store time.
            svfloat32_t acc01 = svdup_n_f32(0.0f);
            svfloat32_t acc23 = svdup_n_f32(0.0f);

            const svbool_t pg_bf16    = svptrue_b16();
            const std::size_t vl_bf16 = svcnth();

            for (std::size_t k = 0; k < reduction_dim_k; k += 4)
            {
                const bfloat16_t* a_tile = a_panel + (k / 4) * 16;
                const bfloat16_t* b_tile = b_panel + (k / 4) * vl_bf16;

                const svbfloat16_t a01 = svld1rq_bf16(pg_bf16, a_tile);
                const svbfloat16_t a23 = svld1rq_bf16(pg_bf16, a_tile + 8);
                const svbfloat16_t b   = svld1_bf16(pg_bf16, b_tile);

                acc01 = svbfmmla(acc01, a01, b);
                acc23 = svbfmmla(acc23, a23, b);
            }

            return svcreate2_f32(acc01, acc23);
        }

        inline auto gemm_bfmmla_4x2nr_hotkernel(
            const bfloat16_t* a_panel,
            const bfloat16_t* b_panel0,
            const bfloat16_t* b_panel1,
            std::size_t reduction_dim_k) -> svfloat32x4_t
        {
            // Work on two independent N panels at once.  This reuses both A
            // broadcasts, exposes four independent BFMMLA dependency chains,
            // and preserves the per-output reduction order of the 4xNR kernel.
            svfloat32_t acc0_01 = svdup_n_f32(0.0F);
            svfloat32_t acc0_23 = svdup_n_f32(0.0F);
            svfloat32_t acc1_01 = svdup_n_f32(0.0F);
            svfloat32_t acc1_23 = svdup_n_f32(0.0F);

            const svbool_t pg_bf16    = svptrue_b16();
            const std::size_t vl_bf16 = svcnth();

            for (std::size_t k = 0; k < reduction_dim_k; k += 4)
            {
                const std::size_t tile   = k / 4;
                const bfloat16_t* a_tile = a_panel + tile * 16;
                const svbfloat16_t a01   = svld1rq_bf16(pg_bf16, a_tile);
                const svbfloat16_t a23   = svld1rq_bf16(pg_bf16, a_tile + 8);

                const svbfloat16_t b0 = svld1_bf16(pg_bf16, b_panel0 + tile * vl_bf16);
                acc0_01               = svbfmmla(acc0_01, a01, b0);
                acc0_23               = svbfmmla(acc0_23, a23, b0);

                const svbfloat16_t b1 = svld1_bf16(pg_bf16, b_panel1 + tile * vl_bf16);
                acc1_01               = svbfmmla(acc1_01, a01, b1);
                acc1_23               = svbfmmla(acc1_23, a23, b1);
            }

            return svcreate4_f32(acc0_01, acc0_23, acc1_01, acc1_23);
        }

        inline void gemm_bfmmla_4xnr_accum(
            const bfloat16_t* a_panel,
            const bfloat16_t* b_panel,
            float* c,
            float* c_bias,
            std::size_t k_padded,
            std::size_t ldc,
            std::size_t NR,
            std::size_t rows,
            svbool_t pg_cols,
            bool bias_is_vector)
        {
            auto acc          = gemm_bfmmla_4xnr_hotkernel(a_panel, b_panel, k_padded);
            svfloat32_t acc01 = svget2_f32(acc, 0);
            svfloat32_t acc23 = svget2_f32(acc, 1);

            const auto load_bias = [&](std::size_t row) -> svfloat32_t
            {
                const float* bias_ptr = bias_is_vector ? c_bias : c_bias + (row * ldc);
                return svld1_f32(pg_cols, bias_ptr);
            };

            if (std::min<std::size_t>(rows, 2) > 0)
                svst1_f32(pg_cols, c, svadd_f32_z(pg_cols, load_bias(0), packed_pair_row0(acc01)));
            if (std::min<std::size_t>(rows, 2) > 1)
                svst1_f32(
                    pg_cols,
                    c + ldc,
                    svadd_f32_z(pg_cols, load_bias(1), packed_pair_row1(acc01)));
            if (rows > 2)
            {
                if (rows - 2 > 0)
                    svst1_f32(
                        pg_cols,
                        c + 2 * ldc,
                        svadd_f32_z(pg_cols, load_bias(2), packed_pair_row0(acc23)));
                if (rows - 2 > 1)
                    svst1_f32(
                        pg_cols,
                        c + 3 * ldc,
                        svadd_f32_z(pg_cols, load_bias(3), packed_pair_row1(acc23)));
            }
        }

        inline void gemm_bfmmla_4xnr(
            const bfloat16_t* a_panel,
            const bfloat16_t* b_panel,
            float* c,
            std::size_t k_padded,
            std::size_t ldc,
            std::size_t rows,
            svbool_t pg_cols)
        {
            // Micro-kernel for one MR x NR C tile.  Each svbfmmla consumes four K
            // values from A and a packed RHS vector, then accumulates two output rows.
            // acc01 holds rows 0/1; acc23 holds rows 2/3.  Edge rows are computed from
            // zero-padded A and skipped at store time.
            auto acc          = gemm_bfmmla_4xnr_hotkernel(a_panel, b_panel, k_padded);
            svfloat32_t acc01 = svget2_f32(acc, 0);
            svfloat32_t acc23 = svget2_f32(acc, 1);

            if (std::min<std::size_t>(rows, 2) > 0) svst1_f32(pg_cols, c, packed_pair_row0(acc01));
            if (std::min<std::size_t>(rows, 2) > 1)
                svst1_f32(pg_cols, c + ldc, packed_pair_row1(acc01));
            if (rows > 2)
            {
                if (rows - 2 > 0) svst1_f32(pg_cols, c + 2 * ldc, packed_pair_row0(acc23));
                if (rows - 2 > 1) svst1_f32(pg_cols, c + 3 * ldc, packed_pair_row1(acc23));
            }
        }

        template <bool accumulate>
        inline void gemm_bfmmla_store_4xnr(
            svfloat32_t acc01,
            svfloat32_t acc23,
            float* c,
            float* c_bias,
            std::size_t ldc,
            std::size_t rows,
            svbool_t pg_cols)
        {
            const auto add_base = [&](svfloat32_t value, std::size_t row)
            {
                if constexpr (accumulate)
                {
                    return svadd_f32_x(pg_cols, value, svld1_f32(pg_cols, c + row * ldc));
                }
                if (c_bias != nullptr)
                {
                    return svadd_f32_x(pg_cols, value, svld1_f32(pg_cols, c_bias));
                }
                return value;
            };

            if (rows > 0) svst1_f32(pg_cols, c, add_base(packed_pair_row0(acc01), 0));
            if (rows > 1) svst1_f32(pg_cols, c + ldc, add_base(packed_pair_row1(acc01), 1));
            if (rows > 2) svst1_f32(pg_cols, c + 2 * ldc, add_base(packed_pair_row0(acc23), 2));
            if (rows > 3) svst1_f32(pg_cols, c + 3 * ldc, add_base(packed_pair_row1(acc23), 3));
        }

        template <bool accumulate>
        inline void gemm_bfmmla_4x2nr(
            const bfloat16_t* a_panel,
            const bfloat16_t* b_panel0,
            const bfloat16_t* b_panel1,
            float* c,
            float* c_bias,
            std::size_t k_padded,
            std::size_t ldc,
            std::size_t NR,
            std::size_t rows,
            svbool_t pg_cols0,
            svbool_t pg_cols1)
        {
            const auto acc = gemm_bfmmla_4x2nr_hotkernel(a_panel, b_panel0, b_panel1, k_padded);
            gemm_bfmmla_store_4xnr<accumulate>(
                svget4_f32(acc, 0),
                svget4_f32(acc, 1),
                c,
                c_bias,
                ldc,
                rows,
                pg_cols0);
            gemm_bfmmla_store_4xnr<accumulate>(
                svget4_f32(acc, 2),
                svget4_f32(acc, 3),
                c + NR,
                c_bias == nullptr ? nullptr : c_bias + NR,
                ldc,
                rows,
                pg_cols1);
        }

        template <bool accumulate>
        inline void gemm_bfmmla_4x4nr(
            const bfloat16_t* a_panel,
            const bfloat16_t* b_panel,
            float* c,
            float* c_bias,
            std::size_t k_padded,
            std::size_t ldc,
            std::size_t NR,
            std::size_t rows,
            svbool_t pg_cols0,
            svbool_t pg_cols1,
            svbool_t pg_cols2,
            svbool_t pg_cols3)
        {
            svfloat32_t acc0_01 = svdup_n_f32(0.0F);
            svfloat32_t acc0_23 = svdup_n_f32(0.0F);
            svfloat32_t acc1_01 = svdup_n_f32(0.0F);
            svfloat32_t acc1_23 = svdup_n_f32(0.0F);
            svfloat32_t acc2_01 = svdup_n_f32(0.0F);
            svfloat32_t acc2_23 = svdup_n_f32(0.0F);
            svfloat32_t acc3_01 = svdup_n_f32(0.0F);
            svfloat32_t acc3_23 = svdup_n_f32(0.0F);

            const svbool_t pg_bf16         = svptrue_b16();
            const std::size_t vl_bf16      = svcnth();
            const std::size_t panel_stride = k_padded * NR;
            for (std::size_t k = 0; k < k_padded; k += 4)
            {
                const std::size_t tile   = k / 4;
                const bfloat16_t* a_tile = a_panel + tile * 16;
                const bfloat16_t* b_tile = b_panel + tile * vl_bf16;
                const svbfloat16_t a01   = svld1rq_bf16(pg_bf16, a_tile);
                const svbfloat16_t a23   = svld1rq_bf16(pg_bf16, a_tile + 8);

                const svbfloat16_t b0 = svld1_bf16(pg_bf16, b_tile);
                acc0_01               = svbfmmla(acc0_01, a01, b0);
                acc0_23               = svbfmmla(acc0_23, a23, b0);
                const svbfloat16_t b1 = svld1_bf16(pg_bf16, b_tile + panel_stride);
                acc1_01               = svbfmmla(acc1_01, a01, b1);
                acc1_23               = svbfmmla(acc1_23, a23, b1);
                const svbfloat16_t b2 = svld1_bf16(pg_bf16, b_tile + 2 * panel_stride);
                acc2_01               = svbfmmla(acc2_01, a01, b2);
                acc2_23               = svbfmmla(acc2_23, a23, b2);
                const svbfloat16_t b3 = svld1_bf16(pg_bf16, b_tile + 3 * panel_stride);
                acc3_01               = svbfmmla(acc3_01, a01, b3);
                acc3_23               = svbfmmla(acc3_23, a23, b3);
            }

            gemm_bfmmla_store_4xnr<accumulate>(acc0_01, acc0_23, c, c_bias, ldc, rows, pg_cols0);
            gemm_bfmmla_store_4xnr<accumulate>(
                acc1_01,
                acc1_23,
                c + NR,
                c_bias == nullptr ? nullptr : c_bias + NR,
                ldc,
                rows,
                pg_cols1);
            gemm_bfmmla_store_4xnr<accumulate>(
                acc2_01,
                acc2_23,
                c + 2 * NR,
                c_bias == nullptr ? nullptr : c_bias + 2 * NR,
                ldc,
                rows,
                pg_cols2);
            gemm_bfmmla_store_4xnr<accumulate>(
                acc3_01,
                acc3_23,
                c + 3 * NR,
                c_bias == nullptr ? nullptr : c_bias + 3 * NR,
                ldc,
                rows,
                pg_cols3);
        }

        template <bool accumulate>
        inline void gemm_sve(
            const PackedMatrix<bfloat16_t>& packedA,
            const PackedMatrix<bfloat16_t>& packedB,
            PackedMatrix<float>& packedC,
            const MatrixPackingInfo<bfloat16_t, float>& MPInfo,
            float* c_bias = nullptr)
        {
            if (packedA.data == nullptr || packedB.data == nullptr || packedC.data == nullptr)
            {
                return;
            }

            const size_t M        = packedC.rows;
            const size_t N        = packedC.cols;
            const size_t K_padded = packedA.cols;
            const size_t NR       = MPInfo.NR;

            for (size_t m = 0; m < M; m += MPInfo.MR)
            {
                for (size_t n = 0; n < N;)
                {
                    const size_t rows         = std::min(MPInfo.MR, M - m);
                    const bfloat16_t* a_panel = packedA.data + m * packedA.cols;

                    const size_t panel        = n / NR;
                    const bfloat16_t* b_panel = packedB.data + panel * K_padded * NR;
                    const size_t cols         = std::min(N - n, NR);
                    const svbool_t pg_cols =
                        svwhilelt_b32(uint64_t{ 0 }, static_cast<uint64_t>(cols));

                    if (n + 3 * NR < N)
                    {
                        const svbool_t pg_cols1 =
                            svwhilelt_b32(uint64_t{ 0 }, static_cast<uint64_t>(NR));
                        const svbool_t pg_cols2 = pg_cols1;
                        const size_t cols3      = std::min(N - n - 3 * NR, NR);
                        const svbool_t pg_cols3 =
                            svwhilelt_b32(uint64_t{ 0 }, static_cast<uint64_t>(cols3));

                        if constexpr (accumulate)
                        {
                            gemm_bfmmla_4x4nr<true>(
                                a_panel,
                                b_panel,
                                packedC.data + m * packedC.stride + n,
                                nullptr,
                                K_padded,
                                packedC.stride,
                                NR,
                                rows,
                                pg_cols,
                                pg_cols1,
                                pg_cols2,
                                pg_cols3);
                        }
                        else
                        {
                            gemm_bfmmla_4x4nr<false>(
                                a_panel,
                                b_panel,
                                packedC.data + m * packedC.stride + n,
                                c_bias == nullptr ? nullptr : c_bias + n,
                                K_padded,
                                packedC.stride,
                                NR,
                                rows,
                                pg_cols,
                                pg_cols1,
                                pg_cols2,
                                pg_cols3);
                        }
                        n += 4 * NR;
                        continue;
                    }

                    if (n + NR < N)
                    {
                        const size_t cols1 = std::min(N - n - NR, NR);
                        const svbool_t pg_cols1 =
                            svwhilelt_b32(uint64_t{ 0 }, static_cast<uint64_t>(cols1));
                        const bfloat16_t* b_panel1 = b_panel + K_padded * NR;

                        if constexpr (accumulate)
                        {
                            gemm_bfmmla_4x2nr<true>(
                                a_panel,
                                b_panel,
                                b_panel1,
                                packedC.data + m * packedC.stride + n,
                                nullptr,
                                K_padded,
                                packedC.stride,
                                NR,
                                rows,
                                pg_cols,
                                pg_cols1);
                        }
                        else
                        {
                            gemm_bfmmla_4x2nr<false>(
                                a_panel,
                                b_panel,
                                b_panel1,
                                packedC.data + m * packedC.stride + n,
                                c_bias == nullptr ? nullptr : c_bias + n,
                                K_padded,
                                packedC.stride,
                                NR,
                                rows,
                                pg_cols,
                                pg_cols1);
                        }
                        n += 2 * NR;
                        continue;
                    }

                    if constexpr (accumulate)
                    {
                        gemm_bfmmla_4xnr_accum(
                            a_panel,
                            b_panel,
                            packedC.data + m * packedC.stride + n,
                            packedC.data + m * packedC.stride + n,
                            K_padded,
                            packedC.stride,
                            NR,
                            rows,
                            pg_cols,
                            false);
                    }
                    else
                    {
                        if (c_bias == nullptr)
                        {
                            gemm_bfmmla_4xnr(
                                a_panel,
                                b_panel,
                                packedC.data + m * packedC.stride + n,
                                K_padded,
                                packedC.stride,
                                rows,
                                pg_cols);
                        }
                        else
                        {
                            gemm_bfmmla_4xnr_accum(
                                a_panel,
                                b_panel,
                                packedC.data + m * packedC.stride + n,
                                c_bias + n,
                                K_padded,
                                packedC.stride,
                                NR,
                                rows,
                                pg_cols,
                                true);
                        }
                    }
                    n += NR;
                }
            }
        }

        inline void gemm_sve(
            const bfloat16_t* a,
            const bfloat16_t* b,
            float* c,
            std::size_t M,
            std::size_t N,
            std::size_t K,
            std::size_t lda, // row stride of a (elements; >= K)
            std::size_t ldb, // row stride of b (elements; >= N)
            std::size_t ldc, // row stride of c (elements; >= N)
            bool accum,
            float* c_bias = nullptr)
        {
            if (a == nullptr || b == nullptr || c == nullptr) { return; }

            // Benchmark-oriented wrapper: pack caller-owned row-major A/B buffers once,
            // then time repeated executions of the packed GEMM into caller-owned C.
            // a/b/c may each be sub-blocks of larger row-major buffers, so their true
            // row strides (lda/ldb/ldc) can exceed the logical K/N extents below.
            MatrixPackingInfo<bfloat16_t, float> MPInfo(M, N, K);
            PackedMatrix<bfloat16_t> packedA;
            PackedMatrix<bfloat16_t> packedB;
            PackedMatrix<float> packedC(M, N, ldc, c);

            pack_bfloat16(
                PackedMatrix<bfloat16_t>(M, K, lda, const_cast<bfloat16_t*>(a)),
                packedA,
                MPInfo);
            interleave_pack_bfloat16(
                PackedMatrix<bfloat16_t>(K, N, ldb, const_cast<bfloat16_t*>(b)),
                packedB,
                MPInfo);
            if (accum)
                gemm_sve<true>(packedA, packedB, packedC, MPInfo, c_bias);
            else
                gemm_sve<false>(packedA, packedB, packedC, MPInfo, c_bias);
        }

        inline void gemm_sve(
            const bfloat16_t* a,
            const bfloat16_t* b,
            float* c,
            std::size_t M,
            std::size_t N,
            std::size_t K,
            bool accum,
            float* c_bias = nullptr)
        {
            // No explicit strides supplied: assume tightly packed row-major buffers.
            gemm_sve(a, b, c, M, N, K, K, N, N, accum, c_bias);
        }

        template <bool accum>
        inline void gemv_hotkernel(
            const bfloat16_t* a, // 1 x K
            const bfloat16_t* b, // K x N (row-major; ldb is the true row stride)
            float* c,            // 1 x N
            std::size_t K,       // rows of b (K)
            std::size_t N,       // cols of b (N)
            std::size_t ldb,     // row stride of b (elements; >= N)
            float* c_bias = nullptr)
        {
            // Vectorize over the contiguous N dimension.  One BF16 load supplies
            // two FP32 vectors, amortizing A's scalar broadcast and the K-loop
            // control over 2 * svcntw() output columns.
            const std::size_t vl_f32  = svcntw();
            const std::size_t vl_bf16 = svcnth();

            for (std::size_t n = 0; n < N; n += vl_bf16)
            {
                const svbool_t pg_bf16 =
                    svwhilelt_b16(static_cast<uint64_t>(n), static_cast<uint64_t>(N));
                const svbool_t pg_lo =
                    svwhilelt_b32(static_cast<uint64_t>(n), static_cast<uint64_t>(N));
                const svbool_t pg_hi =
                    svwhilelt_b32(static_cast<uint64_t>(n + vl_f32), static_cast<uint64_t>(N));
                float* const c_hi = c + std::min(n + vl_f32, N);
                const float* const bias_hi =
                    c_bias == nullptr ? nullptr : c_bias + std::min(n + vl_f32, N);

                svfloat32_t sum_lo = svdup_n_f32(0.0F);
                svfloat32_t sum_hi = svdup_n_f32(0.0F);

                const bfloat16_t* b_row = b + n;
                std::size_t k           = 0;
                for (; k + 1 < K; k += 2, b_row += 2 * ldb)
                {
                    const float a0 = simd::sve::bf16_to_fp32(std::bit_cast<__bf16>(a[k]));
                    const float a1 = simd::sve::bf16_to_fp32(std::bit_cast<__bf16>(a[k + 1]));
                    const svfloat32x2_t b0_f32 =
                        simd::sve::bf16_to_fp32(svld1_bf16(pg_bf16, b_row));
                    const svfloat32x2_t b1_f32 =
                        simd::sve::bf16_to_fp32(svld1_bf16(pg_bf16, b_row + ldb));

                    svfloat32_t pair_lo = svmul_n_f32_x(pg_lo, svget2_f32(b0_f32, 0), a0);
                    svfloat32_t pair_hi = svmul_n_f32_x(pg_hi, svget2_f32(b0_f32, 1), a0);
                    pair_lo             = svmla_n_f32_x(pg_lo, pair_lo, svget2_f32(b1_f32, 0), a1);
                    pair_hi             = svmla_n_f32_x(pg_hi, pair_hi, svget2_f32(b1_f32, 1), a1);
                    sum_lo              = svadd_f32_x(pg_lo, sum_lo, pair_lo);
                    sum_hi              = svadd_f32_x(pg_hi, sum_hi, pair_hi);
                }
                if (k < K)
                {
                    const float a_k = simd::sve::bf16_to_fp32(std::bit_cast<__bf16>(a[k]));
                    const svfloat32x2_t b_f32 = simd::sve::bf16_to_fp32(svld1_bf16(pg_bf16, b_row));
                    sum_lo = svmla_n_f32_x(pg_lo, sum_lo, svget2_f32(b_f32, 0), a_k);
                    sum_hi = svmla_n_f32_x(pg_hi, sum_hi, svget2_f32(b_f32, 1), a_k);
                }

                if constexpr (accum)
                {
                    sum_lo = svadd_f32_x(pg_lo, sum_lo, svld1_f32(pg_lo, c + n));
                    sum_hi = svadd_f32_x(pg_hi, sum_hi, svld1_f32(pg_hi, c_hi));
                }
                else if (c_bias != nullptr)
                {
                    sum_lo = svadd_f32_x(pg_lo, sum_lo, svld1_f32(pg_lo, c_bias + n));
                    sum_hi = svadd_f32_x(pg_hi, sum_hi, svld1_f32(pg_hi, bias_hi));
                }

                svst1_f32(pg_lo, c + n, sum_lo);
                svst1_f32(pg_hi, c_hi, sum_hi);
            }
        }

        inline void gemv_sve(
            const bfloat16_t* a, // Vector a
            const bfloat16_t* b, // Matrix b
            float* c,
            std::size_t K,   // rows
            std::size_t N,   // cols
            std::size_t ldb, // row stride of b (elements; >= N)
            bool accum,
            float* c_bias = nullptr)
        {
            if (accum)
                gemv_hotkernel<true>(a, b, c, K, N, ldb, c_bias);
            else
                gemv_hotkernel<false>(a, b, c, K, N, ldb, c_bias);
        }

        inline void gemv_sve(
            const bfloat16_t* a,
            const bfloat16_t* b,
            float* c,
            std::size_t K,
            std::size_t N,
            bool accum,
            float* c_bias = nullptr)
        {
            // No explicit stride supplied: assume b is tightly packed (row stride == N).
            gemv_sve(a, b, c, K, N, N, accum, c_bias);
        }

        // =====================================================================
        //  int8 GEMM / GEMV (SVE2)
        // =====================================================================
        //
        //  out[i][j] = sum_k a[i][k] * b[k][j], accumulated in int32. int8 GEMM
        //  is exact, so this must match a scalar reference bit-for-bit; there is
        //  no rounding slack to hide an ordering mistake.
        //
        //  Unlike the bf16 path there is no packing step: kernel::pack_b has an
        //  AMX branch and an AVX512-VNNI branch but no ARM branch, so B arrives
        //  logically row-major (K x N) and consecutive columns are contiguous for
        //  a fixed k. That makes the natural shape "vectorise across N, broadcast
        //  the A scalar" rather than the dot-product layout SDOT/SMMLA want —
        //  those would need a matching ARM pack_b branch, and the parity harness
        //  validates (layout, kernel) as a unit, so changing one means changing
        //  both. Keeping B row-major keeps this kernel correct against the
        //  existing golden.
        //
        //  svld1sb_s32 does the int8 -> int32 widening as part of the load, so the
        //  inner loop is one load plus one multiply-accumulate per k.

        // Single row of A against all of B. Also serves as the GEMV kernel.
        inline void gemm_i8_sve_row1(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t b_col_cap,
            bool accumulate)
        {
            const std::size_t vl = svcntw(); // int32 lanes

            for (std::size_t j0 = 0; j0 < n_cols; j0 += vl)
            {
                const svbool_t pg = svwhilelt_b32(j0, n_cols);

                svint32_t acc = svdup_n_s32(0);
                for (std::size_t k = 0; k < k_cols; ++k)
                {
                    const svint32_t bv = svld1sb_s32(pg, &b[(k * b_col_cap) + j0]);
                    acc                = svmla_n_s32_x(pg, acc, bv, a[k]);
                }

                if (accumulate) { acc = svadd_s32_x(pg, acc, svld1_s32(pg, &out[j0])); }
                svst1_s32(pg, &out[j0], acc);
            }
        }

        // Four rows of A per pass so each B vector load is reused four times.
        inline void gemm_i8_sve_rows4(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t a_col_cap,
            std::size_t b_col_cap,
            std::size_t out_col_cap,
            bool accumulate)
        {
            const std::size_t vl = svcntw();

            const std::int8_t* a0 = a;
            const std::int8_t* a1 = a + a_col_cap;
            const std::int8_t* a2 = a + (2 * a_col_cap);
            const std::int8_t* a3 = a + (3 * a_col_cap);

            for (std::size_t j0 = 0; j0 < n_cols; j0 += vl)
            {
                const svbool_t pg = svwhilelt_b32(j0, n_cols);

                svint32_t acc0 = svdup_n_s32(0);
                svint32_t acc1 = svdup_n_s32(0);
                svint32_t acc2 = svdup_n_s32(0);
                svint32_t acc3 = svdup_n_s32(0);

                for (std::size_t k = 0; k < k_cols; ++k)
                {
                    const svint32_t bv = svld1sb_s32(pg, &b[(k * b_col_cap) + j0]);
                    acc0               = svmla_n_s32_x(pg, acc0, bv, a0[k]);
                    acc1               = svmla_n_s32_x(pg, acc1, bv, a1[k]);
                    acc2               = svmla_n_s32_x(pg, acc2, bv, a2[k]);
                    acc3               = svmla_n_s32_x(pg, acc3, bv, a3[k]);
                }

                std::int32_t* o0 = out + j0;
                std::int32_t* o1 = out + out_col_cap + j0;
                std::int32_t* o2 = out + (2 * out_col_cap) + j0;
                std::int32_t* o3 = out + (3 * out_col_cap) + j0;

                if (accumulate)
                {
                    acc0 = svadd_s32_x(pg, acc0, svld1_s32(pg, o0));
                    acc1 = svadd_s32_x(pg, acc1, svld1_s32(pg, o1));
                    acc2 = svadd_s32_x(pg, acc2, svld1_s32(pg, o2));
                    acc3 = svadd_s32_x(pg, acc3, svld1_s32(pg, o3));
                }

                svst1_s32(pg, o0, acc0);
                svst1_s32(pg, o1, acc1);
                svst1_s32(pg, o2, acc2);
                svst1_s32(pg, o3, acc3);
            }
        }

        inline void gemm_i8_sve(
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
            std::size_t i = 0;
            for (; i + 4 <= m_rows; i += 4)
            {
                gemm_i8_sve_rows4(
                    out + (i * out_col_cap),
                    a + (i * a_col_cap),
                    b,
                    k_cols,
                    n_cols,
                    a_col_cap,
                    b_col_cap,
                    out_col_cap,
                    accumulate);
            }
            for (; i < m_rows; ++i)
            {
                gemm_i8_sve_row1(
                    out + (i * out_col_cap),
                    a + (i * a_col_cap),
                    b,
                    k_cols,
                    n_cols,
                    b_col_cap,
                    accumulate);
            }
        }

        inline void gemv_i8_sve(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t b_col_cap,
            bool accumulate)
        {
            gemm_i8_sve_row1(out, a, b, k_cols, n_cols, b_col_cap, accumulate);
        }

    } // namespace arm_sve
} // namespace gemm_kernels