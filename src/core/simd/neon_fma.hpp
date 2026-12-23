#pragma once

#include "core/simd/neon_ops.hpp"
#include <cmath>
#include <cstddef>
#include <print>

namespace simd {
    namespace neon {

        inline void gemm_rm_rm_pack(
            float* __restrict__ matrix_c,
            const __bf16* __restrict__ matrix_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t M,
            std::size_t K,
            std::size_t N,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            if ((b_tile_rows % 2) != 0 || (b_tile_cols % (2 * simd::neon::FP32_LANE_WIDTH)) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
                return;
            }

            const std::size_t K_PAIRS      = b_tile_rows / 2;
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            constexpr std::size_t MR               = 8; // widened from 4 -> halves B traffic again
            constexpr std::size_t PREFETCH_K_AHEAD = 4;
            const std::size_t m_main               = (M / MR) * MR;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;

                for (std::size_t m = 0; m < m_main; m += MR)
                {
                    const __bf16* a_ptr[MR];
                    float* c_ptr[MR];
                    for (std::size_t r = 0; r < MR; ++r)
                    {
                        a_ptr[r] = matrix_a + (m + r) * K;
                        c_ptr[r] = matrix_c + (m + r) * N + c_position;
                    }

                    float32x4_t acc0[MR], acc1[MR];
                    for (std::size_t r = 0; r < MR; ++r)
                    {
                        if (accumulate_output)
                        {
                            acc0[r] = simd::neon::load(c_ptr[r]);
                            acc1[r] = simd::neon::load(c_ptr[r] + simd::neon::FP32_LANE_WIDTH);
                        }
                        else
                        {
                            acc0[r] = simd::neon::zero();
                            acc1[r] = simd::neon::zero();
                        }
                    }

                    for (std::size_t k = 0; k < K_PAIRS; ++k)
                    {
                        const std::size_t b_position =
                            (2 * k * b_tile_cols) + (n * simd::neon::BF16_LANE_WIDTH);

                        if (k + PREFETCH_K_AHEAD < K_PAIRS)
                        {
                            const std::size_t pf_pos = (2 * (k + PREFETCH_K_AHEAD) * b_tile_cols) +
                                                       (n * simd::neon::BF16_LANE_WIDTH);
                            __builtin_prefetch(matrix_b + pf_pos, 0, 3);
                        }

                        const auto b0 = simd::neon::load_bf16(matrix_b + b_position);
                        const auto b1 = simd::neon::load_bf16(
                            matrix_b + b_position + simd::neon::BF16_LANE_WIDTH);

                        for (std::size_t r = 0; r < MR; ++r)
                        {
                            const auto a00 = simd::neon::broadcast_bf16_pair(a_ptr[r], k * 2);
                            acc0[r]        = simd::neon::dpbf16(acc0[r], a00, b0);
                            acc1[r]        = simd::neon::dpbf16(acc1[r], a00, b1);
                        }
                    }

                    for (std::size_t r = 0; r < MR; ++r)
                    {
                        simd::neon::store(c_ptr[r], acc0[r]);
                        simd::neon::store(c_ptr[r] + simd::neon::FP32_LANE_WIDTH, acc1[r]);
                    }
                }

                // M remainder (< MR rows left) -- unchanged single-row path
                for (std::size_t m = m_main; m < M; ++m)
                {
                    const auto* a_ptr = matrix_a + m * K;
                    auto* c_ptr       = matrix_c + m * N + c_position;

                    float32x4_t acc0 =
                        accumulate_output ? simd::neon::load(c_ptr) : simd::neon::zero();
                    float32x4_t acc1 = accumulate_output
                                           ? simd::neon::load(c_ptr + simd::neon::FP32_LANE_WIDTH)
                                           : simd::neon::zero();

                    for (std::size_t k = 0; k < K_PAIRS; ++k)
                    {
                        const auto a00 = simd::neon::broadcast_bf16_pair(a_ptr, k * 2);
                        const std::size_t b_position =
                            (2 * k * b_tile_cols) + (n * simd::neon::BF16_LANE_WIDTH);
                        const auto b0 = simd::neon::load_bf16(matrix_b + b_position);
                        const auto b1 = simd::neon::load_bf16(
                            matrix_b + b_position + simd::neon::BF16_LANE_WIDTH);

                        acc0 = simd::neon::dpbf16(acc0, a00, b0);
                        acc1 = simd::neon::dpbf16(acc1, a00, b1);
                    }

                    simd::neon::store(c_ptr, acc0);
                    simd::neon::store(c_ptr + simd::neon::FP32_LANE_WIDTH, acc1);
                }
            }
        }

        inline void gemm_rm_rm_pack_bias(
            float* __restrict__ matrix_c,
            const __bf16* __restrict__ matrix_a,
            const __bf16* __restrict__ matrix_b,
            const float* __restrict__ bias,
            std::size_t M,
            std::size_t K,
            std::size_t N,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            constexpr std::size_t LANE       = simd::neon::FP32_LANE_WIDTH;
            constexpr std::size_t BF16_LANES = simd::neon::BF16_LANE_WIDTH;

            constexpr std::size_t MR               = 8;
            constexpr std::size_t NR               = 2;
            constexpr std::size_t PREFETCH_K_AHEAD = 4;

            if ((b_tile_rows % 2) != 0 || (b_tile_cols % (2 * LANE)) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
                return;
            }

            const std::size_t K_PAIRS      = b_tile_rows / 2;
            const std::size_t NUM_COL_VECS = b_tile_cols / LANE;

            const std::size_t m_main = (M / MR) * MR;

            // ============================================================
            // Main MR = 8 x NR = 2
            //
            // 8 rows
            // 2 FP32 vectors = 8 output columns
            //
            // B vectors are loaded once and reused across all 8 rows.
            // ============================================================

            for (std::size_t n = 0; n + NR <= NUM_COL_VECS; n += NR)
            {
                const std::size_t c_position = n * LANE;

                for (std::size_t m = 0; m < m_main; m += MR)
                {
                    const __bf16* a_ptr[MR];
                    float* c_ptr[MR];

                    for (std::size_t r = 0; r < MR; ++r)
                    {
                        a_ptr[r] = matrix_a + (m + r) * K;
                        c_ptr[r] = matrix_c + (m + r) * N + c_position;
                    }

                    float32x4_t acc0[MR];
                    float32x4_t acc1[MR];

                    // --------------------------------------------------------
                    // Initialize accumulators
                    // --------------------------------------------------------

                    for (std::size_t r = 0; r < MR; ++r)
                    {
                        if (accumulate_output)
                        {
                            acc0[r] = simd::neon::load(c_ptr[r]);
                            acc1[r] = simd::neon::load(c_ptr[r] + LANE);
                        }
                        else
                        {
                            acc0[r] = simd::neon::load(bias + c_position);

                            acc1[r] = simd::neon::load(bias + c_position + LANE);
                        }
                    }

                    // --------------------------------------------------------
                    // K loop
                    // --------------------------------------------------------

                    for (std::size_t k = 0; k < K_PAIRS; ++k)
                    {
                        const std::size_t b_position = (2 * k * b_tile_cols) + (n * BF16_LANES);

                        // ----------------------------------------------------
                        // Prefetch future B panel
                        // ----------------------------------------------------

                        if (k + PREFETCH_K_AHEAD < K_PAIRS)
                        {
                            const std::size_t pf_position =
                                (2 * (k + PREFETCH_K_AHEAD) * b_tile_cols) + (n * BF16_LANES);

                            __builtin_prefetch(matrix_b + pf_position, 0, 3);
                        }

                        // ----------------------------------------------------
                        // Load B once.
                        //
                        // Reused by all 8 rows.
                        // ----------------------------------------------------

                        const auto b0 = simd::neon::load_bf16(matrix_b + b_position);

                        const auto b1 = simd::neon::load_bf16(matrix_b + b_position + BF16_LANES);

                        // ----------------------------------------------------
                        // Rows 0 - 7
                        // ----------------------------------------------------

                        const auto a00 = simd::neon::broadcast_bf16_pair(a_ptr[0], k * 2);

                        const auto a01 = simd::neon::broadcast_bf16_pair(a_ptr[1], k * 2);

                        const auto a02 = simd::neon::broadcast_bf16_pair(a_ptr[2], k * 2);

                        const auto a03 = simd::neon::broadcast_bf16_pair(a_ptr[3], k * 2);

                        const auto a04 = simd::neon::broadcast_bf16_pair(a_ptr[4], k * 2);

                        const auto a05 = simd::neon::broadcast_bf16_pair(a_ptr[5], k * 2);

                        const auto a06 = simd::neon::broadcast_bf16_pair(a_ptr[6], k * 2);

                        const auto a07 = simd::neon::broadcast_bf16_pair(a_ptr[7], k * 2);

                        acc0[0] = simd::neon::dpbf16(acc0[0], a00, b0);
                        acc1[0] = simd::neon::dpbf16(acc1[0], a00, b1);

                        acc0[1] = simd::neon::dpbf16(acc0[1], a01, b0);
                        acc1[1] = simd::neon::dpbf16(acc1[1], a01, b1);

                        acc0[2] = simd::neon::dpbf16(acc0[2], a02, b0);
                        acc1[2] = simd::neon::dpbf16(acc1[2], a02, b1);

                        acc0[3] = simd::neon::dpbf16(acc0[3], a03, b0);
                        acc1[3] = simd::neon::dpbf16(acc1[3], a03, b1);

                        acc0[4] = simd::neon::dpbf16(acc0[4], a04, b0);
                        acc1[4] = simd::neon::dpbf16(acc1[4], a04, b1);

                        acc0[5] = simd::neon::dpbf16(acc0[5], a05, b0);
                        acc1[5] = simd::neon::dpbf16(acc1[5], a05, b1);

                        acc0[6] = simd::neon::dpbf16(acc0[6], a06, b0);
                        acc1[6] = simd::neon::dpbf16(acc1[6], a06, b1);

                        acc0[7] = simd::neon::dpbf16(acc0[7], a07, b0);
                        acc1[7] = simd::neon::dpbf16(acc1[7], a07, b1);
                    }

                    // --------------------------------------------------------
                    // Store
                    // --------------------------------------------------------

                    for (std::size_t r = 0; r < MR; ++r)
                    {
                        simd::neon::store(c_ptr[r], acc0[r]);

                        simd::neon::store(c_ptr[r] + LANE, acc1[r]);
                    }
                }

                // ============================================================
                // Remaining M rows
                // ============================================================

                for (std::size_t m = m_main; m < M; ++m)
                {
                    const __bf16* a_ptr = matrix_a + m * K;

                    float* c_ptr = matrix_c + m * N + c_position;

                    float32x4_t acc0;
                    float32x4_t acc1;

                    if (accumulate_output)
                    {
                        acc0 = simd::neon::load(c_ptr);

                        acc1 = simd::neon::load(c_ptr + LANE);
                    }
                    else
                    {
                        acc0 = simd::neon::load(bias + c_position);

                        acc1 = simd::neon::load(bias + c_position + LANE);
                    }

                    for (std::size_t k = 0; k < K_PAIRS; ++k)
                    {
                        const std::size_t b_position = (2 * k * b_tile_cols) + (n * BF16_LANES);

                        const auto av = simd::neon::broadcast_bf16_pair(a_ptr, k * 2);

                        const auto b0 = simd::neon::load_bf16(matrix_b + b_position);

                        const auto b1 = simd::neon::load_bf16(matrix_b + b_position + BF16_LANES);

                        acc0 = simd::neon::dpbf16(acc0, av, b0);

                        acc1 = simd::neon::dpbf16(acc1, av, b1);
                    }

                    simd::neon::store(c_ptr, acc0);

                    simd::neon::store(c_ptr + LANE, acc1);
                }
            }

            // ============================================================
            // Remaining N vector
            //
            // Handles odd NUM_COL_VECS.
            // ============================================================

            for (std::size_t n = (NUM_COL_VECS / NR) * NR; n < NUM_COL_VECS; ++n)
            {
                const std::size_t c_position = n * LANE;

                for (std::size_t m = 0; m < M; ++m)
                {
                    const __bf16* a_ptr = matrix_a + m * K;

                    float* c_ptr = matrix_c + m * N + c_position;

                    float32x4_t acc = accumulate_output ? simd::neon::load(c_ptr)
                                                        : simd::neon::load(bias + c_position);

                    for (std::size_t k = 0; k < K_PAIRS; ++k)
                    {
                        const std::size_t b_position = (2 * k * b_tile_cols) + (n * BF16_LANES);

                        const auto av = simd::neon::broadcast_bf16_pair(a_ptr, k * 2);

                        const auto bv = simd::neon::load_bf16(matrix_b + b_position);

                        acc = simd::neon::dpbf16(acc, av, bv);
                    }

                    simd::neon::store(c_ptr, acc);
                }
            }
        }
        // ============================================================
        // GEMV: out[N] (+)= a[K] * B[K,N]. M == 1 implicitly (decode path,
        // one token at a time), so there is no M dimension to block over --
        // this is already the optimal shape for the operation, same as the
        // AVX256 and SVE GEMV kernels. Left unchanged from the original.
        // ============================================================

        inline void gemv_rm_rm_pack(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            if ((b_tile_rows % 2) != 0 || (b_tile_cols % (2 * simd::neon::FP32_LANE_WIDTH)) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
                return;
            }

            const std::size_t K_PAIRS      = b_tile_rows / 2;
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;
                float32x4_t acc0;
                float32x4_t acc1;

                if (accumulate_output)
                {
                    acc0 = simd::neon::load(out_vector + c_position);
                    acc1 = simd::neon::load(out_vector + c_position + simd::neon::FP32_LANE_WIDTH);
                }
                else
                {
                    acc0 = simd::neon::zero();
                    acc1 = simd::neon::zero();
                }

                for (std::size_t k = 0; k < K_PAIRS; ++k)
                {
                    const auto a00 = simd::neon::broadcast_bf16_pair(vector_a, k * 2);
                    const std::size_t b_position =
                        (2 * k * b_tile_cols) + (n * simd::neon::BF16_LANE_WIDTH);
                    const auto b0 = simd::neon::load_bf16(matrix_b + b_position);
                    const auto b1 =
                        simd::neon::load_bf16(matrix_b + b_position + simd::neon::BF16_LANE_WIDTH);

                    acc0 = simd::neon::dpbf16(acc0, a00, b0);
                    acc1 = simd::neon::dpbf16(acc1, a00, b1);
                }

                simd::neon::store(out_vector + c_position, acc0);
                simd::neon::store(out_vector + c_position + simd::neon::FP32_LANE_WIDTH, acc1);
            }
        }

        inline void gemv_rm_rm_pack_bias(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            const float* __restrict__ bias,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            if ((b_tile_rows % 2) != 0 || (b_tile_cols % (2 * simd::neon::FP32_LANE_WIDTH)) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
                return;
            }

            const std::size_t K_PAIRS      = b_tile_rows / 2;
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;
                float32x4_t acc0;
                float32x4_t acc1;

                if (accumulate_output)
                {
                    acc0 = simd::neon::load(out_vector + c_position);
                    acc1 = simd::neon::load(out_vector + c_position + simd::neon::FP32_LANE_WIDTH);
                }
                else
                {
                    acc0 = simd::neon::load(bias + c_position);
                    acc1 = simd::neon::load(bias + c_position + simd::neon::FP32_LANE_WIDTH);
                }

                for (std::size_t k = 0; k < K_PAIRS; ++k)
                {
                    const auto a00 = simd::neon::broadcast_bf16_pair(vector_a, k * 2);
                    const std::size_t b_position =
                        (2 * k * b_tile_cols) + (n * simd::neon::BF16_LANE_WIDTH);
                    const auto b0 = simd::neon::load_bf16(matrix_b + b_position);
                    const auto b1 =
                        simd::neon::load_bf16(matrix_b + b_position + simd::neon::BF16_LANE_WIDTH);

                    acc0 = simd::neon::dpbf16(acc0, a00, b0);
                    acc1 = simd::neon::dpbf16(acc1, a00, b1);
                }

                simd::neon::store(out_vector + c_position, acc0);
                simd::neon::store(out_vector + c_position + simd::neon::FP32_LANE_WIDTH, acc1);
            }
        }

        // ============================================================
        // fp32 GEMM: same M-outer/no-reuse problem as the bf16 kernel above,
        // same MR=4 fix applied. Accumulation order per output element is
        // unchanged (k ascending), so results stay bit-identical.
        // ============================================================

        inline void gemm_rm_rm_tm_fp32(
            float* __restrict__ matrix_c,
            const float* __restrict__ matrix_a,
            const float* __restrict__ matrix_b,
            std::size_t M,
            std::size_t K,
            std::size_t N,
            std::size_t a_col_cap,
            std::size_t b_tile_cols,
            bool accumulate_output) noexcept
        {
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            constexpr std::size_t MR = 4;
            const std::size_t m_main = (M / MR) * MR;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;

                for (std::size_t m = 0; m < m_main; m += MR)
                {
                    const float* a0 = matrix_a + (m + 0) * a_col_cap;
                    const float* a1 = matrix_a + (m + 1) * a_col_cap;
                    const float* a2 = matrix_a + (m + 2) * a_col_cap;
                    const float* a3 = matrix_a + (m + 3) * a_col_cap;

                    float* c0 = matrix_c + (m + 0) * N + c_position;
                    float* c1 = matrix_c + (m + 1) * N + c_position;
                    float* c2 = matrix_c + (m + 2) * N + c_position;
                    float* c3 = matrix_c + (m + 3) * N + c_position;

                    float32x4_t acc0_0, acc0_1, acc1_0, acc1_1, acc2_0, acc2_1, acc3_0, acc3_1;

                    if (accumulate_output)
                    {
                        acc0_0 = simd::neon::load(c0);
                        acc0_1 = simd::neon::load(c0 + simd::neon::FP32_LANE_WIDTH);
                        acc1_0 = simd::neon::load(c1);
                        acc1_1 = simd::neon::load(c1 + simd::neon::FP32_LANE_WIDTH);
                        acc2_0 = simd::neon::load(c2);
                        acc2_1 = simd::neon::load(c2 + simd::neon::FP32_LANE_WIDTH);
                        acc3_0 = simd::neon::load(c3);
                        acc3_1 = simd::neon::load(c3 + simd::neon::FP32_LANE_WIDTH);
                    }
                    else
                    {
                        acc0_0 = acc0_1 = acc1_0 = acc1_1 = simd::neon::zero();
                        acc2_0 = acc2_1 = acc3_0 = acc3_1 = simd::neon::zero();
                    }

                    for (std::size_t k = 0; k < K; ++k)
                    {
                        const std::size_t b_position = (k * b_tile_cols) + c_position;
                        const float32x4_t b0         = simd::neon::load(matrix_b + b_position);
                        const float32x4_t b1 =
                            simd::neon::load(matrix_b + b_position + simd::neon::FP32_LANE_WIDTH);

                        const float32x4_t av0 = vdupq_n_f32(a0[k]);
                        acc0_0                = simd::neon::mul_acc_f32(av0, b0, acc0_0);
                        acc0_1                = simd::neon::mul_acc_f32(av0, b1, acc0_1);

                        const float32x4_t av1 = vdupq_n_f32(a1[k]);
                        acc1_0                = simd::neon::mul_acc_f32(av1, b0, acc1_0);
                        acc1_1                = simd::neon::mul_acc_f32(av1, b1, acc1_1);

                        const float32x4_t av2 = vdupq_n_f32(a2[k]);
                        acc2_0                = simd::neon::mul_acc_f32(av2, b0, acc2_0);
                        acc2_1                = simd::neon::mul_acc_f32(av2, b1, acc2_1);

                        const float32x4_t av3 = vdupq_n_f32(a3[k]);
                        acc3_0                = simd::neon::mul_acc_f32(av3, b0, acc3_0);
                        acc3_1                = simd::neon::mul_acc_f32(av3, b1, acc3_1);
                    }

                    simd::neon::store(c0, acc0_0);
                    simd::neon::store(c0 + simd::neon::FP32_LANE_WIDTH, acc0_1);
                    simd::neon::store(c1, acc1_0);
                    simd::neon::store(c1 + simd::neon::FP32_LANE_WIDTH, acc1_1);
                    simd::neon::store(c2, acc2_0);
                    simd::neon::store(c2 + simd::neon::FP32_LANE_WIDTH, acc2_1);
                    simd::neon::store(c3, acc3_0);
                    simd::neon::store(c3 + simd::neon::FP32_LANE_WIDTH, acc3_1);
                }

                for (std::size_t m = m_main; m < M; ++m)
                {
                    const float* a_ptr = matrix_a + m * a_col_cap;
                    float* c_ptr       = matrix_c + m * N + c_position;

                    float32x4_t acc0 =
                        accumulate_output ? simd::neon::load(c_ptr) : simd::neon::zero();
                    float32x4_t acc1 = accumulate_output
                                           ? simd::neon::load(c_ptr + simd::neon::FP32_LANE_WIDTH)
                                           : simd::neon::zero();

                    for (std::size_t k = 0; k < K; ++k)
                    {
                        const float32x4_t a00        = vdupq_n_f32(a_ptr[k]);
                        const std::size_t b_position = (k * b_tile_cols) + c_position;
                        const float32x4_t b0         = simd::neon::load(matrix_b + b_position);
                        const float32x4_t b1 =
                            simd::neon::load(matrix_b + b_position + simd::neon::FP32_LANE_WIDTH);

                        acc0 = simd::neon::mul_acc_f32(a00, b0, acc0);
                        acc1 = simd::neon::mul_acc_f32(a00, b1, acc1);
                    }

                    simd::neon::store(c_ptr, acc0);
                    simd::neon::store(c_ptr + simd::neon::FP32_LANE_WIDTH, acc1);
                }
            }
        }

        inline void gemm_rm_rm_tm_fp32_bias(
            float* __restrict__ matrix_c,
            const float* __restrict__ matrix_a,
            const float* __restrict__ matrix_b,
            const float* __restrict__ bias,
            std::size_t M,
            std::size_t K,
            std::size_t N,
            std::size_t a_col_cap,
            std::size_t b_tile_cols,
            bool accumulate_output) noexcept
        {
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            constexpr std::size_t MR = 4;
            const std::size_t m_main = (M / MR) * MR;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;
                const auto bias0             = simd::neon::load(bias + c_position);
                const auto bias1 =
                    simd::neon::load(bias + c_position + simd::neon::FP32_LANE_WIDTH);

                for (std::size_t m = 0; m < m_main; m += MR)
                {
                    const float* a0 = matrix_a + (m + 0) * a_col_cap;
                    const float* a1 = matrix_a + (m + 1) * a_col_cap;
                    const float* a2 = matrix_a + (m + 2) * a_col_cap;
                    const float* a3 = matrix_a + (m + 3) * a_col_cap;

                    float* c0 = matrix_c + (m + 0) * N + c_position;
                    float* c1 = matrix_c + (m + 1) * N + c_position;
                    float* c2 = matrix_c + (m + 2) * N + c_position;
                    float* c3 = matrix_c + (m + 3) * N + c_position;

                    float32x4_t acc0_0, acc0_1, acc1_0, acc1_1, acc2_0, acc2_1, acc3_0, acc3_1;

                    if (accumulate_output)
                    {
                        acc0_0 = simd::neon::load(c0);
                        acc0_1 = simd::neon::load(c0 + simd::neon::FP32_LANE_WIDTH);
                        acc1_0 = simd::neon::load(c1);
                        acc1_1 = simd::neon::load(c1 + simd::neon::FP32_LANE_WIDTH);
                        acc2_0 = simd::neon::load(c2);
                        acc2_1 = simd::neon::load(c2 + simd::neon::FP32_LANE_WIDTH);
                        acc3_0 = simd::neon::load(c3);
                        acc3_1 = simd::neon::load(c3 + simd::neon::FP32_LANE_WIDTH);
                    }
                    else
                    {
                        acc0_0 = acc1_0 = acc2_0 = acc3_0 = bias0;
                        acc0_1 = acc1_1 = acc2_1 = acc3_1 = bias1;
                    }

                    for (std::size_t k = 0; k < K; ++k)
                    {
                        const std::size_t b_position = (k * b_tile_cols) + c_position;
                        const float32x4_t b0         = simd::neon::load(matrix_b + b_position);
                        const float32x4_t b1 =
                            simd::neon::load(matrix_b + b_position + simd::neon::FP32_LANE_WIDTH);

                        const float32x4_t av0 = vdupq_n_f32(a0[k]);
                        acc0_0                = simd::neon::mul_acc_f32(av0, b0, acc0_0);
                        acc0_1                = simd::neon::mul_acc_f32(av0, b1, acc0_1);

                        const float32x4_t av1 = vdupq_n_f32(a1[k]);
                        acc1_0                = simd::neon::mul_acc_f32(av1, b0, acc1_0);
                        acc1_1                = simd::neon::mul_acc_f32(av1, b1, acc1_1);

                        const float32x4_t av2 = vdupq_n_f32(a2[k]);
                        acc2_0                = simd::neon::mul_acc_f32(av2, b0, acc2_0);
                        acc2_1                = simd::neon::mul_acc_f32(av2, b1, acc2_1);

                        const float32x4_t av3 = vdupq_n_f32(a3[k]);
                        acc3_0                = simd::neon::mul_acc_f32(av3, b0, acc3_0);
                        acc3_1                = simd::neon::mul_acc_f32(av3, b1, acc3_1);
                    }

                    simd::neon::store(c0, acc0_0);
                    simd::neon::store(c0 + simd::neon::FP32_LANE_WIDTH, acc0_1);
                    simd::neon::store(c1, acc1_0);
                    simd::neon::store(c1 + simd::neon::FP32_LANE_WIDTH, acc1_1);
                    simd::neon::store(c2, acc2_0);
                    simd::neon::store(c2 + simd::neon::FP32_LANE_WIDTH, acc2_1);
                    simd::neon::store(c3, acc3_0);
                    simd::neon::store(c3 + simd::neon::FP32_LANE_WIDTH, acc3_1);
                }

                for (std::size_t m = m_main; m < M; ++m)
                {
                    const float* a_ptr = matrix_a + m * a_col_cap;
                    float* c_ptr       = matrix_c + m * N + c_position;

                    float32x4_t acc0 = accumulate_output ? simd::neon::load(c_ptr) : bias0;
                    float32x4_t acc1 = accumulate_output
                                           ? simd::neon::load(c_ptr + simd::neon::FP32_LANE_WIDTH)
                                           : bias1;

                    for (std::size_t k = 0; k < K; ++k)
                    {
                        const float32x4_t a00        = vdupq_n_f32(a_ptr[k]);
                        const std::size_t b_position = (k * b_tile_cols) + c_position;
                        const float32x4_t b0         = simd::neon::load(matrix_b + b_position);
                        const float32x4_t b1 =
                            simd::neon::load(matrix_b + b_position + simd::neon::FP32_LANE_WIDTH);

                        acc0 = simd::neon::mul_acc_f32(a00, b0, acc0);
                        acc1 = simd::neon::mul_acc_f32(a00, b1, acc1);
                    }

                    simd::neon::store(c_ptr, acc0);
                    simd::neon::store(c_ptr + simd::neon::FP32_LANE_WIDTH, acc1);
                }
            }
        }

        // ============================================================
        // GEMV fp32: M == 1 implicitly, no blocking needed. Unchanged.
        // ============================================================

        inline void gemv_rm_rm_fp32(
            float* __restrict__ out_vector,
            const float* __restrict__ vector_a,
            const float* __restrict__ matrix_b,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;
                float32x4_t acc0;
                float32x4_t acc1;

                if (accumulate_output)
                {
                    acc0 = simd::neon::load(out_vector + c_position);
                    acc1 = simd::neon::load(out_vector + c_position + simd::neon::FP32_LANE_WIDTH);
                }
                else
                {
                    acc0 = simd::neon::zero();
                    acc1 = simd::neon::zero();
                }

                for (std::size_t k = 0; k < b_tile_rows; ++k)
                {
                    const float32x4_t a00        = vdupq_n_f32(vector_a[k]);
                    const std::size_t b_position = (k * b_tile_cols) + c_position;
                    const float32x4_t b0         = simd::neon::load(matrix_b + b_position);
                    const float32x4_t b1 =
                        simd::neon::load(matrix_b + b_position + simd::neon::FP32_LANE_WIDTH);

                    acc0 = simd::neon::mul_acc_f32(a00, b0, acc0);
                    acc1 = simd::neon::mul_acc_f32(a00, b1, acc1);
                }

                simd::neon::store(out_vector + c_position, acc0);
                simd::neon::store(out_vector + c_position + simd::neon::FP32_LANE_WIDTH, acc1);
            }
        }

        inline void gemv_rm_rm_fp32_bias(
            float* __restrict__ out_vector,
            const float* __restrict__ vector_a,
            const float* __restrict__ matrix_b,
            const float* __restrict__ bias,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::neon::FP32_LANE_WIDTH;

            for (std::size_t n = 0; n < NUM_COL_VECS; n += 2)
            {
                const std::size_t c_position = n * simd::neon::FP32_LANE_WIDTH;
                float32x4_t acc0;
                float32x4_t acc1;

                if (accumulate_output)
                {
                    acc0 = simd::neon::load(out_vector + c_position);
                    acc1 = simd::neon::load(out_vector + c_position + simd::neon::FP32_LANE_WIDTH);
                }
                else
                {
                    acc0 = simd::neon::load(bias + c_position);
                    acc1 = simd::neon::load(bias + c_position + simd::neon::FP32_LANE_WIDTH);
                }

                for (std::size_t k = 0; k < b_tile_rows; ++k)
                {
                    const float32x4_t a00        = vdupq_n_f32(vector_a[k]);
                    const std::size_t b_position = (k * b_tile_cols) + c_position;
                    const float32x4_t b0         = simd::neon::load(matrix_b + b_position);
                    const float32x4_t b1 =
                        simd::neon::load(matrix_b + b_position + simd::neon::FP32_LANE_WIDTH);

                    acc0 = simd::neon::mul_acc_f32(a00, b0, acc0);
                    acc1 = simd::neon::mul_acc_f32(a00, b1, acc1);
                }

                simd::neon::store(out_vector + c_position, acc0);
                simd::neon::store(out_vector + c_position + simd::neon::FP32_LANE_WIDTH, acc1);
            }
        }


        // =====================================================================
        //  int8 GEMM / GEMV (NEON)
        // =====================================================================
        //
        //  NEON counterpart of gemm_kernels::arm_sve::gemm_i8_sve. Same contract:
        //  out[i][j] = sum_k a[i][k] * b[k][j] accumulated in int32, exact, with B
        //  logically row-major (kernel::pack_b does not reorder for this backend).
        //
        //  Vectorised across N with the A element broadcast, four rows per pass so
        //  each B load is reused. Unlike SVE there is no widening load, so four
        //  int8 are read as one 32-bit word and sign-extended in two steps.

        /// Load 4 int8 and sign-extend to int32 lanes. Reads exactly 4 bytes, so it
        /// is safe at the end of a row where a wider vld1_s8 would over-read.
        inline auto load4_i8_s32(const std::int8_t* ptr) -> int32x4_t
        {
            std::int32_t packed{};
            std::memcpy(&packed, ptr, sizeof(packed));
            const int8x8_t as_i8   = vreinterpret_s8_s32(vdup_n_s32(packed));
            const int16x8_t as_i16 = vmovl_s8(as_i8);
            return vmovl_s16(vget_low_s16(as_i16));
        }

        inline void gemm_i8_neon_row1(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t b_col_cap,
            bool accumulate)
        {
            constexpr std::size_t kLanes = 4;

            std::size_t j = 0;
            for (; j + kLanes <= n_cols; j += kLanes)
            {
                int32x4_t acc = vdupq_n_s32(0);
                for (std::size_t k = 0; k < k_cols; ++k)
                {
                    const int32x4_t bv = load4_i8_s32(&b[(k * b_col_cap) + j]);
                    acc = vmlaq_n_s32(acc, bv, static_cast<std::int32_t>(a[k]));
                }
                if (accumulate) { acc = vaddq_s32(acc, vld1q_s32(&out[j])); }
                vst1q_s32(&out[j], acc);
            }

            // Column tail.
            for (; j < n_cols; ++j)
            {
                std::int32_t acc = accumulate ? out[j] : 0;
                for (std::size_t k = 0; k < k_cols; ++k)
                {
                    acc += static_cast<std::int32_t>(a[k]) *
                           static_cast<std::int32_t>(b[(k * b_col_cap) + j]);
                }
                out[j] = acc;
            }
        }

        inline void gemm_i8_neon_rows4(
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
            constexpr std::size_t kLanes = 4;

            const std::int8_t* a0 = a;
            const std::int8_t* a1 = a + a_col_cap;
            const std::int8_t* a2 = a + (2 * a_col_cap);
            const std::int8_t* a3 = a + (3 * a_col_cap);

            std::int32_t* o0 = out;
            std::int32_t* o1 = out + out_col_cap;
            std::int32_t* o2 = out + (2 * out_col_cap);
            std::int32_t* o3 = out + (3 * out_col_cap);

            std::size_t j = 0;
            for (; j + kLanes <= n_cols; j += kLanes)
            {
                int32x4_t acc0 = vdupq_n_s32(0);
                int32x4_t acc1 = vdupq_n_s32(0);
                int32x4_t acc2 = vdupq_n_s32(0);
                int32x4_t acc3 = vdupq_n_s32(0);

                for (std::size_t k = 0; k < k_cols; ++k)
                {
                    const int32x4_t bv = load4_i8_s32(&b[(k * b_col_cap) + j]);
                    acc0 = vmlaq_n_s32(acc0, bv, static_cast<std::int32_t>(a0[k]));
                    acc1 = vmlaq_n_s32(acc1, bv, static_cast<std::int32_t>(a1[k]));
                    acc2 = vmlaq_n_s32(acc2, bv, static_cast<std::int32_t>(a2[k]));
                    acc3 = vmlaq_n_s32(acc3, bv, static_cast<std::int32_t>(a3[k]));
                }

                if (accumulate)
                {
                    acc0 = vaddq_s32(acc0, vld1q_s32(&o0[j]));
                    acc1 = vaddq_s32(acc1, vld1q_s32(&o1[j]));
                    acc2 = vaddq_s32(acc2, vld1q_s32(&o2[j]));
                    acc3 = vaddq_s32(acc3, vld1q_s32(&o3[j]));
                }
                vst1q_s32(&o0[j], acc0);
                vst1q_s32(&o1[j], acc1);
                vst1q_s32(&o2[j], acc2);
                vst1q_s32(&o3[j], acc3);
            }

            for (; j < n_cols; ++j)
            {
                std::int32_t s0 = accumulate ? o0[j] : 0;
                std::int32_t s1 = accumulate ? o1[j] : 0;
                std::int32_t s2 = accumulate ? o2[j] : 0;
                std::int32_t s3 = accumulate ? o3[j] : 0;
                for (std::size_t k = 0; k < k_cols; ++k)
                {
                    const auto bv = static_cast<std::int32_t>(b[(k * b_col_cap) + j]);
                    s0 += static_cast<std::int32_t>(a0[k]) * bv;
                    s1 += static_cast<std::int32_t>(a1[k]) * bv;
                    s2 += static_cast<std::int32_t>(a2[k]) * bv;
                    s3 += static_cast<std::int32_t>(a3[k]) * bv;
                }
                o0[j] = s0;
                o1[j] = s1;
                o2[j] = s2;
                o3[j] = s3;
            }
        }

        inline void gemm_i8_neon(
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
                gemm_i8_neon_rows4(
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
                gemm_i8_neon_row1(
                    out + (i * out_col_cap),
                    a + (i * a_col_cap),
                    b,
                    k_cols,
                    n_cols,
                    b_col_cap,
                    accumulate);
            }
        }

        inline void gemv_i8_neon(
            std::int32_t* out,
            const std::int8_t* a,
            const std::int8_t* b,
            std::size_t k_cols,
            std::size_t n_cols,
            std::size_t b_col_cap,
            bool accumulate)
        {
            gemm_i8_neon_row1(out, a, b, k_cols, n_cols, b_col_cap, accumulate);
        }

    } // namespace neon
} // namespace simd