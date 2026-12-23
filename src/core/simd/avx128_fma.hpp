#pragma once

#include "core/simd/avx128_ops.hpp"
#include <cstddef>
#include <print>

namespace simd {
    namespace avx128 {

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
            const std::size_t NUM_COL_VECS = b_tile_cols / avx128::FP32_LANE_WIDTH;

            for (int m = 0; m < M; m++)
            {
                const auto* a_ptr = matrix_a + (m * a_col_cap);
                      auto* c_ptr = matrix_c + (m * N);

                for (int n = 0; n < NUM_COL_VECS; n++)
                {
                    const auto c_position = n * avx128::FP32_LANE_WIDTH;
                    __m128 acc;
                    if (accumulate_output) { acc = avx128::load(c_ptr + c_position); }
                    else                   { acc = avx128::zero(); }

                    for (int k = 0; k < K; ++k)
                    {
                        const __m128 a00      = avx128::broadcast(a_ptr, k);
                        const auto b_position = (k * b_tile_cols) + c_position;
                        const __m128 b0       = avx128::load(matrix_b + b_position);
                        acc                   = avx128::mul_acc_f32(a00, b0, acc);
                    }
                    avx128::store(c_ptr + c_position, acc);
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
            bool accumulate) noexcept
        {
            const std::size_t NUM_COL_VECS = b_tile_cols / avx128::FP32_LANE_WIDTH;

            for (int m = 0; m < M; m++)
            {
                const float* a_ptr = matrix_a + (m * a_col_cap);
                      float* c_ptr = matrix_c + (m * N);

                for (int n = 0; n < NUM_COL_VECS; n++)
                {
                    const auto c_position = n * avx128::FP32_LANE_WIDTH;
                    __m128 acc;
                    if (accumulate) { acc = avx128::load(c_ptr + c_position); }
                    else            { acc = avx128::load(bias + c_position); }

                    for (int k = 0; k < K; ++k)
                    {
                        const __m128 a00      = avx128::broadcast(a_ptr, k);
                        const auto b_position = (k * b_tile_cols) + c_position;
                        const __m128 b0       = avx128::load(matrix_b + b_position);
                        acc                   = avx128::mul_acc_f32(a00, b0, acc);
                    }
                    avx128::store(c_ptr + c_position, acc);
                }
            }
        }

        inline void gemv_rm_rm_fp32(
            float* __restrict__ out_vector,
            const float* __restrict__ vector_a,
            const float* __restrict__ matrix_b,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            const std::size_t NUM_COL_VECS = b_tile_cols / avx128::FP32_LANE_WIDTH;

            for (int n = 0; n < NUM_COL_VECS; n += 2)
            {
                const auto c_position = n * avx128::FP32_LANE_WIDTH;
                __m128 acc[2];
                if (accumulate_output)
                {
                    acc[0] = avx128::load(out_vector + c_position);
                    acc[1] = avx128::load(out_vector + c_position + avx128::FP32_LANE_WIDTH);
                }
                else
                {
                    acc[0] = avx128::zero();
                    acc[1] = avx128::zero();
                }

                for (int k = 0; k < b_tile_rows; ++k)
                {
                    const __m128 a00      = avx128::broadcast(vector_a, k);
                    const auto b_position = (k * b_tile_cols) + c_position;
                    const __m128 b0       = avx128::load(matrix_b + b_position);
                    const __m128 b1       = avx128::load(matrix_b + b_position + avx128::FP32_LANE_WIDTH);
                    acc[0] = avx128::mul_acc_f32(a00, b0, acc[0]);
                    acc[1] = avx128::mul_acc_f32(a00, b1, acc[1]);
                }
                avx128::store(out_vector + c_position, acc[0]);
                avx128::store(out_vector + c_position + avx128::FP32_LANE_WIDTH, acc[1]);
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
            const std::size_t NUM_COL_VECS = b_tile_cols / avx128::FP32_LANE_WIDTH;

            for (int n = 0; n < NUM_COL_VECS; n += 2)
            {
                const auto c_position = n * avx128::FP32_LANE_WIDTH;
                __m128 acc[2];
                if (accumulate_output)
                {
                    acc[0] = avx128::load(out_vector + c_position);
                    acc[1] = avx128::load(out_vector + c_position + avx128::FP32_LANE_WIDTH);
                }
                else
                {
                    acc[0] = avx128::load(bias + c_position);
                    acc[1] = avx128::load(bias + c_position + avx128::FP32_LANE_WIDTH);
                }

                for (int k = 0; k < b_tile_rows; ++k)
                {
                    const __m128 a00      = avx128::broadcast(vector_a, k);
                    const auto b_position = (k * b_tile_cols) + c_position;
                    const __m128 b0       = avx128::load(matrix_b + b_position);
                    const __m128 b1       = avx128::load(matrix_b + b_position + avx128::FP32_LANE_WIDTH);
                    acc[0] = avx128::mul_acc_f32(a00, b0, acc[0]);
                    acc[1] = avx128::mul_acc_f32(a00, b1, acc[1]);
                }
                avx128::store(out_vector + c_position, acc[0]);
                avx128::store(out_vector + c_position + avx128::FP32_LANE_WIDTH, acc[1]);
            }
        }

    } // namespace avx128
} // namespace simd