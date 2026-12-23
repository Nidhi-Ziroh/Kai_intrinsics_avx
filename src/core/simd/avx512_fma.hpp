#pragma once

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && defined(__AVX512F__)

    #include "core/simd/avx512_ops.hpp"
    #include <cmath>
    #include <cstddef>
    #include <cstdint>
    #include <cstring>
    #include <immintrin.h>
    #include <print>
    #include <utility>
namespace simd {
    namespace avx512 {
        namespace detail {
            // NV column-vector stripe of a bf16 GEMV over k-pair-major packed B:
            // NV independent accumulator chains (VDPBF16PS is latency-bound with
            // fewer), one A-pair broadcast per k shared by all NV columns.
            // init: nullptr => start from zero; out => accumulate; bias => bias.
            template <int NV>
            inline __attribute__((always_inline)) void gemv_pack_stripe(
                float* __restrict__ out,
                const __bf16* __restrict__ vector_a,
                const __bf16* __restrict__ b_stripe,
                std::size_t k_pairs,
                std::size_t b_row_pitch,
                const float* __restrict__ init)
            {
                __m512 acc[NV];
                for (int j = 0; j < NV; ++j)
                {
                    acc[j] = init != nullptr ? simd::avx512::load(init + j * FP32_LANE_WIDTH)
                                             : _mm512_setzero_ps();
                }
                for (std::size_t k = 0; k < k_pairs; ++k)
                {
                    const __m512bh a00 = simd::avx512::broadcast_bf16_pair(vector_a, k * 2);
                    for (int j = 0; j < NV; ++j)
                    {
                        acc[j] = simd::avx512::dpbf16(
                            acc[j],
                            a00,
                            simd::avx512::load_bf16(
                                b_stripe + (k * b_row_pitch) + (j * BF16_LANE_WIDTH)));
                    }
                }
                for (int j = 0; j < NV; ++j)
                {
                    simd::avx512::store(out + j * FP32_LANE_WIDTH, acc[j]);
                }
            }

            // init_base semantics per gemv_pack_stripe; out/init offsets advance
            // together as the stripes walk the columns.
            inline void gemv_rm_rm_pack_impl(
                float* __restrict__ out_vector,
                const __bf16* __restrict__ vector_a,
                const __bf16* __restrict__ matrix_b,
                std::size_t b_tile_rows,
                std::size_t b_tile_cols,
                const float* __restrict__ init_base)
            {
                const std::size_t k_pairs      = b_tile_rows / 2;
                const std::size_t num_col_vecs = b_tile_cols / FP32_LANE_WIDTH;
                const std::size_t b_row_pitch  = 2 * b_tile_cols;

                std::size_t n = 0;
                for (; n + 8 <= num_col_vecs; n += 8)
                {
                    gemv_pack_stripe<8>(
                        out_vector + (n * FP32_LANE_WIDTH),
                        vector_a,
                        matrix_b + (n * BF16_LANE_WIDTH),
                        k_pairs,
                        b_row_pitch,
                        init_base != nullptr ? init_base + (n * FP32_LANE_WIDTH) : nullptr);
                }
                for (; n + 2 <= num_col_vecs; n += 2)
                {
                    gemv_pack_stripe<2>(
                        out_vector + (n * FP32_LANE_WIDTH),
                        vector_a,
                        matrix_b + (n * BF16_LANE_WIDTH),
                        k_pairs,
                        b_row_pitch,
                        init_base != nullptr ? init_base + (n * FP32_LANE_WIDTH) : nullptr);
                }
                for (; n < num_col_vecs; ++n)
                {
                    gemv_pack_stripe<1>(
                        out_vector + (n * FP32_LANE_WIDTH),
                        vector_a,
                        matrix_b + (n * BF16_LANE_WIDTH),
                        k_pairs,
                        b_row_pitch,
                        init_base != nullptr ? init_base + (n * FP32_LANE_WIDTH) : nullptr);
                }
            }
        } // namespace detail

        inline void gemv_rm_rm_pack(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output);

        inline void gemv_rm_rm_pack_bias(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            const float* __restrict__ bias,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output);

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
            if ((b_tile_rows % 2) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
            }
            if (M == 1)
            {
                // Single-row GEMM is a GEMV; the striped kernel amortizes the
                // A broadcasts and runs enough chains to hide dpbf16 latency.
                gemv_rm_rm_pack(
                    matrix_c,
                    matrix_a,
                    matrix_b,
                    b_tile_rows,
                    b_tile_cols,
                    accumulate_output);
                return;
            }
            const std::size_t K_PAIRS      = b_tile_rows / 2; // Broadcasts a pair
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::avx512::FP32_LANE_WIDTH;
            for (int m = 0; m < M; m++)
            {
                auto* a_ptr = matrix_a + (m * K);
                auto* c_ptr = matrix_c + (m * N);
                for (int n = 0; n < NUM_COL_VECS; n++)
                {
                    auto c_position = (n * simd::avx512::FP32_LANE_WIDTH);
                    __m512 acc;
                    if (accumulate_output) { acc = simd::avx512::load(c_ptr + c_position); }
                    else
                    {
                        acc = _mm512_setzero_ps();
                    }

                    for (int k = 0; k < K_PAIRS; ++k)
                    {
                        auto a_position    = (k * 2);
                        const __m512bh a00 = simd::avx512::broadcast_bf16_pair(a_ptr, a_position);

                        auto b_position =
                            (2 * k * b_tile_cols) + (n * simd::avx512::BF16_LANE_WIDTH);
                        const __m512bh b0 = simd::avx512::load_bf16(matrix_b + b_position);

                        acc = simd::avx512::dpbf16(acc, a00, b0);
                    }
                    simd::avx512::store(c_ptr + c_position, acc);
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
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            if ((b_tile_rows % 2) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
            }
            if (M == 1)
            {
                gemv_rm_rm_pack_bias(
                    matrix_c,
                    matrix_a,
                    matrix_b,
                    bias,
                    b_tile_rows,
                    b_tile_cols,
                    accumulate_output);
                return;
            }
            const std::size_t K_PAIRS      = b_tile_rows / 2; // Broadcasts a pair
            const std::size_t NUM_COL_VECS = b_tile_cols / simd::avx512::FP32_LANE_WIDTH;
            for (int m = 0; m < M; m++)
            {
                auto* a_ptr = matrix_a + (m * K);
                auto* c_ptr = matrix_c + (m * b_tile_cols);
                for (int n = 0; n < NUM_COL_VECS; n++)
                {
                    auto c_position = (n * simd::avx512::FP32_LANE_WIDTH);
                    __m512 acc;

                    if (accumulate_output) { acc = simd::avx512::load(c_ptr + c_position); }
                    else
                    {
                        acc = simd::avx512::load(bias + c_position);
                    }

                    for (int k = 0; k < K_PAIRS; ++k)
                    {
                        auto a_position    = (k * 2);
                        const __m512bh a00 = simd::avx512::broadcast_bf16_pair(a_ptr, a_position);
                        auto b_position =
                            (2 * k * b_tile_cols) + (n * simd::avx512::BF16_LANE_WIDTH);
                        const __m512bh b0 = simd::avx512::load_bf16(matrix_b + b_position);
                        acc               = simd::avx512::dpbf16(acc, a00, b0);
                    }
                    simd::avx512::store(c_ptr + c_position, acc);
                }
            }
        }

        inline void gemv_rm_rm_pack(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            if ((b_tile_rows % 2) != 0 || (b_tile_cols % simd::avx512::FP32_LANE_WIDTH != 0))
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
            }
            detail::gemv_rm_rm_pack_impl(
                out_vector,
                vector_a,
                matrix_b,
                b_tile_rows,
                b_tile_cols,
                accumulate_output ? out_vector : nullptr);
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
            if ((b_tile_rows % 2) != 0 || (b_tile_cols % simd::avx512::FP32_LANE_WIDTH != 0))
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
            }
            detail::gemv_rm_rm_pack_impl(
                out_vector,
                vector_a,
                matrix_b,
                b_tile_rows,
                b_tile_cols,
                accumulate_output ? out_vector : bias);
        }

    #ifdef __AVX512VNNI__

        // ============================================================
        //  int8 x int8 -> int32 over the K-quad interleaved layout
        //  (tiled::matrix::interleave_row_quad): quad block q holds
        //  source rows 4q..4q+3 four-wise interleaved across the tile
        //  width, so one 64-byte load covers 16 output columns.
        //
        //  vpdpbusd is unsigned x signed, so A is biased by +128
        //  (a ^ 0x80) and the surplus 128 * colsum(B) is subtracted;
        //  colsum(B) accumulates in the same K loop from a second
        //  dpbusd against all-ones and, being independent of A, is
        //  cached across A rows. Zero-padded K tiles cancel exactly,
        //  so results are bit-exact signed x signed.
        // ============================================================
        inline void gemm_rm_rm_pack(
            std::int32_t* __restrict__ matrix_c,
            const std::int8_t* __restrict__ matrix_a,
            const std::int8_t* __restrict__ matrix_b,
            std::size_t M,
            std::size_t K,
            std::size_t N,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            if ((b_tile_rows % 4) != 0 || (b_tile_cols % 16) != 0)
            {
                std::println("Error: Tile size of weights matrix is incorrect!");
            }
            const std::size_t K_QUADS      = b_tile_rows / 4;
            const std::size_t NUM_COL_VECS = b_tile_cols / 16;
            const __m512i ones             = _mm512_set1_epi8(1);

            // colsum(B) cache, filled on the first A row; wider outputs than
            // the cache fall back to recomputing per row.
            constexpr std::size_t MAX_COMP_VECS = 256;
            alignas(64) std::int32_t comp_buf[MAX_COMP_VECS * 16];
            const bool comp_cacheable = NUM_COL_VECS <= MAX_COMP_VECS && M > 1;

            auto a_quad_biased = [](const std::int8_t* a_row, std::size_t quad) -> __m512i
            {
                std::uint32_t a_quad;
                std::memcpy(&a_quad, a_row + (4 * quad), 4);
                return _mm512_set1_epi32(static_cast<int>(a_quad ^ 0x80808080U));
            };

            for (std::size_t m = 0; m < M; ++m)
            {
                const std::int8_t* a_row = matrix_a + (m * K);
                std::int32_t* c_row      = matrix_c + (m * N);
                const bool build_comp    = (m == 0) || !comp_cacheable;

                for (std::size_t n = 0; n < NUM_COL_VECS; ++n)
                {
                    const std::int8_t* b_col = matrix_b + (n * 64);
                    // Split K over even/odd quads: two (or four, while the
                    // colsum builds) independent dpbusd chains per column
                    // group to cover the instruction latency.
                    __m512i acc_lo = accumulate_output ? _mm512_loadu_si512(c_row + (n * 16))
                                                       : _mm512_setzero_si512();
                    __m512i acc_hi = _mm512_setzero_si512();
                    __m512i comp_lo;
                    __m512i comp_hi;

                    if (build_comp)
                    {
                        comp_lo       = _mm512_setzero_si512();
                        comp_hi       = _mm512_setzero_si512();
                        std::size_t q = 0;
                        for (; q + 1 < K_QUADS; q += 2)
                        {
                            const __m512i b_vec_0 =
                                _mm512_loadu_si512(b_col + (4 * q * b_tile_cols));
                            const __m512i b_vec_1 =
                                _mm512_loadu_si512(b_col + (4 * (q + 1) * b_tile_cols));
                            acc_lo = _mm512_dpbusd_epi32(acc_lo, a_quad_biased(a_row, q), b_vec_0);
                            acc_hi =
                                _mm512_dpbusd_epi32(acc_hi, a_quad_biased(a_row, q + 1), b_vec_1);
                            comp_lo = _mm512_dpbusd_epi32(comp_lo, ones, b_vec_0);
                            comp_hi = _mm512_dpbusd_epi32(comp_hi, ones, b_vec_1);
                        }
                        if (q < K_QUADS)
                        {
                            const __m512i b_vec = _mm512_loadu_si512(b_col + (4 * q * b_tile_cols));
                            acc_lo  = _mm512_dpbusd_epi32(acc_lo, a_quad_biased(a_row, q), b_vec);
                            comp_lo = _mm512_dpbusd_epi32(comp_lo, ones, b_vec);
                        }
                        comp_lo = _mm512_add_epi32(comp_lo, comp_hi);
                        if (comp_cacheable) { _mm512_store_si512(comp_buf + (n * 16), comp_lo); }
                    }
                    else
                    {
                        comp_lo       = _mm512_load_si512(comp_buf + (n * 16));
                        std::size_t q = 0;
                        for (; q + 1 < K_QUADS; q += 2)
                        {
                            acc_lo = _mm512_dpbusd_epi32(
                                acc_lo,
                                a_quad_biased(a_row, q),
                                _mm512_loadu_si512(b_col + (4 * q * b_tile_cols)));
                            acc_hi = _mm512_dpbusd_epi32(
                                acc_hi,
                                a_quad_biased(a_row, q + 1),
                                _mm512_loadu_si512(b_col + (4 * (q + 1) * b_tile_cols)));
                        }
                        if (q < K_QUADS)
                        {
                            acc_lo = _mm512_dpbusd_epi32(
                                acc_lo,
                                a_quad_biased(a_row, q),
                                _mm512_loadu_si512(b_col + (4 * q * b_tile_cols)));
                        }
                    }

                    const __m512i acc = _mm512_add_epi32(acc_lo, acc_hi);
                    _mm512_storeu_si512(
                        c_row + (n * 16),
                        _mm512_sub_epi32(acc, _mm512_slli_epi32(comp_lo, 7)));
                }
            }
        }

        inline void gemv_rm_rm_pack(
            std::int32_t* __restrict__ out_vector,
            const std::int8_t* __restrict__ vector_a,
            const std::int8_t* __restrict__ matrix_b,
            std::size_t b_tile_rows,
            std::size_t b_tile_cols,
            bool accumulate_output)
        {
            gemm_rm_rm_pack(
                out_vector,
                vector_a,
                matrix_b,
                1,
                b_tile_rows,
                b_tile_cols,
                b_tile_rows,
                b_tile_cols,
                accumulate_output);
        }

    #endif // __AVX512VNNI__

       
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
    const std::size_t NUM_COL_VECS = b_tile_cols / simd::avx512::FP32_LANE_WIDTH;

    for (int m = 0; m < M; m++)
    {
        const auto* a_ptr = matrix_a + (m * a_col_cap);  
              auto* c_ptr = matrix_c + (m * N);  

        for (int n = 0; n < NUM_COL_VECS; n++)
        {
            const auto c_position = n * simd::avx512::FP32_LANE_WIDTH;
            __m512 acc;
            if (accumulate_output) { acc = simd::avx512::load(c_ptr + c_position); }
            else                   { acc = simd::avx512::zero(); }

            for (int k = 0; k < K; ++k)  
            {
                
                const __m512 a00 = simd::avx512::broadcast_fp32(a_ptr, k);
                const auto b_position = (k * b_tile_cols) + c_position;
                const __m512 b0 = simd::avx512::load(matrix_b + b_position);

                acc = simd::avx512::mul_acc_f32(a00, b0, acc);
            }
            simd::avx512::store(c_ptr + c_position, acc);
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
    const std::size_t NUM_COL_VECS = b_tile_cols / simd::avx512::FP32_LANE_WIDTH;

    for (int m = 0; m < M; m++)
    {
        const float* a_ptr = matrix_a + (m * a_col_cap);
              float* c_ptr = matrix_c + (m * N);

        for (int n = 0; n < NUM_COL_VECS; n++)
        {
            const auto c_position = n * simd::avx512::FP32_LANE_WIDTH;
            __m512 acc;
            if (accumulate) { acc = simd::avx512::load(c_ptr + c_position); }
            else            { acc = simd::avx512::load(bias + c_position); }

          
            for (int k = 0; k < K; ++k)
            {
               
                const __m512 a00      = simd::avx512::broadcast_fp32(a_ptr, k);
                const auto b_position = (k * b_tile_cols) + c_position;
                const __m512 b0       = simd::avx512::load(matrix_b + b_position);
                acc                   = simd::avx512::mul_acc_f32(a00, b0, acc);
            }
            simd::avx512::store(c_ptr + c_position, acc);
        }
    }
}


        inline void gemm_bf16_kernel_shim(
                float* __restrict__ out,
                const __bf16* __restrict__ a,
                const __bf16* __restrict__ b,
                std::size_t m_rows,
                std::size_t k_cols,
                std::size_t n_cols,
                std::size_t a_col_cap,
                std::size_t b_col_cap,
                bool accumulate)
            {
                const std::size_t K_PAIRS      = a_col_cap / 2;
                const std::size_t NUM_COL_VECS = b_col_cap / simd::avx512::FP32_LANE_WIDTH;
                for (int m = 0; m < m_rows; m++)
                {
                    auto* a_ptr = a + (m * a_col_cap);
                    auto* c_ptr = out + (m * n_cols); 
                    for (int n = 0; n < NUM_COL_VECS; n++)
                    {
                        auto c_position = (n * simd::avx512::FP32_LANE_WIDTH);
                        __m512 acc;
                        if (!accumulate)
                        {
                            acc = simd::avx512::zero();
                        }
                        else
                        {
                            acc = simd::avx512::load(c_ptr + c_position);
                        }
                        for (int k = 0; k < K_PAIRS; ++k)
                        {
                            auto a_position    = (k * 2);
                            const __m512bh a00 = simd::avx512::broadcast_bf16_pair(a_ptr, a_position);

                            auto b_position =
                                (2 * k * b_col_cap) + (n * simd::avx512::BF16_LANE_WIDTH);
                            const __m512bh b0 = simd::avx512::load_bf16(b + b_position);

                            acc = simd::avx512::dpbf16_shim(acc, a00, b0);
                        }
                        simd::avx512::store(c_ptr + c_position, acc);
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
    const std::size_t NUM_COL_VECS = b_tile_cols / simd::avx512::FP32_LANE_WIDTH;

    for (int n = 0; n < NUM_COL_VECS; n += 2)
    {
        const auto c_position = n * simd::avx512::FP32_LANE_WIDTH;
        __m512 acc[2];
        if (accumulate_output)
        {
            acc[0] = simd::avx512::load(out_vector + c_position);
            acc[1] = simd::avx512::load(out_vector + c_position + simd::avx512::FP32_LANE_WIDTH);
        }
        else
        {
            acc[0] = simd::avx512::zero();
            acc[1] = simd::avx512::zero();
        }

        for (int k = 0; k < b_tile_rows; ++k)
        {
            const __m512 a00      = simd::avx512::broadcast_fp32(vector_a, k);
            const auto b_position = (k * b_tile_cols) + c_position;
            const __m512 b0       = simd::avx512::load(matrix_b + b_position);
            const __m512 b1       = simd::avx512::load(matrix_b + b_position
                                        + simd::avx512::FP32_LANE_WIDTH);
            acc[0] = simd::avx512::mul_acc_f32(a00, b0, acc[0]);
            acc[1] = simd::avx512::mul_acc_f32(a00, b1, acc[1]);
        }
        simd::avx512::store(out_vector + c_position, acc[0]);
        simd::avx512::store(out_vector + c_position + simd::avx512::FP32_LANE_WIDTH, acc[1]);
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
    const std::size_t NUM_COL_VECS = b_tile_cols / simd::avx512::FP32_LANE_WIDTH;
    for (int n = 0; n < NUM_COL_VECS; n += 2)
    {
        const auto c_position = n * simd::avx512::FP32_LANE_WIDTH;
        __m512 acc[2];
        if (accumulate_output)
        {
            acc[0] = simd::avx512::load(out_vector + c_position);
            acc[1] = simd::avx512::load(out_vector + c_position + simd::avx512::FP32_LANE_WIDTH);
        }
        else
        {
            acc[0] = simd::avx512::load(bias + c_position);
            acc[1] = simd::avx512::load(bias + c_position + simd::avx512::FP32_LANE_WIDTH);
        }

        for (int k = 0; k < b_tile_rows; ++k)
        {
            const __m512 a00      = simd::avx512::broadcast_fp32(vector_a, k);
            const auto b_position = (k * b_tile_cols) + c_position;
            const __m512 b0       = simd::avx512::load(matrix_b + b_position);
            const __m512 b1       = simd::avx512::load(matrix_b + b_position
                                        + simd::avx512::FP32_LANE_WIDTH);
            acc[0] = simd::avx512::mul_acc_f32(a00, b0, acc[0]);
            acc[1] = simd::avx512::mul_acc_f32(a00, b1, acc[1]);
        }
        simd::avx512::store(out_vector + c_position, acc[0]);
        simd::avx512::store(out_vector + c_position + simd::avx512::FP32_LANE_WIDTH, acc[1]);
    }
}
    } // namespace avx512
} // namespace simd

#endif // x86