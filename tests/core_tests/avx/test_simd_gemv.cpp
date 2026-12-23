#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/amx_ops.hpp"
#include "core/simd/avx512_fma.hpp"
#include "core/utils/random.hpp"
#include "core/utils/timer.hpp"

#include "omp.h"
#include <cstddef>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace {
    static void ref_matmul_bf16(
        const tiled::row_row_major_numa_bf16& a,
        const tiled::row_row_major_numa_bf16& b,
        tiled::row_row_major_numa_fp32& C,
        int M,
        int K,
        int N)
    {
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
            {
                float acc = 0.f;
                for (int k = 0; k < K; ++k) acc += (float)a[i, k] * (float)b[k, j];
                C[i, j] = acc;
            }
    }
    void test_gemv()
    {
        const std::size_t b_mat_K        = 4096;
        const std::size_t b_mat_N        = 14336;
        const std::size_t core_tile_rows = 256;
        const std::size_t core_tile_cols = 256;

        auto b_mat = *tiled::row_row_major_numa_bf16::construct(
            b_mat_K,
            b_mat_N,
            core_tile_rows,
            core_tile_cols);
        fill_random(std::span<__bf16>{ (b_mat).data() });

        auto b_mat_amx = *tiled::row_row_major_numa_bf16::construct(
            b_mat_K,
            b_mat_N,
            core_tile_rows,
            core_tile_cols);
        std::ranges::copy(
            b_mat.data_handle(),
            b_mat.data_handle() + b_mat.data_size(),
            b_mat_amx.data_handle());
        auto amx_rhs_p1 = amx::rhs::matrix_view{ (b_mat_amx).view() };
        amx_rhs_p1.align();

        auto b_mat_avx = *tiled::row_row_major_numa_bf16::construct(
            b_mat_K,
            b_mat_N,
            core_tile_rows,
            core_tile_cols);
        std::ranges::copy(
            b_mat.data_handle(),
            b_mat.data_handle() + b_mat.data_size(),
            b_mat_avx.data_handle());
        b_mat_avx.interleave_row_pair();

        auto X_input = *tiled::row_row_major_numa_bf16::construct(1, b_mat_K, 1, b_mat_K);
        fill_random(std::span<__bf16>{ (X_input).data() });

        auto out_ref  = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);
        auto out_avx  = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);
        auto out_avx1 = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);
        auto out_amx  = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);

        ref_matmul_bf16(X_input, b_mat, out_ref, 1, b_mat_K, b_mat_N);
        auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_interleave_avx(
            out_avx.view(),
            X_input.view(),
            b_mat_avx.view(),
            1,
            0);

        // avx
        xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_avx(
            out_avx1.view(),
            X_input.view(),
            b_mat_amx.view(),
            1,
            0);

        // amx
        xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            out_amx.view(),
            X_input.view(),
            b_mat_amx.view(),
            1,
            0);

        logging::print_matrix(out_ref.view(), "ref");
        logging::print_matrix(out_avx.view(), "interleave_AVX");
        logging::print_matrix(out_avx1.view(), "AVX");
        logging::print_matrix(out_amx.view(), "AMX");
    }

    void test_simd_gemv()
    {
        const std::size_t b_mat_K        = 256; // 512; // 1024; // 4096;
        const std::size_t b_mat_N        = 32;
        const std::size_t core_tile_rows = b_mat_K;
        const std::size_t core_tile_cols = b_mat_N;

        auto b_mat = *tiled::row_row_major_numa_bf16::construct(
            b_mat_K,
            b_mat_N,
            core_tile_rows,
            core_tile_cols);
        fill_random(std::span<__bf16>{ (b_mat).data() });

        auto b_mat_amx = *tiled::row_row_major_numa_bf16::construct(
            b_mat_K,
            b_mat_N,
            core_tile_rows,
            core_tile_cols);
        std::ranges::copy(
            b_mat.data_handle(),
            b_mat.data_handle() + b_mat.data_size(),
            b_mat_amx.data_handle());
        auto amx_rhs_p1 = amx::rhs::matrix_view{ (b_mat_amx).view() };
        amx_rhs_p1.align();

        auto b_mat_avx = *tiled::row_row_major_numa_bf16::construct(
            b_mat_K,
            b_mat_N,
            core_tile_rows,
            core_tile_cols);
        std::ranges::copy(
            b_mat.data_handle(),
            b_mat.data_handle() + b_mat.data_size(),
            b_mat_avx.data_handle());
        b_mat_avx.interleave_row_pair();

        auto X_input = *tiled::row_row_major_numa_bf16::construct(1, b_mat_K, 1, b_mat_K);
        fill_random(std::span<__bf16>{ (X_input).data() });

        auto out_ref  = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);
        auto out_avx  = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);
        auto out_avx1 = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);
        auto out_amx  = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N);

        ref_matmul_bf16(X_input, b_mat, out_ref, 1, b_mat_K, b_mat_N);
        // interleave_avx
        simd::avx512::fma_broadcast_gemv(
            out_avx.data_handle(),
            X_input.data_handle(),
            b_mat_avx.data_handle(),
            b_mat_K,
            b_mat_N);

        // avx
        simd::avx512::fma_execute_tile(
            out_avx1.data_handle(),
            X_input.data_handle(),
            b_mat_amx.data_handle(),
            b_mat_K,
            b_mat_N);

        // amx
        simd::amx::gemv_rm_rm_tm(
            out_amx.data_handle(),
            X_input.data_handle(),
            b_mat_amx.data_handle(),
            X_input.cols(),
            b_mat_amx.cols(),
            X_input.capacity_col(),
            b_mat_amx.capacity_col(),
            out_amx.capacity_col(),
            false);

        std::println("SIMD kernel:");
        logging::print_matrix(out_ref.view(), "ref");
        logging::print_matrix(out_avx.view(), "interleave_AVX");
        logging::print_matrix(out_avx1.view(), "AVX");
        logging::print_matrix(out_amx.view(), "AMX");
    }

} // namespace

auto main() -> int
{
    test_gemv();
    test_simd_gemv();
    {
        return 0;
    }
}