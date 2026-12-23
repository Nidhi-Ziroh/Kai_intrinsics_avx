#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"
#include "core/utils/timer.hpp"

#include "omp.h"
#include <cstddef>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace {
    void bench_ffn()
    {
        const std::size_t vector_dim     = 4096;
        const std::size_t inner_dim      = 14336;
        const std::size_t b_mat_K        = 4096;
        const std::size_t b_mat_N        = 14336 / 2;
        const std::size_t core_tile_rows = b_mat_K;
        const std::size_t core_tile_cols = 64;
        const std::size_t blocks         = 32;
        // A 1 x 4096 => 1x 4096
        // B 4096 x 7168 => 4096 x 128
        // C 1 x 7168 => 1 x 128

        std::vector<tiled::row_row_major_numa_bf16> w1_p1;
        std::vector<tiled::row_row_major_numa_bf16> w1_p2;
        w1_p1.reserve(blocks);
        w1_p2.reserve(blocks);
        std::vector<tiled::row_row_major_numa_bf16> w2_p1;
        std::vector<tiled::row_row_major_numa_bf16> w2_p2;
        w2_p1.reserve(blocks);
        w2_p2.reserve(blocks);
        for (std::size_t i = 0; i < blocks; i++)
        {
            auto w1_p1_ = tiled::row_row_major_numa_bf16::construct(
                b_mat_K,
                b_mat_N,
                core_tile_rows,
                core_tile_cols,
                0);
            auto w1_p2_ = tiled::row_row_major_numa_bf16::construct(
                b_mat_K,
                b_mat_N,
                core_tile_rows,
                core_tile_cols,
                2);
            auto w2_p1_ = tiled::row_row_major_numa_bf16::construct(
                b_mat_K,
                b_mat_N,
                core_tile_rows,
                core_tile_cols,
                0);
            auto w2_p2_ = tiled::row_row_major_numa_bf16::construct(
                b_mat_K,
                b_mat_N,
                core_tile_rows,
                core_tile_cols,
                2);

            fill_random(std::span<__bf16>{ (*w1_p1_).data() });
            fill_random(std::span<__bf16>{ (*w1_p2_).data() });
            auto amx_rhs_p1 = amx::rhs::matrix_view{ (*w1_p1_).view() };
            amx_rhs_p1.align();
            auto amx_rhs_p2 = amx::rhs::matrix_view{ (*w1_p2_).view() };
            amx_rhs_p2.align();
            w1_p1.emplace_back(std::move(*w1_p1_));
            w1_p2.emplace_back(std::move(*w1_p2_));
            w2_p1.emplace_back(std::move(*w2_p1_));
            w2_p2.emplace_back(std::move(*w2_p2_));
        }

        auto Xw1_p1     = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N, 0);
        auto Xw1_p2     = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N, 2);
        auto Xw1_p1_avx = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N, 0);
        auto Xw1_p2_avx = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N, 2);
        auto Xw2_p1_avx = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N, 0);
        auto Xw2_p2_avx = *tiled::row_row_major_numa_fp32::construct(1, b_mat_N, 1, b_mat_N, 2);
        auto X_input    = *tiled::row_row_major_numa_bf16::construct(1, b_mat_K, 1, b_mat_K, 1);
        fill_random(std::span<__bf16>{ (X_input).data() });
        auto watch = timer::construct();
        /*
        for (std::size_t iterations = 0; iterations < 1; iterations++)
        {
            watch.reset();
            for (std ::size_t i = 0; i < blocks; i++)
            {
#pragma omp parallel num_threads(96)
                {
                    auto tid       = static_cast<std::size_t>(omp_get_thread_num());
                    auto socket_id = tid / 48;
                    if (socket_id == 0)
                    {
                        auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                            Xw1_p1.view(),
                            X_input.view(),
                            w1_p1[i].view(),
                            48,
                            tid % 48);
                    }
                    if (socket_id == 1)
                    {
                        auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                            Xw1_p2.view(),
                            X_input.view(),
                            w1_p2[i].view(),
                            48,
                            tid % 48);
                    }
                }
            }
            watch.print_elapsed_ms();
        }
*/
        // AVX impl
        for (std::size_t iterations = 0; iterations < 1; iterations++)
        {
            watch.reset();
            for (std ::size_t i = 0; i < blocks; i++)
            {
                // #pragma omp parallel num_threads(96)
                {
                    auto tid       = static_cast<std::size_t>(omp_get_thread_num());
                    auto socket_id = tid / 48;

                    if (socket_id == 0)
                    {
                        auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_avx(
                            Xw1_p1_avx.view(),
                            Xw2_p1_avx.view(),
                            X_input.view(),
                            w1_p1[i].view(),
                            w2_p1[i].view(),
                            48,
                            tid % 48);
                        // auto xw2_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_avx(
                        //     Xw2_p1_avx.view(),
                        //     X_input.view(),
                        //     w2_p1[i].view(),
                        //     48,
                        //     tid % 48);
                    }
                    if (socket_id == 1)
                    {
                        auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_avx(
                            Xw1_p2_avx.view(),
                            Xw2_p2_avx.view(),
                            X_input.view(),
                            w1_p2[i].view(),
                            w2_p2[i].view(),
                            48,
                            tid % 48);
                        // auto xw2_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_avx(
                        //     Xw2_p2_avx.view(),
                        //     X_input.view(),
                        //     w2_p2[i].view(),
                        //     48,
                        //     tid % 48);
                    }
                }
            }
            watch.print_elapsed_ms();
        }

        logging::print_matrix(Xw1_p2_avx, "AVX");
        logging::print_matrix(Xw1_p2, "AMX");
    }

} // namespace

auto main() -> int
{
    bench_ffn();
    {
        return 0;
    }
}