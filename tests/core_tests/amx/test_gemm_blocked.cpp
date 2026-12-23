#include "core/error/error.hpp"
#include "core/kernel/gemm.hpp"
#include "core/matrices/amx/lhs/matrix.hpp"
#include "core/matrices/amx/rhs/matrix.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"
#include "core/utils/random.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <immintrin.h>
#include <print>
#include <ranges>

namespace {
    auto compare_with_ref_exact(
        basic::matrix_view<__bf16, row_major> ref,
        basic::matrix_view<__bf16, row_major> out,
        std::size_t rows,
        std::size_t cols) -> bool
    {
        std::size_t mismatches = 0;

        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j)
            {
                if (ref[i, j] != out[i, j])
                {
                    if (mismatches < 10)
                    {
                        float ref_val = _mm_cvtsbh_ss(ref[i, j]);
                        float out_val = _mm_cvtsbh_ss(out[i, j]);

                        std::println(
                            "Mismatch at ({}, {}) → ref = {}, got = {}",
                            i,
                            j,
                            ref_val,
                            out_val);
                    }

                    mismatches++;
                }
            }
        }

        std::println("Total mismatches: {}", mismatches);

        return mismatches == 0;
    }

    void fp32_style_mat_mul(
        basic::matrix_view<__bf16, row_major> c,
        basic::matrix_view<__bf16, row_major> a,
        basic::matrix_view<__bf16, row_major> b)
    {
        for (std::size_t i = 0; i < a.rows(); ++i)
        {
            for (std::size_t j = 0; j < b.cols(); ++j)
            {
                float acc = 0.0F;

                for (std::size_t k = 0; k < a.cols(); ++k)
                {
                    acc += _mm_cvtsbh_ss(a[i, k]) * _mm_cvtsbh_ss(b[k, j]);
                }

                c[i, j] = _mm_cvtness_sbh(acc);
            }
        }
    }

    auto test_gemm_rm_rm_tm_tiled() noexcept -> bool
    {
        constexpr std::size_t M = 16;
        constexpr std::size_t K = 64;
        constexpr std::size_t N = 64;

        constexpr std::size_t tile_M = M;
        constexpr std::size_t tile_K = K;
        constexpr std::size_t tile_N = N;

        auto a_mat =
            tiled::matrix<__bf16, row_major, row_major>::construct(M, K, tile_M, tile_K).value();

        auto b_mat =
            tiled::matrix<__bf16, row_major, row_major>::construct(K, N, tile_K, tile_N).value();

        auto c_buff =
            tiled::matrix<float, row_major, row_major>::construct(M, N, tile_M, tile_N).value();

        auto c_out =
            tiled::matrix<__bf16, row_major, row_major>::construct(M, N, tile_M, tile_N).value();

        fill_random(a_mat.view().data());
        fill_random(b_mat.view().data());

        auto a_ref = basic::matrix<__bf16, row_major>::construct_from(a_mat.view());
        auto b_ref = basic::matrix<__bf16, row_major>::construct_from(b_mat.view());

        std::ranges::fill(c_buff.data(), 0.0F);

        auto err =
            kernel::gemm::gemm_rm_rm_tm(c_out.view(), c_buff.view(), a_mat.view(), b_mat.view());

        if (!err)
        {
            std::println("GEMM failed: {}", err.error().message());
            return false;
        }

        auto ref = basic::matrix<__bf16, row_major>::construct(M, N).value();

        fp32_style_mat_mul(ref.view(), a_ref.view(), b_ref.view());

        auto result = basic::matrix<__bf16, row_major>::construct_from(c_out.view());

        logging::print_matrix(ref.view(), "Reference");
        logging::print_matrix(result.view(), "GEMM");

        return compare_with_ref_exact(ref.view(), result.view(), M, N);
    }

    auto passed() noexcept -> bool
    {
        std::println("Running blocked GEMM with tiled output...");
        const bool tiled_passed = test_gemm_rm_rm_tm_tiled();

        // std::println("Running GEMM with row major output...");
        // const bool row_major_passed = test_gemm_rm_rm_tm_row_major();

        return tiled_passed;
        // && row_major_passed;
    }

} // namespace

auto main() -> int
{
    std::println("Testing blocked GEMM kernels...\n");
    if (!passed())
    {
        std::println("Tests failed!");
        return EXIT_FAILURE;
    }

    std::println("All tests passed successfully.");
    return EXIT_SUCCESS;
}