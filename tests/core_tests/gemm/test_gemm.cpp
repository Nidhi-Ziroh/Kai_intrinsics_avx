
#include "core/kernel/gemm.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"
#include <memory>
#include <numeric>
#include <print>
#include <span>

auto main() -> int
{

    const size_t rows        = 1024;
    const size_t cols        = 1024;
    auto mat_a               = *basic::matrix<__bf16, row_major>::construct(rows, cols);
    auto mat_b               = *basic::matrix<__bf16, row_major>::construct(rows, cols);
    auto mat_c               = *basic::matrix<__bf16, row_major>::construct(rows, cols);
    auto mat_c_buff          = *basic::matrix<float, row_major>::construct(rows, cols);
    auto mat_c_parallel      = *basic::matrix<__bf16, row_major>::construct(rows, cols);
    auto mat_c_buff_parallel = *basic::matrix<float, row_major>::construct(rows, cols);

    fill_random(std::span<__bf16>{ mat_a.data() });
    fill_random(std::span<__bf16>{ mat_b.data() });

    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
        {
            mat_c[i, j]      = static_cast<__bf16>(0.0F);
            mat_c_buff[i, j] = 0.0F;
        }
    }

    // auto t_mat_b = tiled::matrix<__bf16, row_major, row_major>::construct_from(mat_b, 1024,
    // 32).value(); kernel::gemm::gemm_rm_rm_tm(mat_c, mat_c_buff, mat_a, t_mat_b);
    // kernel::gemm_wrapper::gemm_wrapper_rm_rm_tm(mat_c_parallel, mat_c_buff_parallel, mat_a,
    // t_mat_b); logging::print_matrix(mat_c_parallel, "mat_c_parallel");
    // logging::print_matrix(mat_c, "mat_c");
    // logging::print_matrix(mat_c_buff_parallel, "mat_c_buff_parallel");
    // logging::print_matrix(mat_c_buff, "mat_c_buff");

    // for tiled gemm_wrapper_rm_rm_tm
    auto t_mat_a =
        tiled::matrix<__bf16, row_major, row_major>::construct_from(mat_a, 32, 1024).value();
    auto t_mat_b =
        tiled::matrix<__bf16, row_major, row_major>::construct_from(mat_b, 1024, 32).value();
    auto t_mat_c =
        tiled::matrix<__bf16, row_major, row_major>::construct_from(mat_c, 32, 1024).value();
    auto t_mat_c_buff =
        tiled::matrix<float, row_major, row_major>::construct_from(mat_c_buff, 32, 1024).value();
    auto t_mat_c_parallel =
        tiled::matrix<__bf16, row_major, row_major>::construct_from(mat_c_parallel, 32, 1024)
            .value();
    auto t_mat_c_buff_parallel =
        tiled::matrix<float, row_major, row_major>::construct_from(mat_c_buff_parallel, 32, 1024)
            .value();

    // kernel::gemm_wrapper::gemm_wrapper_rm_rm_tm(
    //     t_mat_c_parallel,
    //     t_mat_c_buff_parallel,
    //     t_mat_a,
    //     t_mat_b);
    kernel::gemm::gemm_rm_rm_tm(t_mat_c, t_mat_c_buff, t_mat_a, t_mat_b);
    logging::print_matrix(t_mat_c_parallel, "t_mat_c_parallel");
    logging::print_matrix(t_mat_c, "t_mat_c");
    logging::print_matrix(t_mat_c_buff_parallel, "t_mat_c_buff_parallel");
    logging::print_matrix(t_mat_c_buff, "t_mat_c_buff");
    return 0;
}
