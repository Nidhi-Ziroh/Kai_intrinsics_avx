#include "core/kernel/elementwise.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

namespace {
    inline auto test_accumulate_parallel() -> void
    {
        {
            auto mat_a = *tiled::matrix<__bf16, row_major, row_major>::construct(4, 4, 4, 4);
            auto mat_b = *tiled::matrix<__bf16, row_major, row_major>::construct(4, 4, 4, 4);

            fill_mat(mat_a);
            logging::print_matrix(mat_a, "bf16 A");
            fill_mat(mat_b);
            logging::print_matrix(mat_b, "bf16 B");

            kernel::accumulate_parallel(mat_a.data(), mat_b.data());

            logging::print_matrix(mat_a, "bf16 result");
        }

        {
            auto mat_a = *tiled::matrix<float, row_major, row_major>::construct(4, 4, 4, 4);
            auto mat_b = *tiled::matrix<float, row_major, row_major>::construct(4, 4, 4, 4);

            fill_mat(mat_a);
            logging::print_matrix(mat_a, "float A");

            fill_mat(mat_b);
            logging::print_matrix(mat_b, "float B");

            kernel::accumulate_parallel(mat_a.data(), mat_b.data());

            logging::print_matrix(mat_a, "float result");
        }

        {
            auto mat_a = *tiled::matrix<__bf16, row_major, row_major>::construct(4, 4, 4, 4);
            auto mat_b = *tiled::matrix<float, row_major, row_major>::construct(4, 4, 4, 4);

            fill_mat(mat_a);
            logging::print_matrix(mat_a, "bf16 A");

            fill_mat(mat_b);
            logging::print_matrix(mat_b, "float B");

            kernel::accumulate_parallel(mat_a.data(), mat_b.data());

            logging::print_matrix(mat_a, "bf16 result");
        }
    }
} // namespace

auto main() -> int { test_accumulate_parallel(); }
