#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <numeric>
#include <ranges>
#include <vector>

namespace {
    inline void test_basic_transpose(
        const std::size_t rows,
        const std::size_t cols,
        const std::size_t cap_row,
        const std::size_t cap_col) noexcept
    {
        auto m = *basic::matrix<int, row_major>::construct(rows, cols, cap_row, cap_col);
        fill_mat(m);
        print_matrix(m);
        m.transpose();
        print_matrix(m);
    }

    inline void test_tiled_transpose(
        const std::size_t rows,
        const std::size_t cols,
        const std::size_t cap_row,
        const std::size_t cap_col,
        const std::size_t tile_rows,
        const std::size_t tile_cols) noexcept
    {
        auto tm_ = tiled::matrix<int, row_major, row_major>::construct(
            rows,
            cols,
            cap_row,
            cap_col,
            tile_rows,
            tile_cols);
        if (status::check_and_parse_error(tm_)) { return; }
        auto& tm = *tm_;

        fill_mat(tm);
        print_matrix(tm);
        print_all_tiles(tm);

        tm.transpose();
        print_matrix(tm);
        print_all_tiles(tm);

        auto row_data = std::vector<int>(tm.cols());
        std::ranges::iota(row_data, 1);
        tm.insert_row(row_data);

        auto col_data = std::vector<int>(tm.rows());
        std::ranges::iota(col_data, 1);
        tm.insert_col(col_data);

        print_matrix(tm);
        print_all_tiles(tm);
    }

    [[maybe_unused]]
    inline void test_basic_transpose() noexcept
    {
        test_basic_transpose(5, 5, 8, 8);
    }

    [[maybe_unused]]
    inline void test_tiled_transpose() noexcept
    {
        test_tiled_transpose(5, 4, 12, 12, 2, 3);
    }

    auto passed() noexcept -> bool
    {
        static constexpr std::size_t rows = 4;
        static constexpr std::size_t cols = 3;

        // clang-format off
        static constexpr std::array mat_data = { 
             1,  2,  3,
             4,  5,  6,
             7,  8,  9,
            10, 11, 12,
        };

        static constexpr std::array res_data = { 
            1, 4, 7, 10,
            2, 5, 8, 11, 
            3, 6, 9, 12,
        };
        // clang-format on

        auto m_ = basic::matrix<int, row_major>::construct_from(mat_data, rows, cols);
        if (status::check_and_parse_error(m_)) { return false; }
        auto& m = *m_;

        auto t = get_transpose(m);

        std::ranges::all_of(
            std::ranges::views::zip(res_data, t.data()),
            [](const auto& data) -> bool
            {
                const auto& [x, y] = data;
                return x == y;
            });

        return true;
    }
} // namespace

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}