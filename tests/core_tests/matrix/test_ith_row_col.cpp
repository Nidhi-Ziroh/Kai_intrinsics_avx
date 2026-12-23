#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <ranges>

namespace {
    [[maybe_unused]]
    void test_mat_ith() noexcept
    {
#define LEN_TYPE static constexpr std::size_t

        LEN_TYPE rows      = 16;
        LEN_TYPE cols      = 16;
        LEN_TYPE cap_row   = 20;
        LEN_TYPE cap_col   = 20;
        LEN_TYPE tile_rows = 4;
        LEN_TYPE tile_cols = 4;

        auto tm = *tiled::matrix<int, row_major, col_major>::construct(
            rows,
            cols,
            cap_row,
            cap_col,
            tile_rows,
            tile_cols);

        fill_mat(tm);
        auto data = tm.jth_col(14);
        print_matrix(tm);
        print_array(tm.data());
        for (auto i : std::ranges::views::iota(std::size_t{}, data.size()))
        {
            std::print("{} ", data[i]);
        }
        std::println();
    }

    auto test_mat_ith_at() noexcept -> bool
    {
#define LEN_TYPE static constexpr std::size_t

        LEN_TYPE rows      = 16;
        LEN_TYPE cols      = 16;
        LEN_TYPE cap_row   = 20;
        LEN_TYPE cap_col   = 20;
        LEN_TYPE tile_rows = 4;
        LEN_TYPE tile_cols = 4;

        LEN_TYPE index = 16; // out of bound index

        auto tm = *tiled::matrix<int, row_major, col_major>::construct(
            rows,
            cols,
            cap_row,
            cap_col,
            tile_rows,
            tile_cols);

        fill_mat(tm);
        print_matrix(tm);
        print_array(tm.data());
        auto data_ = tm.jth_col_at(index);
        return !static_cast<bool>(data_);
    }
}

int main()
{
    if (!test_mat_ith_at()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}