#include "core/error/error_utils.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <numeric>
#include <print>
#include <utility>

namespace {
    template <tile_matrix_kind TM>
    void print_test_matrix_info(const TM& m) noexcept
    {
        std::println("rows = {}", m.rows());
        std::println("cols = {}", m.cols());
        std::println("row capacity = {}", m.capacity_row());
        std::println("col capacity = {}", m.capacity_col());
        std::println("tile rows = {}", m.tile_rows());
        std::println("tile cols = {}", m.tile_cols());
        std::println("vertical tiles = {}", m.vertical_tiles());
        std::println("horizontal tiles = {}", m.horizontal_tiles());
        std::println();
    }

    [[maybe_unused]]
    auto test_insertion() noexcept -> bool
    {
        static constexpr std::size_t rows      = 3;
        static constexpr std::size_t cols      = 8;
        static constexpr std::size_t row_cap   = 10;
        static constexpr std::size_t col_cap   = 12;
        static constexpr std::size_t tile_rows = 2;
        static constexpr std::size_t tile_cols = 3;

        using value_type    = int;
        using tile_mat_type = tiled::matrix<value_type, row_major, row_major>;

        std::array<value_type, cols> row_data{};
        std::ranges::iota(row_data, 1);

        std::array<value_type, rows> col_data{};
        std::ranges::iota(col_data, 1);

        auto maybe_tm =
            tile_mat_type::construct(rows, cols, row_cap, col_cap, tile_rows, tile_cols);
        if (auto err = status::check_error(maybe_tm)) { return {}; }
        auto tm = std::move(*maybe_tm);
        fill_mat(tm);

        print_test_matrix_info(tm);
        print_matrix(tm, "tile matrix");
        print_array(tm.data(), {}, "tile matrix data");

        for (;;)
        {
            auto res = tm.insert_col(col_data);
            if (auto err = status::check_error(res)) { return {}; }
        }
        for (;;)
        {
            auto res = tm.insert_row(row_data);
            if (auto err = status::check_error(res)) { return {}; }
        }

        print_test_matrix_info(tm);
        print_matrix(tm, "tile matrix");
        print_array(tm.data(), {}, "tile matrix data");
        return true;
    }

    void print_tile_mat_info(tiled::matrix<int, row_major, row_major>& tm) noexcept
    {
        std::println("rows = {}", tm.rows());
        std::println("cols = {}", tm.cols());
        std::println("row capacity = {}", tm.capacity_row());
        std::println("col capacity = {}", tm.capacity_col());
        std::println("tile rows = {}", tm.tile_rows());
        std::println("tile cols = {}", tm.tile_cols());
        std::println("vertical tiles = {}", tm.vertical_tiles());
        std::println("horizontal tiles = {}", tm.horizontal_tiles());
        std::println("vertical tile capacity = {}", tm.capacity_vertical_tiles());
        std::println("horizontal tiles capacity = {}", tm.capacity_horizontal_tiles());
        std::println();

        print_matrix(tm, "tile matrix");
        print_array(tm.data(), SIZE_MAX, "tile matrix data");

        for (auto ti : in_range({}, tm.horizontal_tiles()))
        {
            for (auto tj : in_range({}, tm.vertical_tiles()))
            {
                if (auto maybe_tile = tm.tile_at(ti, tj))
                {
                    auto& tile = *maybe_tile;
                    print_matrix(tile, std::format("tile at {}, {}", ti, tj));
                }
                else
                {
                    std::println("Error at index {}, {}", ti, tj);
                }
            }
        }
    }

    auto test_imperfect_tile() noexcept -> bool
    {
        static constexpr std::size_t rows      = 7;
        static constexpr std::size_t cols      = 5;
        static constexpr std::size_t row_cap   = 13;
        static constexpr std::size_t col_cap   = 15;
        static constexpr std::size_t tile_rows = 2;
        static constexpr std::size_t tile_cols = 3;

        using value_type    = int;
        using tile_mat_type = tiled::matrix<value_type, row_major, row_major>;

        std::array<value_type, cols> row_data{};
        std::ranges::iota(row_data, 1);

        std::array<value_type, rows> col_data{};
        std::ranges::iota(col_data, 1);

        auto maybe_tm =
            tile_mat_type::construct(rows, cols, row_cap, col_cap, tile_rows, tile_cols);
        if (status::check_and_parse_error(maybe_tm)) { return {}; }
        auto& tm = *maybe_tm;

        fill_mat(tm);

        print_tile_mat_info(tm);

        for (auto _ : in_range({}, 8))
        {
            auto res = tm.insert_col(col_data);
            if (auto err = status::check_error(res)) { return {}; }
        }

        print_tile_mat_info(tm);
        return true;
    }
} // namespace

int main()
{
    if (!test_imperfect_tile()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}