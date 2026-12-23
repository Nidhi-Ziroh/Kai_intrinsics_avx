#include "core/error/error_utils.hpp"
#include "core/matrices/amx/lhs/matrix_view.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <print>
#include <ranges>
#include <span>
#include <vector>

namespace {
    template <typename T>
    void print_n(std::span<const T> data) noexcept
    {
        static constexpr std::size_t len = 500;
        for (auto x : data | std::ranges::views::take(len)) { std::print("{} ", x); }
        std::println();
        std::println();
    }

    void test_rhs_alignment() noexcept
    {
        using value_type                       = std::int16_t;
        static constexpr std::size_t rows      = 1536;
        static constexpr std::size_t cols      = 2048;
        static constexpr std::size_t tile_rows = 512;
        static constexpr std::size_t tile_cols = 128;
        auto m = basic::matrix<value_type, row_major>::construct(rows, cols).value();
        std::ranges::iota(m.data(), 1);
        auto tm_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            m.view(),
            tile_rows,
            tile_cols);
        if (status::check_and_parse_error(tm_)) { return; }
        auto& tm = *tm_;
        print_tile_matrix_info(tm.view());
        print_n<value_type>(tm.data());
        auto amx_rhs_mat = amx::rhs::matrix_view(tm.view());
        amx_rhs_mat.align();
        print_n<value_type>(tm.data());
    }

    void test_lhs_alignment() noexcept
    {
        using value_type                       = std::int16_t;
        static constexpr std::size_t rows      = 2048;
        static constexpr std::size_t cols      = 1536;
        static constexpr std::size_t tile_rows = 512;
        static constexpr std::size_t tile_cols = 512;
        auto m = basic::matrix<value_type, row_major>::construct(rows, cols).value();
        std::ranges::iota(m.data(), 1);
        auto tm_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            m.view(),
            tile_rows,
            tile_cols);
        if (status::check_and_parse_error(tm_)) { return; }
        auto& tm = *tm_;
        print_tile_matrix_info(tm.view());
        print_n<value_type>(tm.data());
        auto amx_lhs_mat = amx::lhs::matrix_view(tm.view());
        amx_lhs_mat.align();
        print_n<value_type>(tm.data());
    }

    auto assert_rhs_alignment(
        basic::matrix_view<__bf16, row_major> in,
        basic::matrix_view<__bf16, row_major> aligned) -> bool
    {
        auto H = in.rows() / 32;
        auto V = in.cols() / 16;
        for (std::size_t h = 0; h < H; ++h)
        {
            for (std::size_t v = 0; v < V; ++v)
            {
                auto row_start = h * 32;
                auto col_start = v * 16;
                // Take the vector if 32x16 tile
                std::vector<__bf16> data(32 * 16, 0);
                std::size_t idx = 0;
                for (std::size_t r = 0; r < 32; r += 2)
                {
                    for (std::size_t c = 0; c < 16; c++)
                    {
                        data[idx++] = in[row_start + r, col_start + c];
                        data[idx++] = in[row_start + r + 1, col_start + c];
                    }
                }
                auto align_data =
                    aligned.data().subspan((h * 32 * aligned.cols()) + (v * 16 * 32), 16 * 32);
                for (std::size_t i = 0; i < 16 * 32; ++i)
                {
                    if (data[i] != align_data[i])
                    {
                        std::print("Alignment Failed\n");
                        return false;
                    }
                }
            }
        }
        return true;
    }
    void test_amx_align()
    {
        static constexpr std::size_t rows      = 128 * 4;
        static constexpr std::size_t cols      = 128 + 32;
        static constexpr std::size_t tile_rows = 128;
        static constexpr std::size_t tile_cols = 128 + 32;
        auto m = basic::matrix<__bf16, row_major>::construct(rows, cols).value();
        std::ranges::iota(m.data(), 1);
        auto tiled_in_ = tiled::matrix<__bf16, row_major, row_major>::construct_from(
            m.view(),
            tile_rows,
            tile_cols);
        auto& tiled_in = *tiled_in_;

        logging::print_matrix(*tiled_in_, "before align");

        auto tiled_out_ = tiled::matrix<__bf16, row_major, row_major>::construct(
            rows,
            cols + 32,
            tile_rows,
            tile_cols + 32);
        auto& tiled_out = *tiled_out_;

        auto amx_lhs_mat = amx::rhs::matrix_view(tiled_in.view());
        amx_lhs_mat.align(tiled_out.view());

        logging::print_matrix(tiled_out, "after align");

        for (std::size_t h = 0; h < tiled_in.horizontal_tiles(); ++h)
        {
            for (std::size_t v = 0; v < tiled_in.vertical_tiles(); ++v)
            {
                auto result = assert_rhs_alignment(tiled_in.tile(h, v), tiled_out.tile(h, v));
                std::print("\nTile {},{} = {}\n", h, v, result);
            }
        }
    }

    void test_amx_capacity_cache_K()
    {
        static constexpr std::size_t rows      = 96 * 2;
        static constexpr std::size_t cols      = 32;
        static constexpr std::size_t tile_rows = 96;
        static constexpr std::size_t tile_cols = 32;
        auto tiled_out_ = tiled::matrix<__bf16, row_major, row_major>::construct(
            rows,
            cols,
            rows,
            cols + 32,
            tile_rows,
            tile_cols);
        auto& tiled_out = *tiled_out_;

        for (int i = 0; i < rows; ++i)
        {
            for (int j = 0; j < cols; ++j) { tiled_out[i, j] = i; }
        }
        logging::print_matrix(tiled_out, "tiled");

        auto amx_mat = amx::rhs::matrix_view(tiled_out.view());
        amx_mat.align();
        logging::print_amx_matrix(tiled_out, "aligned");

        tiled_out.update_column_size(64, 32);
        std::vector<__bf16> new_col(128, -2);
        amx_mat.update_column(new_col, 31, 0);
        logging::print_amx_matrix(tiled_out.tile(0, 0), "amx t1");
        logging::print_amx_matrix(tiled_out.tile(0, 1), "amx t2");
    }

    void test_amx_capacity_cache_V()
    {
        static constexpr std::size_t cols      = 96 * 2;
        static constexpr std::size_t rows      = 32;
        static constexpr std::size_t tile_cols = 96;
        static constexpr std::size_t tile_rows = 32;
        auto tiled_out_ = tiled::matrix<__bf16, row_major, row_major>::construct(
            rows,
            cols,
            rows + 32,
            cols,
            tile_rows,
            tile_cols);
        auto& tiled_out = *tiled_out_;

        for (int i = 0; i < rows; ++i)
        {
            for (int j = 0; j < cols; ++j) { tiled_out[i, j] = i; }
        }
        logging::print_matrix(tiled_out, "tiled");

        auto amx_mat = amx::rhs::matrix_view(tiled_out.view());
        amx_mat.align();
        logging::print_amx_matrix(tiled_out, "aligned");

        tiled_out.update_row_size(64, 32);
        std::vector<__bf16> new_row(128, -4);
        amx_mat.update_row(new_row, 32, 0);
        logging::print_amx_matrix(tiled_out.tile(0, 0), "amx t1");
        logging::print_amx_matrix(tiled_out.tile(1, 0), "amx t2");
    }

    void test_alignment() noexcept
    {
        test_amx_align();
        // test_lhs_alignment();
        // test_rhs_alignment();
    }
} // namespace

int main()
{
    test_amx_capacity_cache_K();
    test_amx_capacity_cache_V();

    return EXIT_SUCCESS;
}