#include "core/error/error.hpp"
#include "core/matrices/amx/conversion.hpp"
#include "core/matrices/amx/lhs/matrix_view.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <iostream>
#include <numeric>
#include <optional>
#include <ranges>
#include <vector>

struct test_amx_conversion
{
    using value_type   = std::int16_t;
    using layout_type  = row_major;
    using basic_matrix = basic::matrix<value_type, layout_type>;
    using tiled_matrix = tiled::matrix<value_type, layout_type, layout_type>;

    static auto test_amx_lhs() noexcept -> std::expected<std::vector<value_type>, status::error>
    {
        static constexpr std::size_t rows      = 16ZU * 4;
        static constexpr std::size_t cols      = 32ZU * 4;
        static constexpr std::size_t tile_rows = 16;
        static constexpr std::size_t tile_cols = 32;

        auto m = basic_matrix::construct(rows, cols).value();
        std::ranges::iota(m.data(), 1);
        auto at = conversion::basic_to_amx_lhs_mat(m.view(), tile_rows, tile_cols);
        if (!at) { return at.error().propagate(); }
        return m.data();
    }

    static auto test_amx_rhs_hardware_tile() noexcept -> std::optional<std::vector<value_type>>
    {
        static constexpr std::size_t rows = 32;
        static constexpr std::size_t cols = 16;

        auto m = basic_matrix::construct(rows, cols).value();
        std::ranges::iota(m.data(), 1);
        // if (auto _ = conversion::basic_to_amx_rhs_hardware(m.view())) { return m.data(); }
        return {};
    }

    static auto test_amx_rhs_matrix() noexcept
        -> std::expected<std::vector<value_type>, status::error>
    {
        static constexpr std::size_t rows      = 1536;
        static constexpr std::size_t cols      = 2048;
        static constexpr std::size_t tile_rows = 512;
        static constexpr std::size_t tile_cols = 128;

        auto tm_ = tiled_matrix::construct(rows, cols, tile_rows, tile_cols);
        if (!tm_) { return tm_.error().propagate(); }
        auto& tm = *tm_;
        std::ranges::iota(tm.data(), 1);
        conversion::tiled_to_amx_rhs_mat(tm.view());
        return tm.data();
    }

    static void test_amx_lhs_conversion() noexcept
    {
        using value_type                       = std::int16_t;
        static constexpr std::size_t rows      = 32 * 4ZU;
        static constexpr std::size_t cols      = 16 * 4ZU;
        static constexpr std::size_t tile_rows = 32 * 2ZU;
        static constexpr std::size_t tile_cols = 16 * 2ZU;

        auto mat = *basic::matrix<value_type, row_major>::construct(rows, cols);
        std::ranges::iota(mat.data(), 1);

        auto tmat = *tiled::matrix<value_type, row_major, row_major>::construct_from(
            mat.view(),
            tile_rows,
            tile_cols);

        auto amx_lhs_mat = amx::lhs::matrix_view<value_type, row_major, row_major>(tmat);
        amx_lhs_mat.align();
    }

    static void test_amx_rhs_conversion() noexcept
    {
        using value_type                       = std::int16_t;
        static constexpr std::size_t rows      = 32 * 4ZU;
        static constexpr std::size_t cols      = 16 * 4ZU;
        static constexpr std::size_t tile_rows = 32 * 2ZU;
        static constexpr std::size_t tile_cols = 16 * 2ZU;

        auto mat = *basic::matrix<value_type, row_major>::construct(rows, cols);
        std::ranges::iota(mat.data(), 1);

        auto tmat = *tiled::matrix<value_type, row_major, row_major>::construct_from(
            mat.view(),
            tile_rows,
            tile_cols);

        auto amx_rhs_mat = amx::rhs::matrix_view<value_type, row_major, row_major>(tmat);
        amx_rhs_mat.align();
    }
};

namespace {
    inline void test_conversions() noexcept
    {
        static constexpr std::size_t len = 100;
        if (auto data = test_amx_conversion::test_amx_rhs_matrix())
        {
            for (auto& x : *data | std::ranges::views::take(len)) { std::cout << x << ' '; }
            std::cout << '\n';
        } else {
            std::cout << "Conversion failed\n";
        }
    }
}

int main()
{
    test_conversions();
    return EXIT_SUCCESS;
}