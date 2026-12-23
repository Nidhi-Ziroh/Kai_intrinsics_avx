#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <numeric>

namespace {
    auto test_amx_rhs_align_int8() noexcept -> std::expected<void, status::error>
    {
        using value_type                       = std::int8_t;
        static constexpr std::size_t rows      = 64 * 4ZU;
        static constexpr std::size_t cols      = 16 * 4ZU;
        static constexpr std::size_t tile_rows = 64 * 2ZU;
        static constexpr std::size_t tile_cols = 16 * 2ZU;
        auto m_ = basic::matrix<value_type, row_major>::construct(rows, cols);
        if (auto err = status::check_error(m_)) { return err->propagate(); }
        auto& m = *m_;
        std::ranges::iota(m.data(), 1);
        auto tm_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            m,
            tile_rows,
            tile_cols);
        if (auto err = status::check_error(tm_)) { return err->propagate(); }
        auto& tm = *tm_;
        print_array(tm.data(), 50);
        auto amx_rhs_mat = amx::rhs::matrix_view{ tm.view() };
        amx_rhs_mat.align();
        print_array(tm.data(), 50);
        return {};
    }

    auto passed() noexcept -> bool
    {
        auto res = test_amx_rhs_align_int8();
        return static_cast<bool>(res);
    }
}

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}