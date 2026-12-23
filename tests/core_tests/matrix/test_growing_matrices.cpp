#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <numeric>
#include <print>
#include <utility>
#include <vector>

namespace {
    [[maybe_unused]]
    auto test_basic_matrix_insertion() noexcept -> std::expected<void, status::error>
    {
        using value_type = std::int16_t;

        auto m_ = basic::matrix<value_type, row_major>::reserve(12, 12);
        if (auto err = status::check_error(m_)) { return err->propagate(); }
        auto& m = *m_;

        std::vector<value_type> data(6);
        std::ranges::iota(data, 1);

        print_matrix(m);

        m.insert_col(data);
        m.insert_row(data);
        m.insert_row(data);
        data.pop_back();
        m.insert_row(data);
        m.insert_col(data);
        m.insert_row(data);

        print_matrix(m);
        return {};
    }

    [[maybe_unused]]
    auto test_tiled_matrix_insertion() noexcept -> std::expected<void, status::error>
    {
        using value_type = std::int16_t;

        static constexpr std::size_t cap_rows  = 7;
        static constexpr std::size_t cap_cols  = 7;
        static constexpr std::size_t tile_rows = 3;
        static constexpr std::size_t tile_cols = 4;

        auto tm_ = tiled::matrix<value_type, row_major, row_major>::reserve(
            cap_rows,
            cap_cols,
            tile_rows,
            tile_cols);

        if (auto err = status::check_error(tm_)) { return err->propagate(); }
        auto tm = *std::move(tm_);

        std::vector<value_type> data(6);
        std::ranges::iota(data, 1);

        print_tile_matrix_info(tm);
        print_matrix(tm);
        print_array(tm.data());

        tm.insert_col(data);
        tm.insert_row(data);
        tm.insert_row(data);
        data.pop_back();
        tm.insert_row(data);
        tm.insert_col(data);
        tm.insert_row(data);

        print_tile_matrix_info(tm);
        print_matrix(tm);
        print_array(tm.data());

        std::println("Success");
        return {};
    }
} // namespace

int main() { return EXIT_SUCCESS; }