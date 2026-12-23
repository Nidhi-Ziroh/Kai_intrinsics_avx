#pragma once

#include "../../error/error.hpp"
#include "../basic/matrix.hpp"
#include "../matrix_details.hpp"
#include "../tiled/matrix.hpp"
#include "hardware/tile_view.hpp"
#include "lhs/matrix.hpp"
#include "lhs/matrix_view.hpp"
#include "lhs/tile_view.hpp"
#include "rhs/matrix.hpp"
#include "rhs/matrix_view.hpp"
#include "rhs/tile_view.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <optional>
#include <utility>
#include <vector>

class [[deprecated(
    "Use the align function inside amx::lhs::matrix_view and amx::rhs::matrix_view")]] conversion
{
private:
    // ===============================
    // ============= LHS =============
    // ===============================
    template <typename T, basic_layout L>
    static auto basic_to_amx_lhs_tile(basic::matrix_view<T, L> bas_mat) noexcept
        -> amx::lhs::tile_view<T, L, L>
    {
        const auto&& [rows, cols] = bas_mat.dims();
        std::vector<T> data(rows * cols);
        auto amx_tile = amx::lhs::tile_view<T, L, L>{ data.data(), rows, cols };
        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j) { amx_tile[i, j] = bas_mat[i, j]; }
        }
        std::ranges::copy(data, bas_mat.data_handle());
        return amx::lhs::tile_view<T, L, L>{ bas_mat.data_handle(), rows, cols };
    }

public:
    template <typename T, basic_layout L>
    static auto tiled_to_amx_lhs_mat(tiled::matrix_view<T, L, L> tile_mat) noexcept
        -> amx::lhs::matrix_view<T, L, L>
    {
        for (std::size_t ti = 0; ti < tile_mat.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < tile_mat.vertical_tiles(); ++tj)
            {
                auto tile = tile_mat.tile(ti, tj);
                basic_to_amx_lhs_tile(tile);
            }
        }
        std::ranges::copy(tile_mat.data(), tile_mat.data_handle());
        return amx::lhs::matrix_view<T, L, L>{ tile_mat.data_handle(),
                                               tile_mat.rows(),
                                               tile_mat.cols(),
                                               tile_mat.tile_rows(),
                                               tile_mat.tile_cols() };
    }

    template <typename T, basic_layout L>
    static auto basic_to_amx_lhs_mat(
        basic::matrix_view<T, L> bas_mat,
        const std::size_t tile_rows,
        const std::size_t tile_cols) noexcept
        -> std::expected<amx::lhs::matrix_view<T, L, L>, status::error>
    {
        auto maybe_til_mat =
            tiled::matrix<T, row_major, row_major>::construct_from(bas_mat, tile_rows, tile_cols);
        if (!maybe_til_mat) [[unlikely]] { return maybe_til_mat.error().propagate(); }
        auto til_mat = std::move(*maybe_til_mat);
        auto tm      = til_mat.view();
        return tiled_to_amx_lhs_mat(tm);
    }

private:
    // ===============================
    // ============= RHS =============
    // ===============================
    template <typename T, basic_layout L>
    static auto basic_to_amx_rhs_hardware(basic::matrix_view<T, L> bas_mat) noexcept
        -> std::optional<amx::hardware::tile_view<T>>
    {
        static constexpr auto amx_rows = amx::hardware::dimensions<T>::ROWS;
        static constexpr auto amx_cols = amx::hardware::dimensions<T>::COLS;
        if (bas_mat.rows() != amx_cols || bas_mat.cols() != amx_rows) [[unlikely]] { return {}; }
        std::array<T, amx_rows * amx_cols> data{};
        std::size_t index{};
        // for (auto i : std::ranges::views::iota({}, amx_rows) | std::ranges::views::stride(2))
        for (std::size_t i = 0; i < amx_rows; i += 2)
        {
            for (std::size_t j = 0; j < amx_cols; ++j)
            {
                data[index++] = bas_mat[i, j];
                data[index++] = bas_mat[i + 1, j];
            }
        }
        std::ranges::copy(data, bas_mat.data_handle());
        return amx::hardware::tile_view<T>{ bas_mat.data_handle() };
    }

    template <typename T, basic_layout L>
    static auto basic_to_amx_rhs_tile(basic::matrix_view<T, L> bas_mat) noexcept
        -> amx::rhs::tile_view<T, L, L>
    {
        const auto&& [rows, cols] = bas_mat.dims();
        std::vector<T> data(rows * cols);
        auto til_mat = amx::rhs::tile_view<T, L, L>{ data.data(), rows, cols };

        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j) { til_mat[i, j] = bas_mat[i, j]; }
        }

        for (std::size_t ti = 0; ti < til_mat.vertical_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < til_mat.horizontal_tiles(); ++tj)
            {
                basic::matrix_view tile = til_mat.tile_as_basic(ti, tj);
                basic_to_amx_rhs_hardware(tile);
            }
        }
        std::ranges::copy(data, bas_mat.data_handle());
        return amx::rhs::tile_view<T, L, L>{ bas_mat.data_handle(), rows, cols };
    }

public:
    template <typename T, basic_layout L>
    static auto tiled_to_amx_rhs_mat(tiled::matrix_view<T, L, L> tile_mat) noexcept
        -> amx::rhs::matrix_view<T, L, L>
    {
        for (std::size_t ti = 0; ti < tile_mat.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < tile_mat.vertical_tiles(); ++tj)
            {
                basic::matrix_view tile = tile_mat.tile(ti, tj);
                basic_to_amx_rhs_tile(tile);
            }
        }
        std::ranges::copy(tile_mat.data(), tile_mat.data_handle());
        return amx::rhs::matrix_view<T, L, L>{ tile_mat.data_handle(),
                                               tile_mat.rows(),
                                               tile_mat.cols(),
                                               tile_mat.tile_rows(),
                                               tile_mat.tile_cols() };
    }

    template <typename T, basic_layout L>
    static auto basic_to_amx_rhs_mat(
        basic::matrix_view<T, L> bas_mat,
        const std::size_t tile_rows,
        const std::size_t tile_cols) noexcept
        -> std::expected<amx::rhs::matrix_view<T, L, L>, status::error>
    {
        auto til_mat_ = tiled::matrix<T, L, L>::construct_from(bas_mat, tile_rows, tile_cols);
        if (!til_mat_) [[unlikely]] { return til_mat_.error().propagate(); }
        auto til_mat = std::move(*til_mat_);
        auto tm      = til_mat.view();
        return tiled_to_amx_rhs_mat(tm);
    }
};