#pragma once
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/amx/lhs/matrix_view.hpp"
#include "core/matrices/amx/res/matrix_view.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"
#ifdef __AMX_TILE__
#include "tile_mul.hpp"
#endif

#include <cstddef>
#include <expected>
#include <optional>
#include <ranges>
#ifdef __AMX_TILE__
namespace amx {
    inline auto mat_mul(
        amx::res::matrix_view<float, row_major, row_major> c_mat,
        amx::lhs::matrix_view<const __bf16, row_major, row_major> a_mat,
        amx::rhs::matrix_view<const __bf16, row_major, row_major> b_mat) noexcept
        -> std::expected<void, status::error>
    {
        namespace stdrv = std::ranges::views;
        for (auto ti : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            for (auto tj : stdrv::iota(std::size_t{}, b_mat.vertical_tiles()))
            {
                auto c_tile = c_mat.tile(ti, tj);
                for (auto tk : stdrv::iota(std::size_t{}, a_mat.horizontal_tiles()))
                {
                    auto a_tile = a_mat.tile(ti, tk);
                    auto b_tile = b_mat.tile(tk, tj);
                    if (auto err = status::check_error(tile_mat_mul(c_tile, a_tile, b_tile)))
                    {
                        return err->propagate();
                    }
                }
            }
        }
        return {};
    }

    inline auto mat_mul(
        amx::res::matrix_view<__bf16, row_major, row_major> c_mat,
        amx::res::matrix_view<float, row_major, row_major> c_buff_mat,
        amx::lhs::matrix_view<const __bf16, row_major, row_major> a_mat,
        amx::rhs::matrix_view<const __bf16, row_major, row_major> b_mat) noexcept
        -> std::expected<void, status::error>
    {
        namespace stdrv = std::ranges::views;
        for (auto ti : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            for (auto tj : stdrv::iota(std::size_t{}, b_mat.vertical_tiles()))
            {
                auto c_tile      = c_mat.tile(ti, tj);
                auto c_buff_tile = c_buff_mat.tile(ti, tj);
                for (auto tk : stdrv::iota(std::size_t{}, a_mat.horizontal_tiles()))
                {
                    auto a_tile = a_mat.tile(ti, tk);
                    auto b_tile = b_mat.tile(tk, tj);
                    if (auto err = status::check_error(tile_mat_mul(c_buff_tile, a_tile, b_tile)))
                    {
                        return err->propagate();
                    }
                }
                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
            }
        }
        return {};
    }

    /**
     * @brief Multiply two tile major matrices and store the result in row-major format.
     *
     * @param c_mat Output matrix
     * @param c_buff_mat Intermediate float buffer
     * @param a_mat Input matrix A
     * @param b_mat Input matrix B
     * @return std::expected<void, status::error>
     */
    inline auto mat_mul_row_major_result(
        amx::res::matrix_view<__bf16, row_major, row_major> c_mat,
        amx::res::matrix_view<float, row_major, row_major> c_buff_mat,
        amx::lhs::matrix_view<const __bf16, row_major, row_major> a_mat,
        amx::rhs::matrix_view<const __bf16, row_major, row_major> b_mat)
        -> std::expected<void, status::error>
    {
        namespace stdrv = std::ranges::views;
        for (auto ti : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            for (auto tj : stdrv::iota(std::size_t{}, b_mat.vertical_tiles()))
            {
                auto c_buff_tile = c_buff_mat.tile(ti, 0);
                for (auto tk : stdrv::iota(std::size_t{}, a_mat.horizontal_tiles()))
                {
                    auto a_tile = a_mat.tile(ti, tk);
                    auto b_tile = b_mat.tile(tk, tj);
                    if (auto err = status::check_error(
                            tile_mat_mul_row_major_result(c_buff_tile, a_tile, b_tile, tj)))
                    {
                        return err->propagate();
                    }
                }
            }
        }

        fp32_to_bf16(c_buff_mat.data(), c_mat.data());
        return {};
    }

    /**
     * @brief Multiply unaligned A, aligned B and store as row major C
     *
     * @param c_mat Row major tiled matrix with 1 tile
     * @param c_buff_mat Row major tiled matrix with 1 tile
     * @param a_mat Row major tiled matrix
     * @param b_mat AMX aligned tiled matrix
     * @return std::expected<void, status::error>
     */
    inline auto mat_mul_row_major_input_output(
        amx::res::matrix_view<__bf16, row_major, row_major> c_mat,
        amx::res::matrix_view<float, row_major, row_major> c_buff_mat,
        amx::lhs::matrix_view<const __bf16, row_major, row_major> a_mat,
        amx::rhs::matrix_view<const __bf16, row_major, row_major> b_mat)
        -> std::expected<void, status::error>
    {
        namespace stdrv = std::ranges::views;
        for (auto ti : stdrv::iota(std::size_t{}, a_mat.horizontal_tiles()))
        {
            for (auto tj : stdrv::iota(std::size_t{}, b_mat.vertical_tiles()))
            {
                auto c_buff_tile = c_buff_mat.tile(ti, 0);

                for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
                {
                    auto a_tile = a_mat.tile(ti, tk);
                    auto b_tile = b_mat.tile(tk, tj);
                    if (auto err = status::check_error(
                            tile_mat_mul_row_major_input_output(c_buff_tile, a_tile, b_tile, tj)))
                    {
                        return err->propagate();
                    }
                }
            }
        }

        fp32_to_bf16(c_buff_mat.data(), c_mat.data());
        return {};
    }
} // namespace amx
#endif