#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "matrix_details.hpp"

#include "core/simd/dispatcher.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <print>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace logging {
    template <matrix_kind T>
    inline void print_matrix(const T& m, std::string_view message) noexcept
    {
        std::size_t max = 3;
        auto max_rows   = std::min(m.rows(), max);
        auto max_cols   = std::min(m.cols(), max);
        if (!message.empty()) { std::println("{}:", message); }
        for (auto i : in_range({}, m.rows()))
        {
            if (i >= max_rows && i < m.rows() - max_rows && m.rows() > max_rows)
            {
                if (i == max_rows) { std::print("...\n"); }
                continue;
            }
            for (auto j : in_range({}, m.cols()))
            {
                if (j >= max_cols && j < m.cols() - max_cols && m.cols() > max_cols)
                {
                    if (j == max_cols) { std::print(" ... "); }
                    continue;
                }
                auto val = m[i, j];

                if constexpr (std::is_same_v<typename T::value_type, __bf16>)
                {
                    std::print("{:10.5f} ", simd::dispatch::default_bf16_ops::scalar_to_float(val));
                }
                else if constexpr (std::is_floating_point_v<typename T::value_type>)
                {
                    std::print("{:10.5f} ", val);
                }
                else
                {
                    std::print("{:10} ", val);
                }
            }
            std::println();
        }
        std::println();
        std::print("[{},{}]\n", m.rows(), m.cols());
    }
    template <matrix_kind T>
    inline void print_matrix(std::vector<T>& m, std::string_view message) noexcept
    {
        for (std::size_t i = 0; i < m.size(); ++i) { logging::print_matrix(m[i], message); }
    }

    inline auto print_vector_bf16(std::span<__bf16> elements, const std::string& title)
    {
        std::print("---------------------------------------------\n");
        std::print("{}\n", title);
        std::println();
        for (std::size_t i = 0; i < elements.size(); ++i)
        {
            std::print("{:5.7f},", simd::dispatch::default_bf16_ops::scalar_to_float(elements[i]));
        }
        std::println();
    }

    inline auto print_vector_fp32(std::span<float> elements, const std::string& title)
    {
        std::print("---------------------------------------------\n");
        std::print("{}\n", title);
        std::println();
        for (std::size_t i = 0; i < elements.size(); ++i) { std::print("{:5.7f},", (elements[i])); }
        std::println();
    }

    inline auto print_vector_int8(std::span<std::int8_t> elements, const std::string& title)
    {
        std::print("---------------------------------------------\n");
        std::print("{}\n", title);
        std::println();
        for (std::size_t i = 0; i < elements.size(); ++i) { std::print("{},", (elements[i])); }
        std::println();
    }
    inline auto print_vector_int32(std::span<std::int32_t> elements, const std::string& title)
    {
        std::print("---------------------------------------------\n");
        std::print("{}\n", title);
        std::println();
        for (std::size_t i = 0; i < elements.size(); ++i) { std::print("{},", (elements[i])); }
        std::println();
    }

    inline void align_memory_from_amx_RHS(
        basic::matrix_view<__bf16, row_major>& out,
        basic::matrix_view<__bf16, row_major>& mat)
    {

        // AMX_TILE_SIZE for rhs => 16 x 32
        const std::size_t LOADABLE_ROWS_INTO_AMX_TILE = 32;
        const std::size_t LOADABLE_COLS_INTO_AMX_TILE = 16;
        static auto AMX_TILE_SIZE                     = static_cast<const std::size_t>(16 * 32);

        // Split the matrix into AMX_TILE_SIZE tiles.
        const std::size_t num_tiled_rows =
            mat.capacity_row() / LOADABLE_ROWS_INTO_AMX_TILE; // Number of rows  in a tile
        const std::size_t num_tiled_cols =
            mat.capacity_col() / LOADABLE_COLS_INTO_AMX_TILE; // Number of columns in a tile
        std::size_t index = 0;
        for (std::size_t tile_row_index = 0; tile_row_index < num_tiled_rows; tile_row_index++)
        {
            auto mat_ptr = tile_row_index * AMX_TILE_SIZE * num_tiled_cols;
            for (std::size_t row_index = 0; row_index < 16; row_index += 1)
            {
                for (std::size_t tile_col_index = 0; tile_col_index < num_tiled_cols;
                     tile_col_index++)
                {
                    auto mat_ptr_int =
                        mat_ptr + (tile_col_index * AMX_TILE_SIZE) + (row_index * 32);
                    for (std::size_t col_index = 0; col_index < 32; col_index += 2)
                    {
                        out.data()[index++] = mat.data()[mat_ptr_int + col_index];
                    }
                }
                for (std::size_t tile_col_index = 0; tile_col_index < num_tiled_cols;
                     tile_col_index++)
                {
                    auto mat_ptr_int =
                        mat_ptr + (tile_col_index * AMX_TILE_SIZE) + (row_index * 32);

                    for (std::size_t col_index = 1; col_index < 32; col_index += 2)
                    {
                        out.data()[index++] = mat.data()[mat_ptr_int + col_index];
                    }
                }
            }
        }
    }

    inline auto align_memory_from_amx_RHS(tiled::matrix_view<__bf16, row_major, row_major> mat_in)
        -> tiled::matrix<__bf16, row_major, row_major>
    {
        auto result = tiled::matrix<__bf16, row_major, row_major>::construct_like(mat_in);

        for (std::size_t ti = 0; ti < result.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < result.vertical_tiles(); ++tj)
            {
                auto out = result.tile(ti, tj);
                auto mat = mat_in.tile(ti, tj);
                align_memory_from_amx_RHS(out, mat);
            }
        }

        return result;
    }
    inline auto align_memory_from_amx_RHS(tiled::row_row_major_numa_bf16& mat_in)
        -> tiled::matrix<__bf16, row_major, row_major>
    {
        auto result = tiled::matrix<__bf16, row_major, row_major>::construct_like(mat_in);

        for (std::size_t ti = 0; ti < result.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < result.vertical_tiles(); ++tj)
            {
                auto out = result.tile(ti, tj);
                auto mat = mat_in.tile(ti, tj);
                align_memory_from_amx_RHS(out, mat);
            }
        }

        return result;
    }

    inline void align_memory_from_amx_RHS(
        basic::matrix_view<int8_t, row_major>& out,
        basic::matrix_view<int8_t, row_major>& mat)
    {

        // AMX_TILE_SIZE for rhs => 16 x 32
        const std::size_t LOADABLE_ROWS_INTO_AMX_TILE = 64;
        const std::size_t LOADABLE_COLS_INTO_AMX_TILE = 16;
        static auto AMX_TILE_SIZE                     = static_cast<const std::size_t>(16 * 64);

        // Split the matrix into AMX_TILE_SIZE tiles.
        const std::size_t num_tiled_rows =
            mat.capacity_row() / LOADABLE_ROWS_INTO_AMX_TILE; // Number of rows  in a tile
        const std::size_t num_tiled_cols =
            mat.capacity_col() / LOADABLE_COLS_INTO_AMX_TILE; // Number of columns in a tile
        std::size_t index = 0;
        for (std::size_t tile_row_index = 0; tile_row_index < num_tiled_rows; tile_row_index++)
        {
            auto mat_ptr = tile_row_index * AMX_TILE_SIZE * num_tiled_cols;
            for (std::size_t row_index = 0; row_index < 16; row_index += 1)
            {
                for (std::size_t tile_col_index = 0; tile_col_index < num_tiled_cols;
                     tile_col_index++)
                {
                    auto mat_ptr_int =
                        mat_ptr + (tile_col_index * AMX_TILE_SIZE) + (row_index * 64);
                    for (std::size_t col_index = 0; col_index < 64; col_index += 4)
                    {
                        out.data()[index++] = mat.data()[mat_ptr_int + col_index];
                    }
                }
                for (std::size_t tile_col_index = 0; tile_col_index < num_tiled_cols;
                     tile_col_index++)
                {
                    auto mat_ptr_int =
                        mat_ptr + (tile_col_index * AMX_TILE_SIZE) + (row_index * 64);

                    for (std::size_t col_index = 1; col_index < 64; col_index += 4)
                    {
                        out.data()[index++] = mat.data()[mat_ptr_int + col_index];
                    }
                }
                for (std::size_t tile_col_index = 0; tile_col_index < num_tiled_cols;
                     tile_col_index++)
                {
                    auto mat_ptr_int =
                        mat_ptr + (tile_col_index * AMX_TILE_SIZE) + (row_index * 64);

                    for (std::size_t col_index = 2; col_index < 64; col_index += 4)
                    {
                        out.data()[index++] = mat.data()[mat_ptr_int + col_index];
                    }
                }
                for (std::size_t tile_col_index = 0; tile_col_index < num_tiled_cols;
                     tile_col_index++)
                {
                    auto mat_ptr_int =
                        mat_ptr + (tile_col_index * AMX_TILE_SIZE) + (row_index * 64);

                    for (std::size_t col_index = 3; col_index < 64; col_index += 4)
                    {
                        out.data()[index++] = mat.data()[mat_ptr_int + col_index];
                    }
                }
            }
        }
    }
    inline auto align_memory_from_amx_RHS(tiled::matrix_view<int8_t, row_major, row_major> mat_in)
        -> tiled::matrix<int8_t, row_major, row_major>
    {
        auto result = tiled::matrix<int8_t, row_major, row_major>::construct_like(mat_in);

        for (std::size_t ti = 0; ti < result.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < result.vertical_tiles(); ++tj)
            {
                auto out = result.tile(ti, tj);
                auto mat = mat_in.tile(ti, tj);
                align_memory_from_amx_RHS(out, mat);
            }
        }

        return result;
    }

    inline void print_amx_matrix(
        tiled::matrix_view<__bf16, row_major, row_major> m,
        std::string_view message) noexcept
    {

        const std::size_t max = 3;
        auto max_rows         = std::min(m.rows(), max);
        auto max_cols         = std::min(m.cols(), max);
        if (!message.empty()) { std::println("{}:", message); }

        auto realigned_mat = align_memory_from_amx_RHS(m);

        for (auto i : in_range({}, m.rows()))
        {
            if (i >= max_rows && i < m.rows() - max_rows && m.rows() > max_rows)
            {
                if (i == max_rows) { std::print("...\n"); }
                continue;
            }
            for (auto j : in_range({}, m.cols()))
            {
                if (j >= max_cols && j < m.cols() - max_cols && m.cols() > max_cols)
                {
                    if (j == max_cols) { std::print(" ... "); }
                    continue;
                }
                auto val = realigned_mat[i, j];
                std::print("{:10.5f} ", simd::dispatch::default_bf16_ops::scalar_to_float(val));
            }
            std::println();
        }
        std::println();
        std::print("[{},{}]\n", m.rows(), m.cols());
    }

    inline void
    print_amx_matrix(basic::matrix_view<__bf16, row_major> m, std::string_view message) noexcept
    {

        const std::size_t max = 3;
        auto max_rows         = std::min(m.rows(), max);
        auto max_cols         = std::min(m.cols(), max);
        if (!message.empty()) { std::println("{}:", message); }
        auto realigned_mat_ = basic::matrix<__bf16, row_major>::construct(m.rows(), m.cols());
        auto realigned_mat  = realigned_mat_->view();
        align_memory_from_amx_RHS(realigned_mat, m);

        for (auto i : in_range({}, m.rows()))
        {
            if (i >= max_rows && i < m.rows() - max_rows && m.rows() > max_rows)
            {
                if (i == max_rows) { std::print("...\n"); }
                continue;
            }
            for (auto j : in_range({}, m.cols()))
            {
                if (j >= max_cols && j < m.cols() - max_cols && m.cols() > max_cols)
                {
                    if (j == max_cols) { std::print(" ... "); }
                    continue;
                }
                auto val = realigned_mat[i, j];
                std::print("{:10.5f} ", simd::dispatch::default_bf16_ops::scalar_to_float(val));
            }
            std::println();
        }
        std::println();
        std::print("[{},{}]\n", m.rows(), m.cols());
    }

    inline void print_amx_matrix(
        tiled::matrix_view<int8_t, row_major, row_major> m,
        std::string_view message) noexcept
    {

        const std::size_t max = 3;
        auto max_rows         = std::min(m.rows(), max);
        auto max_cols         = std::min(m.cols(), max);
        if (!message.empty()) { std::println("{}:", message); }

        auto realigned_mat = align_memory_from_amx_RHS(m);

        for (auto i : in_range({}, m.rows()))
        {
            if (i >= max_rows && i < m.rows() - max_rows && m.rows() > max_rows)
            {
                if (i == max_rows) { std::print("...\n"); }
                continue;
            }
            for (auto j : in_range({}, m.cols()))
            {
                if (j >= max_cols && j < m.cols() - max_cols && m.cols() > max_cols)
                {
                    if (j == max_cols) { std::print(" ... "); }
                    continue;
                }
                auto val = realigned_mat[i, j];
                std::print("{} ", (val));
            }
            std::println();
        }
        std::println();
        std::print("[{},{}]\n", m.rows(), m.cols());
    }

} // namespace logging