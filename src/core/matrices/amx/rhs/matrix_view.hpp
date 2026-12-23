#pragma once

#include "../../basic/matrix_view.hpp"
#include "../../matrix_details.hpp"
#include "../../tiled/matrix.hpp"
#include "../../tiled/matrix_view.hpp"
#include "../hardware/tile_view.hpp"
#include "matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace amx::rhs {
    template <typename T, basic_layout LL1, basic_layout LL2>
    class matrix_view
    {
    public:
        using value_type     = T;
        using layout_level_1 = LL1;
        using layout_level_2 = LL2;
        using layout_level_3 = row_major;
        using size_type      = std::size_t;
        using csize_type     = const size_type;

    private:
        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

        template <typename Self, template <typename...> class Wrapper, typename... Args>
        using cc_wrapper_type = Wrapper<cc_value_type<Self>, Args...>;

        template <typename Self>
        using cc_tile_type =
            cc_wrapper_type<Self, tiled::matrix_view, layout_level_2, layout_level_3>;

    public:
        constexpr matrix_view(
            value_type* data_ptr,
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_view{ data_ptr, rows, cols, tile_rows, tile_cols }
        {
        }

        constexpr matrix_view(
            value_type* data_ptr,
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_view{ data_ptr, rows, cols, row_cap, col_cap, tile_rows, tile_cols }
        {
        }

        constexpr matrix_view(
            tiled::matrix_view<value_type, layout_level_1, layout_level_2> til_mat_view) noexcept
            : m_view(til_mat_view)
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(const matrix_view<U, layout_level_1, layout_level_2>& src) noexcept
            : m_view{ src.data_handle(), src.rows(), src.cols(), src.tile_rows(), src.tile_cols() }
        {
        }

        constexpr auto rows() const noexcept -> size_type { return m_view.rows(); }
        constexpr auto cols() const noexcept -> size_type { return m_view.cols(); }

        constexpr auto capacity_row() const noexcept -> size_type { return m_view.capacity_row(); }
        constexpr auto capacity_col() const noexcept -> size_type { return m_view.capacity_col(); }

        constexpr auto tile_rows() const noexcept -> size_type { return m_view.tile_rows(); }
        constexpr auto tile_cols() const noexcept -> size_type { return m_view.tile_cols(); }

        constexpr auto dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { rows(), cols() };
        }

        constexpr auto tile_dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { tile_rows(), tile_cols() };
        }

        constexpr auto all_dims() const noexcept
            -> std::tuple<size_type, size_type, size_type, size_type>
        {
            return { rows(), cols(), tile_rows(), tile_cols() };
        }

        constexpr auto horizontal_tiles() const noexcept -> size_type
        {
            return m_view.horizontal_tiles();
        }

        constexpr auto vertical_tiles() const noexcept -> size_type
        {
            return m_view.vertical_tiles();
        }

        constexpr auto data_handle() noexcept -> value_type* { return m_view.data_handle(); }
        constexpr auto data_handle() const noexcept -> const value_type*
        {
            return m_view.data_handle();
        }

        constexpr auto data() noexcept -> std::span<value_type>
        {
            return { data_handle(), rows() * cols() };
        }

        constexpr auto data() const noexcept -> std::span<const value_type>
        {
            return { data_handle(), rows() * cols() };
        }

        template <typename Self>
        constexpr auto tile(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_tile_type<Self>
        {
            auto til = std::forward<Self>(self).m_view.tile(ti, tj);
            return cc_tile_type<Self>{ til.data_handle(),
                                       til.rows(),
                                       til.cols(),
                                       subtile_rows,
                                       subtile_cols };
        }

        template <typename Self>
        constexpr auto tile_at(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> std::optional<cc_tile_type<Self>>
        {
            auto til = std::forward<Self>(self).m_view.tile_at(ti, tj);
            if (!til) { return {}; }
            return cc_tile_type<Self>{ til->data_handle(),
                                       til->rows(),
                                       til->cols(),
                                       subtile_rows,
                                       subtile_cols };
        }

        template <typename Self>
        constexpr auto operator[](this Self&& self, csize_type i, csize_type j) noexcept
            -> cc_value_type<Self>&
        {
            const auto&& [ti, tj, li, lj] = self.p_transformed_coordinates(i, j);
            tiled::matrix_view tile       = std::forward<Self>(self).tile(ti, tj);
            return tile[li, lj];
        }

        template <typename Self>
        constexpr auto tile_as_basic(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_wrapper_type<Self, basic::matrix_view, layout_level_2>
        {
            return std::forward<Self>(self).m_view.tile(ti, tj);
        }

        constexpr void align() noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, horizontal_tiles()))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    basic::matrix_view til = tile_as_basic(ti, tj);
                    p_align_basic_to_amx_tile_depr(til);
                }
            }
        }

        constexpr void
        align(tiled::matrix_view<value_type, layout_level_2, layout_level_3> out) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, horizontal_tiles()))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    basic::matrix_view input_tile  = tile_as_basic(ti, tj);
                    basic::matrix_view output_tile = out.tile(ti, tj);
                    p_align_basic_to_amx_tile(output_tile, input_tile);
                }
            }
        }
        constexpr void align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out,
            std::size_t merged_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            align(out, 0, merged_tile_index, tiles_to_copy);
        }

        void align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out,
            std::size_t src_tile_index,
            std::size_t merged_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
#pragma omp parallel for num_threads(model_planner::max_threads)
            for (auto ti = 0; ti < tiles_to_copy; ++ti)
            {
                for (auto tj = 0; tj < vertical_tiles(); ++tj)
                {
                    basic::matrix_view input_tile  = tile_as_basic(ti + src_tile_index, tj);
                    basic::matrix_view output_tile = out.tile(ti + merged_tile_index, tj);
                    p_align_basic_to_amx_tile(output_tile, input_tile);
                }
            }
        }

        /** Column-window variant: copy only source column tile src_col_tile into
            dst column tile out_col_tile. Lets one column tile (a KV head) land
            in a destination that holds fewer column tiles than the source. */
        void align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out,
            std::size_t src_tile_index,
            std::size_t merged_tile_index,
            std::size_t tiles_to_copy,
            std::size_t src_col_tile,
            std::size_t out_col_tile) noexcept
            requires(sizeof(value_type) <= 4)
        {
#pragma omp parallel for num_threads(model_planner::max_threads)
            for (auto ti = 0; ti < tiles_to_copy; ++ti)
            {
                basic::matrix_view input_tile  = tile_as_basic(ti + src_tile_index, src_col_tile);
                basic::matrix_view output_tile = out.tile(ti + merged_tile_index, out_col_tile);
                p_align_basic_to_amx_tile(output_tile, input_tile);
            }
        }

        constexpr void transpose_and_align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, horizontal_tiles()))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    basic::matrix_view input_tile  = tile_as_basic(ti, tj);
                    basic::matrix_view output_tile = out.tile(tj, ti);
                    p_align_basic_to_amx_tile_transposed(output_tile, input_tile);
                }
            }
        }
        constexpr void transpose_and_align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            transpose_and_align(out, 0, merge_tile_index, tiles_to_copy);
        }

        void transpose_and_align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
#pragma omp parallel for num_threads(model_planner::max_threads)
            for (auto ti = 0; ti < tiles_to_copy; ++ti)
            {
                for (auto tj = 0; tj < vertical_tiles(); ++tj)
                {
                    basic::matrix_view input_tile  = tile_as_basic(ti + src_tile_index, tj);
                    basic::matrix_view output_tile = out.tile(tj, ti + merge_tile_index);
                    p_align_basic_to_amx_tile_transposed(output_tile, input_tile);
                }
            }
        }

        /** Column-window variant: transpose only source column tile src_col_tile
            into dst row tile out_row_tile. Lets one column tile (a KV head) land
            in a destination that holds fewer row tiles than the source has
            column tiles. */
        void transpose_and_align(
            tiled::matrix_view<value_type, layout_level_2, layout_level_3> out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy,
            std::size_t src_col_tile,
            std::size_t out_row_tile) noexcept
            requires(sizeof(value_type) <= 4)
        {
#pragma omp parallel for num_threads(model_planner::max_threads)
            for (auto ti = 0; ti < tiles_to_copy; ++ti)
            {
                basic::matrix_view input_tile  = tile_as_basic(ti + src_tile_index, src_col_tile);
                basic::matrix_view output_tile = out.tile(out_row_tile, ti + merge_tile_index);
                p_align_basic_to_amx_tile_transposed(output_tile, input_tile);
            }
        }

        template <typename Self>
        constexpr void update_column(
            this Self&& self,
            std::span<__bf16> column,
            std::size_t column_index,
            std::size_t horizontal_tile_index)
        {
            const auto&& [ti, tj, li, lj] = self.p_transformed_coordinates(0, column_index);
            auto til = std::forward<Self>(self).m_view.tile(horizontal_tile_index, tj);
            self.p_update_column(til, column, lj);
        }

        template <typename Self>
        constexpr void update_row(
            this Self&& self,
            std::span<__bf16> row,
            std::size_t row_index,
            std::size_t vertical_tile_index)
        {
            const auto&& [ti, tj, li, lj] = self.p_transformed_coordinates(row_index, 0);
            auto til = std::forward<Self>(self).m_view.tile(ti, vertical_tile_index);
            self.p_update_row(til, row, li);
        }

    private:
        constexpr void p_align_basic_to_amx_tile_depr(
            basic::matrix_view<value_type, layout_level_2> bas_mat) noexcept
        {
            namespace stdrv = std::ranges::views;
            auto til_mat =
                *tiled::matrix<value_type, layout_level_2, layout_level_3>::construct_from(
                    bas_mat,
                    subtile_rows,
                    subtile_cols);
            for (auto ti : stdrv::iota(size_type{}, til_mat.horizontal_tiles()))
            {
                for (auto tj : stdrv::iota(size_type{}, til_mat.vertical_tiles()))
                {
                    basic::matrix_view til = til_mat.tile(ti, tj);
                    p_align_basic_to_amx_hardware(til);
                }
            }
            std::ranges::copy(til_mat.data(), bas_mat.data_handle());
        }

        constexpr void
        p_align_basic_to_amx_hardware(basic::matrix_view<value_type, layout_level_3> mat) noexcept
        {
            namespace stdrv           = std::ranges::views;
            const auto&& [rows, cols] = mat.dims();
            std::vector<value_type> data(rows * cols);
            size_type index{};
            if constexpr (sizeof(value_type) == 2)
            {
                for (auto i : stdrv::iota(size_type{}, rows) | stdrv::stride(2))
                {
                    for (auto j : stdrv::iota(size_type{}, cols))
                    {
                        data[index++] = mat[i + 0, j];
                        data[index++] = mat[i + 1, j];
                    }
                }
            }
            if constexpr (sizeof(value_type) == 1)
            {
                for (auto i : stdrv::iota(size_type{}, rows) | stdrv::stride(4))
                {
                    for (auto j : stdrv::iota(size_type{}, cols))
                    {
                        data[index++] = mat[i + 0, j];
                        data[index++] = mat[i + 1, j];
                        data[index++] = mat[i + 2, j];
                        data[index++] = mat[i + 3, j];
                    }
                }
            }
            if constexpr (sizeof(value_type) == 4)
            {
                for (auto i : stdrv::iota(size_type{}, rows))
                {
                    for (auto j : stdrv::iota(size_type{}, cols)) { data[index++] = mat[i, j]; }
                }
            }
            std::ranges::copy(data, mat.data_handle());
        }

        constexpr auto p_transformed_coordinates(csize_type i, csize_type j) const noexcept
            -> std::tuple<size_type, size_type, size_type, size_type>
        {
            csize_type ti = i / tile_rows();
            csize_type tj = j / tile_cols();
            csize_type li = i % tile_rows();
            csize_type lj = j % tile_cols();
            return { ti, tj, li, lj };
        }

        constexpr void p_align_basic_to_amx_tile(
            basic::matrix_view<value_type, layout_level_2> out,
            basic::matrix_view<value_type, layout_level_2> input_matrix)
        {
            // AMX_TILE_SIZE for rhs => 32 x16
            const std::size_t LOADABLE_ROWS_INTO_AMX_TILE = 32;
            const std::size_t LOADABLE_COLS_INTO_AMX_TILE = 16;

            // Split the matrix into AMX_TILE_SIZE tiles.
            const std::size_t num_tiled_horizontals = std::ceil(
                (float)out.rows() / (float)LOADABLE_ROWS_INTO_AMX_TILE); // Number of tile rows
            const std::size_t num_tile_verticals = std::ceil(
                (float)out.cols() / (float)LOADABLE_COLS_INTO_AMX_TILE); // Number of tile columns
            const std::size_t num_tile_verticals_out_mat =
                std::ceil((float)out.capacity_col() / (float)LOADABLE_COLS_INTO_AMX_TILE);

            for (std::size_t tile_row_index = 0; tile_row_index < num_tiled_horizontals;
                 ++tile_row_index)
            {
                for (std::size_t tile_col_index = 0; tile_col_index < num_tile_verticals;
                     ++tile_col_index)
                {
                    const std::size_t tile_position =
                        (tile_row_index * num_tile_verticals_out_mat * AMX_TILE_SIZE_BF16) +
                        (tile_col_index * AMX_TILE_SIZE_BF16); // Place tiles in Row Major

                    // 1-D memory layout for a single tile(column-major with row-pairs);
                    for (std::size_t row_index = 0; row_index < LOADABLE_ROWS_INTO_AMX_TILE;
                         ++row_index)
                    {
                        for (std::size_t col_index = 0; col_index < LOADABLE_COLS_INTO_AMX_TILE;
                             ++col_index)
                        {
                            const std::size_t data_position = p_get_index_mapping(
                                row_index,
                                col_index,
                                LOADABLE_COLS_INTO_AMX_TILE);

                            out.data()[tile_position + data_position] = input_matrix
                                [(row_index + (tile_row_index * LOADABLE_ROWS_INTO_AMX_TILE)),
                                 (col_index + (tile_col_index * LOADABLE_COLS_INTO_AMX_TILE))];
                        }
                    }
                }
            }
        }

        constexpr auto p_align_basic_to_amx_tile_transposed(
            basic::matrix_view<value_type, layout_level_2> out,
            basic::matrix_view<value_type, layout_level_2> input_matrix)
        {
            // AMX_TILE_SIZE for rhs => 32 x16
            const std::size_t LOADABLE_ROWS_INTO_AMX_TILE = 32;
            const std::size_t LOADABLE_COLS_INTO_AMX_TILE = 16;

            // Split the matrix into AMX_TILE_SIZE tiles.
            const std::size_t num_tiled_horizontals = std::ceil(
                (float)out.rows() / (float)LOADABLE_ROWS_INTO_AMX_TILE); // Number of tile rows
            const std::size_t num_tile_verticals = std::ceil(
                (float)out.cols() / (float)LOADABLE_COLS_INTO_AMX_TILE); // Number of tile columns
            const std::size_t num_tile_verticals_out_mat =
                std::ceil((float)out.capacity_col() / (float)LOADABLE_COLS_INTO_AMX_TILE);

            for (std::size_t tile_row_index = 0; tile_row_index < num_tiled_horizontals;
                 ++tile_row_index)
            {
                for (std::size_t tile_col_index = 0; tile_col_index < num_tile_verticals;
                     ++tile_col_index)
                {
                    const std::size_t tile_position =
                        (tile_row_index * num_tile_verticals_out_mat * AMX_TILE_SIZE_BF16) +
                        (tile_col_index * AMX_TILE_SIZE_BF16); // Place tiles in Row Major

                    // 1-D memory layout for a single tile(column-major with row-pairs);
                    for (std::size_t row_index = 0; row_index < LOADABLE_ROWS_INTO_AMX_TILE;
                         ++row_index)
                    {
                        for (std::size_t col_index = 0; col_index < LOADABLE_COLS_INTO_AMX_TILE;
                             ++col_index)
                        {
                            const std::size_t data_position = p_get_index_mapping(
                                row_index,
                                col_index,
                                LOADABLE_COLS_INTO_AMX_TILE);

                            out.data()[tile_position + data_position] = input_matrix
                                [(col_index + (tile_col_index * LOADABLE_COLS_INTO_AMX_TILE)),
                                 (row_index + (tile_row_index * LOADABLE_ROWS_INTO_AMX_TILE))];
                        }
                    }
                }
            }
        }

        constexpr auto
        p_get_index_mapping(std::size_t row_index, std::size_t col_index, std::size_t columns = 16)
            -> std::size_t
        {
            const std::size_t row_idx_base = (row_index / 2) * 2;
            return (row_idx_base * columns) + (col_index * 2) + (row_index % 2);
        }

        constexpr auto p_update_column(
            basic::matrix_view<value_type, layout_level_2> mat,
            std::span<__bf16> column,
            std::size_t column_index)
        {
            const std::size_t LOADABLE_ROWS_INTO_AMX_TILE = 32;
            const std::size_t LOADABLE_COLS_INTO_AMX_TILE = 16;
            const std::size_t num_tiled_horizontals       = std::ceil(
                (float)mat.capacity_row() /
                (float)LOADABLE_ROWS_INTO_AMX_TILE); // Number of tile rows
            const std::size_t num_tile_verticals = std::ceil(
                (float)mat.capacity_col() /
                (float)LOADABLE_COLS_INTO_AMX_TILE); // Number of tile columns

            for (std::size_t tile_row_index = 0; tile_row_index < num_tiled_horizontals;
                 ++tile_row_index)
            {
                auto tile_col_index = column_index / LOADABLE_COLS_INTO_AMX_TILE;
                const std::size_t tile_position =
                    (tile_row_index * num_tile_verticals * AMX_TILE_SIZE_BF16) +
                    ((tile_col_index)*AMX_TILE_SIZE_BF16); // Place tiles in Row Major

                // 1-D memory layout for a single tile(column-major with row-pairs);
                for (std::size_t row_index = 0; row_index < LOADABLE_ROWS_INTO_AMX_TILE;
                     ++row_index)
                {
                    // Attaching only 1 column
                    auto col_index = column_index % LOADABLE_COLS_INTO_AMX_TILE;
                    const std::size_t data_position =
                        p_get_index_mapping(row_index, col_index, LOADABLE_COLS_INTO_AMX_TILE);

                    mat.data()[tile_position + data_position] =
                        column[(row_index + (tile_row_index * LOADABLE_ROWS_INTO_AMX_TILE))];
                }
            }
        }

        constexpr auto p_update_row(
            basic::matrix_view<value_type, layout_level_2> mat,
            std::span<__bf16> row,
            std::size_t row_index_input)
        {
            const std::size_t LOADABLE_ROWS_INTO_AMX_TILE = 32;
            const std::size_t LOADABLE_COLS_INTO_AMX_TILE = 16;

            // Split the matrix into AMX_TILE_SIZE tiles.
            const std::size_t num_tiled_horizontals = std::ceil(
                (float)mat.capacity_row() /
                (float)LOADABLE_ROWS_INTO_AMX_TILE); // Number of tile rows
            const std::size_t num_tile_verticals = std::ceil(
                (float)mat.capacity_col() /
                (float)LOADABLE_COLS_INTO_AMX_TILE); // Number of tile columns

            {
                auto tile_row_index = row_index_input / LOADABLE_ROWS_INTO_AMX_TILE;
                for (std::size_t tile_col_index = 0; tile_col_index < num_tile_verticals;
                     ++tile_col_index)
                {
                    const std::size_t tile_position =
                        (tile_row_index * num_tile_verticals * AMX_TILE_SIZE_BF16) +
                        (tile_col_index * AMX_TILE_SIZE_BF16); // Place tiles in Row Major

                    // 1-D memory layout for a single tile(column-major with row-pairs);

                    {
                        auto row_index = row_index_input % LOADABLE_ROWS_INTO_AMX_TILE;
                        for (std::size_t col_index = 0; col_index < LOADABLE_COLS_INTO_AMX_TILE;
                             ++col_index)
                        {
                            const std::size_t data_position = p_get_index_mapping(
                                row_index,
                                col_index,
                                LOADABLE_COLS_INTO_AMX_TILE);

                            mat.data()[tile_position + data_position] =
                                row[(col_index + (tile_col_index * LOADABLE_COLS_INTO_AMX_TILE))];
                        }
                    }
                }
            }
        }

    public:
        static constexpr size_type subtile_rows = amx::hardware::dimensions<value_type>::COLS;
        static constexpr size_type subtile_cols = amx::hardware::dimensions<value_type>::ROWS;
        static constexpr std::size_t AMX_TILE_SIZE_BF16 = static_cast<const std::size_t>(16 * 32);

    private:
        tiled::matrix_view<value_type, layout_level_1, layout_level_2> m_view;
    };

    template <typename T, basic_layout E, basic_layout I>
    matrix_view(matrix<T, E, I>&) -> matrix_view<T, E, I>;

    template <typename T, basic_layout E, basic_layout I>
    matrix_view(const matrix<T, E, I>&) -> matrix_view<const T, E, I>;

    template <typename T, basic_layout E, basic_layout I>
    matrix_view(tiled::matrix_view<T, E, I>) -> matrix_view<T, E, I>;

} // namespace amx::rhs