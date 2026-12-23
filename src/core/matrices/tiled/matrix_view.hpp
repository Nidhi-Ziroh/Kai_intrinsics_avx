#pragma once

#include "../../utils/utils.hpp"
#include "../basic/matrix_view.hpp"
#include "../matrix_details.hpp"
#include "core/simd/dispatcher.hpp"
#include "matrix.hpp"
#include "span_vector.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace tiled {
    template <typename T, basic_layout E, basic_layout I>
    class matrix_view
    {
    public:
        using value_type      = T;
        using ext_layout      = E;
        using int_layout      = I;
        using size_type       = std::size_t;
        using csize_type      = const size_type;
        using self_type       = matrix_view<value_type, ext_layout, int_layout>;
        using const_self_type = matrix_view<const value_type, ext_layout, int_layout>;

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
        using cc_tile_type = cc_wrapper_type<Self, basic::matrix_view, int_layout>;

    public:
        constexpr matrix_view() noexcept = default;

        constexpr matrix_view(
            value_type* data,
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_data_ptr(data),
              m_rows(rows),
              m_cols(cols),
              m_row_cap(rows),
              m_col_cap(cols),
              m_tile_rows(tile_rows),
              m_tile_cols(tile_cols)
        {
        }

        constexpr matrix_view(
            value_type* data,
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_data_ptr(data),
              m_rows(rows),
              m_cols(cols),
              m_row_cap(row_cap),
              m_col_cap(col_cap),
              m_tile_rows(tile_rows),
              m_tile_cols(tile_cols)
        {
        }

        template <typename U, template <typename...> class C, class A>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(tiled::matrix<U, ext_layout, int_layout, C, A>& m) noexcept
            : m_data_ptr(m.data_handle()),
              m_rows(m.rows()),
              m_cols(m.cols()),
              m_row_cap(m.capacity_row()),
              m_col_cap(m.capacity_col()),
              m_tile_rows(m.tile_rows()),
              m_tile_cols(m.tile_cols())
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(const tiled::matrix<U, ext_layout, int_layout>& m) noexcept
            : m_data_ptr(m.data_handle()),
              m_rows(m.rows()),
              m_cols(m.cols()),
              m_row_cap(m.capacity_row()),
              m_col_cap(m.capacity_col()),
              m_tile_rows(m.tile_rows()),
              m_tile_cols(m.tile_cols())
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(const tiled::matrix_view<U, ext_layout, int_layout>& src) noexcept
            : m_data_ptr(src.data_handle()),
              m_rows(src.rows()),
              m_cols(src.cols()),
              m_row_cap(src.capacity_row()),
              m_col_cap(src.capacity_col()),
              m_tile_rows(src.tile_rows()),
              m_tile_cols(src.tile_cols())
        {
        }

        constexpr auto rows() const noexcept -> size_type { return m_rows; }
        constexpr auto cols() const noexcept -> size_type { return m_cols; }

        constexpr auto capacity_row() const noexcept -> size_type { return m_row_cap; }
        constexpr auto capacity_col() const noexcept -> size_type { return m_col_cap; }

        constexpr auto tile_rows() const noexcept -> size_type { return m_tile_rows; }
        constexpr auto tile_cols() const noexcept -> size_type { return m_tile_cols; }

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
            return ceil_divide(rows(), tile_rows());
        }

        constexpr auto vertical_tiles() const noexcept -> size_type
        {
            return ceil_divide(cols(), tile_cols());
        }

        constexpr auto capacity_horizontal_tiles() const noexcept -> size_type
        {
            return capacity_row() / tile_rows();
        }

        constexpr auto capacity_vertical_tiles() const noexcept -> size_type
        {
            return capacity_col() / tile_cols();
        }

        constexpr auto data_size() const noexcept -> size_type { return rows() * cols(); }
        constexpr auto tile_area() const noexcept -> size_type { return tile_rows() * tile_cols(); }

        constexpr auto data_handle() noexcept -> value_type* { return m_data_ptr; }
        constexpr auto data_handle() const noexcept -> const value_type* { return m_data_ptr; }

        template <typename Self>
        constexpr auto data(this Self&& self) noexcept -> std::span<cc_value_type<Self>>
        {
            return { std::forward<Self>(self).data_handle(), self.data_size() };
        }

        template <typename Self>
        constexpr auto operator[](this Self&& self, csize_type i, csize_type j) noexcept
            -> cc_value_type<Self>&
        {
            csize_type index = self.p_flat_index(i, j);
            return std::forward<Self>(self).data_handle()[index];
        }

        template <typename Self>
        constexpr auto at(this Self&& self, csize_type i, csize_type j) noexcept
            -> std::optional<cc_wrapper_type<Self, std::reference_wrapper>>
        {
            if (i >= self.rows() || j >= self.cols()) { return {}; }
            csize_type index = self.p_flat_index(i, j);
            if (index >= self.data_size()) { return {}; }
            return std::forward<Self>(self).data_handle()[index];
        }

        template <typename Self>
        constexpr auto tile(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_tile_type<Self>
        {
            csize_type offset = self.p_tile_index(ti, tj) * self.tile_area();
            return { &std::forward<Self>(self).data_handle()[offset],
                     self.tile_rows(),
                     self.tile_cols() };
        }

        template <typename Self>
        constexpr auto tile_at(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> std::optional<cc_tile_type<Self>>
        {
            if (ti >= self.vertical_tiles() || tj >= self.horizontal_tiles()) { return {}; }
            csize_type offset = self.p_tile_index(ti, tj) * self.tile_area();
            return cc_tile_type<Self>{ &std::forward<Self>(self).data_handle()[offset],
                                       self.tile_rows(),
                                       self.tile_cols() };
        }

        template <typename Self>
        constexpr auto ith_row(this Self&& self, csize_type i) noexcept
            -> span_vector<cc_value_type<Self>>
            requires(std::is_same_v<int_layout, row_major>)
        {
            auto row = span_vector<cc_value_type<Self>>::reserve(
                self.horizontal_tiles(),
                self.tile_cols());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(i, 0);
            for (size_type tj = 0; tj < self.horizontal_tiles(); ++tj)
            {
                auto tile = std::forward<Self>(self).tile(ti, tj);
                auto trow = tile.ith_row(li);
                row.push_back(trow);
            }
            return row;
        }

        template <typename Self>
        constexpr auto jth_col(this Self&& self, csize_type j) noexcept
            -> span_vector<cc_value_type<Self>>
            requires(std::is_same_v<int_layout, col_major>)
        {
            auto col =
                span_vector<cc_value_type<Self>>::reserve(self.vertical_tiles(), self.tile_rows());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(0, j);
            for (size_type ti = 0; ti < self.vertical_tiles(); ++ti)
            {
                auto tile = std::forward<Self>(self).tile(ti, tj);
                auto tcol = tile.jth_col(lj);
                col.push_back(tcol);
            }
            return col;
        }

        template <typename Self>
        constexpr auto ith_row_at(this Self&& self, csize_type i) noexcept
            -> std::optional<span_vector<cc_value_type<Self>>>
            requires(std::is_same_v<int_layout, row_major>)
        {
            auto row = span_vector<cc_value_type<Self>>::reserve(
                self.horizontal_tiles(),
                self.tile_cols());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(i, 0);
            for (size_type tj = 0; tj < self.horizontal_tiles(); ++tj)
            {
                auto tile = std::forward<Self>(self).tile_at(ti, tj);
                if (!tile) { return {}; }
                auto trow = tile->ith_row_at(li);
                if (!trow) { return {}; }
                row.push_back(*trow);
            }
            return row;
        }

        template <typename Self>
        constexpr auto jth_col_at(this Self&& self, csize_type j) noexcept
            -> std::optional<span_vector<cc_value_type<Self>>>
            requires(std::is_same_v<int_layout, col_major>)
        {
            auto col =
                span_vector<cc_value_type<Self>>::reserve(self.vertical_tiles(), self.tile_rows());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(0, j);
            for (size_type ti = 0; ti < self.vertical_tiles(); ++ti)
            {
                auto tile = std::forward<Self>(self).tile_at(ti, tj);
                if (!tile) { return {}; }
                auto tcol = tile->jth_col_at(lj);
                if (!tcol) { return {}; }
                col.push_back(*tcol);
            }
            return col;
        }

        template <basic_layout L, typename Self>
        constexpr auto as_basic(this Self&& self) noexcept
            -> cc_wrapper_type<Self, basic::matrix_view, L>
        {
            return { std::forward<Self>(self).data_handle(), self.rows(), self.cols() };
        }

        /**
         * @brief Returns a lazy range view over all tiles in this matrix for read only purpose.
         * @warning iteration may involve extra indirection and lambda call overhead compared to a
         * manual loop, (especially at @c -O0 ), consider benchmarking.
         *
         * @return range of basic::matrix_view
         */
        constexpr auto tiles_as_range() const noexcept
        {
            const auto vtiles = horizontal_tiles();
            const auto htiles = vertical_tiles();
            if constexpr (std::is_same_v<ext_layout, row_major>)
            {
                return std::ranges::views::iota(size_type{}, vtiles) |
                       std::ranges::views::transform(
                           [this, htiles](size_type ti)
                           {
                               return std::ranges::views::iota(size_type{}, htiles) |
                                      std::ranges::views::transform(
                                          [this, ti](size_type tj)
                                          {
                                              return this->tile(ti, tj);
                                          });
                           }) |
                       std::ranges::views::join;
            }
            else
            {
                return std::ranges::views::iota(size_type{}, htiles) |
                       std::ranges::views::transform(
                           [this, vtiles](size_type tj)
                           {
                               return std::ranges::views::iota(size_type{}, vtiles) |
                                      std::ranges::views::transform(
                                          [this, tj](size_type ti)
                                          {
                                              return this->tile(ti, tj);
                                          });
                           }) |
                       std::ranges::views::join;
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
            auto til = std::forward<Self>(self).tile(horizontal_tile_index, tj);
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
            auto til = std::forward<Self>(self).tile(ti, vertical_tile_index);
            self.p_update_row(til, row, li);
        }

        // Row-major counterparts of update_column / update_row.
        //
        // The two above address the row-pair-interleaved layout that the AVX-512
        // dpbf16 kernels consume (see p_get_index_mapping). A backend holding the
        // cache row-major -- SVE2, or x86 without AMX-BF16 and AVX512-BF16 -- must
        // not use them: the interleaved index mapping would scatter each element
        // to the wrong slot. These write straight through instead.
        template <typename Self>
        constexpr void update_column_linear(
            this Self&& self,
            std::span<__bf16> column,
            std::size_t column_index,
            std::size_t horizontal_tile_index)
        {
            const auto&& [ti, tj, li, lj] = self.p_transformed_coordinates(0, column_index);
            auto til = std::forward<Self>(self).tile(horizontal_tile_index, tj);
            self.p_update_column_linear(til, column, lj);
        }

        template <typename Self>
        constexpr void update_row_linear(
            this Self&& self,
            std::span<__bf16> row,
            std::size_t row_index,
            std::size_t vertical_tile_index)
        {
            const auto&& [ti, tj, li, lj] = self.p_transformed_coordinates(row_index, 0);
            auto til                      = std::forward<Self>(self).tile(ti, vertical_tile_index);
            self.p_update_row_linear(til, row, li);
        }

    private:
        constexpr auto p_global_to_tile(csize_type i, csize_type j) const noexcept
            -> std::tuple<size_type, size_type, size_type, size_type>
        {
            csize_type tr = tile_rows();
            csize_type tc = tile_cols();
            csize_type ti = i / tr;
            csize_type tj = j / tc;
            csize_type li = i % tr;
            csize_type lj = j % tc;
            return { ti, tj, li, lj };
        }

        constexpr auto p_tile_index(csize_type ti, csize_type tj) const noexcept -> size_type
        {
            if constexpr (std::is_same_v<ext_layout, row_major>)
            {
                return (ti * capacity_vertical_tiles()) + tj;
            }
            else
            {
                return (tj * capacity_horizontal_tiles()) + ti;
            }
        }

        constexpr auto p_index_wrt_tile(csize_type li, csize_type lj) const noexcept -> size_type
        {
            if constexpr (std::is_same_v<int_layout, row_major>) { return (li * tile_cols()) + lj; }
            else
            {
                return (lj * tile_rows()) + li;
            }
        }

        constexpr auto p_flat_index(csize_type i, csize_type j) const noexcept -> size_type
        {
            const auto [ti, tj, li, lj] = p_global_to_tile(i, j);
            const auto tile_index       = p_tile_index(ti, tj);
            const auto offset           = tile_index * tile_area();
            const auto index            = offset + p_index_wrt_tile(li, lj);
            return index;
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

        constexpr auto
        p_get_index_mapping(std::size_t row_index, std::size_t col_index, std::size_t columns)
            -> std::size_t
        {
#ifdef __AVX512BF16__
            if (simd::dispatch::kHasAvx512Bf16)
            {
                const std::size_t row_idx_base = (row_index / 2) * 2;
                return (row_idx_base * columns) + (col_index * 2) + (row_index % 2);
            }
#endif
            return (row_index * columns) + col_index;
        }

        /// Plain row-major position, as opposed to p_get_index_mapping's
        /// row-pair interleave.
        static constexpr auto
        p_get_index_mapping_linear(std::size_t row_index, std::size_t col_index,
                                   std::size_t columns) -> std::size_t
        {
            return (row_index * columns) + col_index;
        }

        constexpr auto p_update_column_linear(
            basic::matrix_view<value_type, ext_layout> mat,
            std::span<__bf16> column,
            std::size_t column_index)
        {
            for (std::size_t row_index = 0; row_index < mat.rows(); ++row_index)
            {
                const std::size_t data_position =
                    p_get_index_mapping_linear(row_index, column_index, mat.cols());

                mat.data()[data_position] = column[(row_index)];
            }
        }

        constexpr auto p_update_row_linear(
            basic::matrix_view<value_type, ext_layout> mat,
            std::span<__bf16> row,
            std::size_t row_index)
        {
            for (std::size_t col_index = 0; col_index < mat.cols(); ++col_index)
            {
                const std::size_t data_position =
                    p_get_index_mapping_linear(row_index, col_index, mat.cols());

                mat.data()[data_position] = row[(col_index)];
            }
        }

        constexpr auto p_update_column(
            basic::matrix_view<value_type, ext_layout> mat,
            std::span<__bf16> column,
            std::size_t column_index)
        {
            for (std::size_t row_index = 0; row_index < mat.rows(); ++row_index)
            {
                // Attaching only 1 column
                const std::size_t data_position =
                    p_get_index_mapping(row_index, column_index, mat.cols());

                mat.data()[data_position] = column[(row_index)];
            }
        }

        constexpr auto p_update_row(
            basic::matrix_view<value_type, ext_layout> mat,
            std::span<__bf16> row,
            std::size_t row_index)
        {
            for (std::size_t col_index = 0; col_index < mat.cols(); ++col_index)
            {
                // Attaching only 1 row
                const std::size_t data_position =
                    p_get_index_mapping(row_index, col_index, mat.cols());

                mat.data()[data_position] = row[(col_index)];
            }
        }


    private:
        value_type* m_data_ptr{};
        size_type m_rows{};
        size_type m_cols{};
        size_type m_row_cap{};
        size_type m_col_cap{};
        size_type m_tile_rows{};
        size_type m_tile_cols{};
    };

    template <typename T, basic_layout E, basic_layout I>
    matrix_view(matrix<T, E, I>&) -> matrix_view<T, E, I>;

    template <typename T, basic_layout E, basic_layout I>
    matrix_view(const matrix<T, E, I>&) -> matrix_view<const T, E, I>;

    static_assert(
        matrix_kind<matrix_view<int, row_major, col_major>>,
        "matrix_view must satisfy the matrix requirements");

    static_assert(
        matrix_kind<matrix_view<__bf16, col_major, row_major>>,
        "matrix_view must satisfy the matrix requirements");

    static_assert(
        tile_matrix_kind<matrix_view<int, row_major, col_major>>,
        "matrix_view must satisfy the tile matrix requirements");

    static_assert(
        tile_matrix_kind<matrix_view<__bf16, col_major, row_major>>,
        "matrix_view must satisfy the tile matrix requirements");

} // namespace tiled