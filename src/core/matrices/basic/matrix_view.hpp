#pragma once

#include "../matrix_details.hpp"
#include "matrix.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace basic {
    template <typename T, basic_layout L>
    class matrix_view
    {
    public:
        using value_type  = T;
        using layout_type = L;
        using size_type   = std::size_t;
        using csize_type  = const size_type;

    private:
        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

        template <typename Self, template <typename...> class Wrapper, typename... Args>
        using cc_return_type = Wrapper<cc_value_type<Self>, Args...>;

        template <typename Self>
        using cc_self_type = matrix_view<cc_value_type<Self>, layout_type>;

    public:
        constexpr matrix_view() noexcept = default;

        constexpr matrix_view(value_type* data_ptr, csize_type rows, csize_type cols) noexcept
            : m_data_ptr(data_ptr), m_rows(rows), m_cols(cols), m_row_cap(rows), m_col_cap(cols)
        {
        }

        constexpr matrix_view(
            value_type* data_ptr,
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap) noexcept
            : m_data_ptr(data_ptr),
              m_rows(rows),
              m_cols(cols),
              m_row_cap(row_cap),
              m_col_cap(col_cap)
        {
        }

        template <typename U, template <typename...> class C, class A>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(matrix<U, layout_type, C, A>& matrix) noexcept
            : m_data_ptr(matrix.data_handle()),
              m_rows(matrix.rows()),
              m_cols(matrix.cols()),
              m_row_cap(matrix.capacity_row()),
              m_col_cap(matrix.capacity_col())
        {
        }

        template <typename U, template <typename...> class C, class A>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(const matrix<U, layout_type, C, A>& matrix) noexcept
            : m_data_ptr(matrix.data_handle()),
              m_rows(matrix.rows()),
              m_cols(matrix.cols()),
              m_row_cap(matrix.capacity_row()),
              m_col_cap(matrix.capacity_col())
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(const matrix_view<U, layout_type>& src) noexcept
            : m_data_ptr(src.data_handle()),
              m_rows(src.rows()),
              m_cols(src.cols()),
              m_row_cap(src.capacity_row()),
              m_col_cap(src.capacity_col())
        {
        }

        constexpr auto rows() const noexcept -> size_type { return m_rows; }
        constexpr auto cols() const noexcept -> size_type { return m_cols; }

        constexpr auto dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { rows(), cols() };
        }

        constexpr auto capacity_row() const noexcept -> size_type { return m_row_cap; }
        constexpr auto capacity_col() const noexcept -> size_type { return m_col_cap; }

        constexpr auto data_size() const noexcept -> size_type { return rows() * cols(); }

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
            csize_type index = self.p_linear_index(i, j);
            return std::forward<Self>(self).data_handle()[index];
        }

        template <typename Self>
        constexpr auto at(this Self&& self, csize_type i, csize_type j) noexcept
            -> std::optional<cc_return_type<Self, std::reference_wrapper>>
        {
            if (i >= self.rows() || j >= self.cols()) { return {}; }
            return std::ref(std::forward<Self>(self)[i, j]);
        }

        template <typename Self>
        constexpr auto ith_row(this Self&& self, csize_type i) noexcept
            -> std::span<cc_value_type<Self>>
            requires(std::is_same_v<layout_type, row_major>)
        {
            auto start = self.p_linear_index(i, 0);
            return { &std::forward<Self>(self).data_handle()[start], self.p_line_length() };
        }

        template <typename Self>
        constexpr auto jth_col(this Self&& self, csize_type j) noexcept
            -> std::span<cc_value_type<Self>>
            requires(std::is_same_v<layout_type, col_major>)
        {
            auto start = self.p_linear_index(0, j);
            return { &std::forward<Self>(self).data_handle()[start], self.p_line_length() };
        }

        template <typename Self>
        constexpr auto ith_row_at(this Self&& self, csize_type i) noexcept
            -> std::optional<std::span<cc_value_type<Self>>>
            requires(std::is_same_v<layout_type, row_major>)
        {
            auto start = self.p_linear_index(i, 0);
            if (start >= self.data_size()) { return {}; }
            return std::span{ &std::forward<Self>(self).data_handle()[start],
                              self.p_line_length() };
        }

        template <typename Self>
        constexpr auto jth_col_at(this Self&& self, csize_type j) noexcept
            -> std::optional<std::span<cc_value_type<Self>>>
            requires(std::is_same_v<layout_type, col_major>)
        {
            auto start = self.p_linear_index(0, j);
            if (start >= self.data_size()) { return {}; }
            return std::span{ &std::forward<Self>(self).data_handle()[start],
                              self.p_line_length() };
        }

        template <typename Self>
        constexpr auto block(this Self&& self, csize_type index, csize_type count) noexcept
            -> cc_self_type<Self>
        {
            if constexpr (std::is_same_v<layout_type, row_major>)
            {
                return { &std::forward<Self>(self)[index, 0], count, self.cols() };
            }
            else
            {
                return { &std::forward<Self>(self)[0, index], self.rows(), count };
            }
        }

        template <typename Self>
        constexpr auto block_at(this Self&& self, csize_type index, csize_type count) noexcept
            -> std::optional<cc_self_type<Self>>
        {
            if constexpr (std::is_same_v<layout_type, row_major>)
            {
                if (index + count <= self.rows())
                {
                    return cc_self_type<Self>{ &std::forward<Self>(self)[index, 0],
                                               count,
                                               self.cols() };
                }
            }
            else
            {
                if (index + count <= self.cols())
                {
                    return cc_self_type<Self>{ &std::forward<Self>(self)[0, index],
                                               self.rows(),
                                               count };
                }
            }
            return {};
        }

    private:
        constexpr auto p_linear_index(csize_type i, csize_type j) const noexcept -> size_type
        {
            if constexpr (std::is_same_v<layout_type, row_major>)
            {
                return (i * capacity_col()) + j;
            }
            else
            {
                return (j * capacity_row()) + i;
            }
        }

        constexpr auto p_line_length() const noexcept -> size_type
        {
            if constexpr (std::is_same_v<layout_type, row_major>) { return cols(); }
            else
            {
                return rows();
            }
        }

        value_type* m_data_ptr{};
        size_type m_rows{};
        size_type m_cols{};
        size_type m_row_cap{};
        size_type m_col_cap{};
    };

    template <typename T, basic_layout L, template <typename...> class C, class A>
    matrix_view(basic::matrix<T, L, C, A>&) -> matrix_view<T, L>;

    template <typename T, basic_layout L, template <typename...> class C, class A>
    matrix_view(const basic::matrix<T, L, C, A>&) -> matrix_view<const T, L>;

    static_assert(
        matrix_kind<matrix_view<int, row_major>>,
        "matrix_view must satisfy the matrix requirements");

    static_assert(
        matrix_kind<matrix_view<__bf16, col_major>>,
        "matrix_view must satisfy the matrix requirements");

} // namespace basic