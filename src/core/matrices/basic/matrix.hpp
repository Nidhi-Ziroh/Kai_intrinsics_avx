#pragma once

#include "../../error/error.hpp"
#include "../matrix_details.hpp"
#include "core/matrices/numa_allocator.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace basic {
    template <typename T, basic_layout L>
    class matrix_view;

    template <
        typename T,
        basic_layout L,
        template <typename...> class Container = std::vector,
        class Allocator                        = std::allocator<T>>
        requires(std::is_same_v<T, std::remove_cvref_t<T>>)
    class matrix
    {
    public:
        using value_type   = T;
        using layout_type  = L;
        using allocator    = Allocator;
        using storage_type = Container<value_type, allocator>;
        using self_type    = matrix<value_type, layout_type, Container, Allocator>;
        using size_type    = std::size_t;
        using csize_type   = const size_type;
        using error_type   = status::error;
        using errc         = status::error_code;

    private:
        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

        template <typename Self, template <typename...> class Wrapper, typename... Args>
        using cc_return_type = Wrapper<cc_value_type<Self>, Args...>;

    public:
        static constexpr auto construct(csize_type rows, csize_type cols) noexcept
            -> std::expected<self_type, error_type>
        {
            return construct(rows, cols, rows, cols);
        }

        static constexpr auto construct(csize_type rows, csize_type cols, int node_id) noexcept
            -> std::expected<self_type, error_type>
            requires(std::constructible_from<Allocator, size_type>)
        {
            return construct(rows, cols, rows, cols, node_id);
        }

        static constexpr auto reserve(csize_type row_cap, csize_type col_cap) noexcept
            -> std::expected<self_type, error_type>
        {
            return construct(0, 0, row_cap, col_cap);
        }

        static constexpr auto
        construct(csize_type rows, csize_type cols, size_type row_cap, size_type col_cap) noexcept
            -> std::expected<self_type, error_type>
        {
            row_cap = std::max(row_cap, rows);
            col_cap = std::max(col_cap, cols);
            if (row_cap * col_cap == 0) [[unlikely]]
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "row & col capacities must be non zero");
            }
            return self_type{ rows, cols, row_cap, col_cap };
        }

        static constexpr auto construct(
            csize_type rows,
            csize_type cols,
            size_type row_cap,
            size_type col_cap,
            int node_id) noexcept -> std::expected<self_type, error_type>
            requires(std::constructible_from<Allocator, size_type>)
        {
            row_cap = std::max(row_cap, rows);
            col_cap = std::max(col_cap, cols);
            if (row_cap * col_cap == 0) [[unlikely]]
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "row & col capacities must be non zero");
            }
            return self_type{ rows, cols, row_cap, col_cap, node_id };
        }

        template <matrix_kind M>
        static constexpr auto construct_like(const M& src) noexcept -> self_type
        {
            return self_type{ src.rows(), src.cols(), src.capacity_row(), src.capacity_col() };
        }

        template <matrix_kind M>
            requires(std::is_same_v<typename M::value_type, value_type>)
        static constexpr auto construct_from(const M& src) noexcept -> self_type
        {
            auto elm = self_type{ src.rows(), src.cols() };
            for (auto i : std::ranges::views::iota(size_type{}, src.rows()))
            {
                for (auto j : std::ranges::views::iota(size_type{}, src.cols()))
                {
                    elm[i, j] = src[i, j];
                }
            }
            return elm;
        }

        static constexpr auto
        construct_from(storage_type&& data, csize_type rows, csize_type cols) noexcept
            -> std::expected<self_type, error_type>
        {
            if (data.size() != rows * cols) [[unlikely]]
            {
                return status::error::construct(
                    status::error_code::invalid_arguments,
                    "data size must be equal to rows * cols");
            }
            return self_type{ rows, cols, std::move(data) };
        }

        static constexpr auto
        construct_from(std::span<const value_type> data, csize_type rows, csize_type cols) noexcept
            -> std::expected<self_type, error_type>
        {
            if (data.size() != rows * cols) [[unlikely]]
            {
                return status::error::construct(
                    status::error_code::invalid_arguments,
                    "data size must be equal to rows * cols");
            }
            storage_type storage(rows * cols);
            std::ranges::copy(data, storage.begin());
            return self_type{ rows, cols, std::move(storage) };
        }

        template <matrix_kind MA, matrix_kind MB>
        static constexpr auto construct_for_matmul_res(const MA& a, const MB& b) noexcept
            -> std::expected<self_type, error_type>
        {
            if (a.cols() != b.rows())
            {
                return status::error::construct(
                    errc::mismatched_length,
                    "matrices cannot be multiplied");
            }
            return self_type{ a.rows(), b.cols() };
        }

        constexpr auto clone() const noexcept -> self_type { return *this; }

        constexpr auto rows() const noexcept -> size_type { return m_rows; }
        constexpr auto cols() const noexcept -> size_type { return m_cols; }
        constexpr auto node_id() const noexcept -> int { return m_node_id; }

        constexpr auto dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { rows(), cols() };
        }

        constexpr auto capacity_row() const noexcept -> size_type { return m_row_cap; }
        constexpr auto capacity_col() const noexcept -> size_type { return m_col_cap; }

        constexpr auto data_handle() noexcept -> value_type* { return m_data.data(); }
        constexpr auto data_handle() const noexcept -> const value_type* { return m_data.data(); }

        constexpr auto data() noexcept -> storage_type& { return m_data; }
        constexpr auto data() const noexcept -> const storage_type& { return m_data; }

        template <typename Self>
        constexpr auto view(this Self&& self) noexcept
            -> cc_return_type<Self, matrix_view, layout_type>
        {
            return cc_return_type<Self, matrix_view, layout_type>{ std::forward<Self>(self) };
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

        constexpr auto update_column_size(std::size_t cols) noexcept
            -> std::expected<void, error_type>
        {
            if (cols > capacity_col())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }

            m_cols = cols;
            return {};
        }
        constexpr auto update_row_size(std::size_t rows) noexcept -> std::expected<void, error_type>
        {
            if (rows > capacity_row())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }

            m_rows = rows;
            return {};
        }

        constexpr auto insert_row(std::span<const value_type> data) noexcept
            -> std::expected<void, error_type>
        {
            auto& self           = *this;
            const auto input_len = data.size();
            if (rows() == capacity_row())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }
            if (input_len > capacity_col())
            {
                return error_type::construct(
                    errc::unsupported_operation,
                    "data size must not be more than capacity of matrix row");
            }
            m_cols = std::max(m_cols, input_len);
            for (auto j : std::ranges::views::iota(size_type{}, input_len))
            {
                self[m_rows, j] = data[j];
            }
            ++m_rows;
            return {};
        }

        constexpr auto insert_col(std::span<const value_type> data) noexcept
            -> std::expected<void, error_type>
        {
            auto& self           = *this;
            const auto input_len = data.size();
            if (cols() == capacity_col())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }
            if (input_len > capacity_row())
            {
                return error_type::construct(
                    errc::unsupported_operation,
                    "data size must not be more than capacity of matrix col");
            }
            m_rows = std::max(m_rows, input_len);
            for (auto i : std::ranges::views::iota(size_type{}, input_len))
            {
                self[i, m_cols] = data[i];
            }
            ++m_cols;
            return {};
        }

        constexpr void transpose() noexcept
        {
            if (rows() == cols())
            {
                p_transpose_optimized();
                return;
            }
            auto& self = *this;
            auto tran  = self_type{ cols(), rows(), capacity_col(), capacity_row() };
            for (size_type i = 0; i < tran.rows(); ++i)
            {
                for (size_type j = 0; j < tran.cols(); ++j) { tran[i, j] = self[j, i]; }
            }
            self = std::move(tran);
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

        constexpr void p_transpose_optimized() noexcept
        {
            auto& self = *this;
            for (size_type i = 0; i < rows(); ++i)
            {
                for (size_type j = i + 1; j < cols(); ++j)
                {
                    std::ranges::swap(self[i, j], self[j, i]);
                }
            }
            std::ranges::swap(m_row_cap, m_col_cap);
        }

        constexpr matrix(csize_type rows, csize_type cols) noexcept
            : m_rows(rows),
              m_cols(cols),
              m_row_cap(rows),
              m_col_cap(cols),
              m_data(m_row_cap * m_col_cap)
        {
        }

        constexpr matrix(csize_type rows, csize_type cols, int node_id) noexcept
            requires(std::constructible_from<Allocator, size_type>)
            : m_rows(rows),
              m_cols(cols),
              m_row_cap(rows),
              m_col_cap(cols),
              m_data(Allocator(node_id))
        {
            m_data.resize(m_row_cap * m_col_cap);
        }

        constexpr matrix(csize_type rows, csize_type cols, storage_type data) noexcept
            : m_rows(rows), m_cols(cols), m_row_cap(rows), m_col_cap(cols), m_data(std::move(data))
        {
        }

        constexpr matrix(
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap) noexcept
            : m_rows(rows),
              m_cols(cols),
              m_row_cap(row_cap),
              m_col_cap(col_cap),
              m_data(m_row_cap * m_col_cap)
        {
        }

        constexpr matrix(
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap,
            int node_id) noexcept
            requires(std::constructible_from<Allocator, size_type>)
            : m_rows(rows),
              m_cols(cols),
              m_row_cap(row_cap),
              m_col_cap(col_cap),
              m_node_id(node_id),
              m_data(Allocator(node_id))
        {
            m_data.resize(m_row_cap * m_col_cap);
        }

        constexpr matrix(const matrix&) noexcept                    = default;
        constexpr auto operator=(const matrix&) noexcept -> matrix& = default;

    public:
        constexpr matrix(matrix&&) noexcept                    = default;
        constexpr auto operator=(matrix&&) noexcept -> matrix& = default;
        constexpr ~matrix() noexcept                           = default;

    private:
        size_type m_rows{};
        size_type m_cols{};
        size_type m_row_cap{};
        size_type m_col_cap{};
        int m_node_id = -1;

        storage_type m_data;
    };

    using row_major_numa_bf16 = matrix<__bf16, row_major, std::vector, numa_allocator<__bf16>>;
    using row_major_numa_fp32 = matrix<float, row_major, std::vector, numa_allocator<float>>;
    using col_major_numa_bf16 = matrix<__bf16, col_major, std::vector, numa_allocator<__bf16>>;
    using row_major_numa_int8 = matrix<std::int8_t, row_major, std::vector, numa_allocator<int8_t>>;
    using col_major_numa_int8 = matrix<std::int8_t, col_major, std::vector, numa_allocator<int8_t>>;
    using row_major_numa_int32 =
        matrix<std::int32_t, row_major, std::vector, numa_allocator<std::int32_t>>;

} // namespace basic

#include "matrix_view.hpp"
