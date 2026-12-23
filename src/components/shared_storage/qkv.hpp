#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"

#include <utility>

template <typename T>
class qkv_view;

template <typename T>
class qkv_data
{
public:
    using value_type = T;

    static auto construct(basic::matrix<value_type, row_major> data) -> qkv_data
    {
        return qkv_data{ std::move(data) };
    }

    auto view() noexcept -> qkv_view<value_type> { return qkv_view{ m_data }; }

private:
    qkv_data(basic::matrix<value_type, row_major> data) noexcept
        : m_data(std::move(data))
    {
    }

    basic::matrix<value_type, row_major> m_data;
};

template <typename T>
class qkv_view
{
public:
    using value_type = T;

    qkv_view(basic::matrix_view<value_type, row_major> data) noexcept
        : m_view(data.data_handle(), data.rows(), data.cols(), data.rows(), data.cols() / 3)
    {
    }

    auto get_q() noexcept -> basic::matrix_view<value_type, row_major> { return m_view.tile(0, 0); }
    auto get_k() noexcept -> basic::matrix_view<value_type, row_major> { return m_view.tile(0, 1); }
    auto get_v() noexcept -> basic::matrix_view<value_type, row_major> { return m_view.tile(0, 2); }

private:
    tiled::matrix_view<value_type, row_major, row_major> m_view;
};
