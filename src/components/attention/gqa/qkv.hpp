#pragma once

#include "../../config/model_config.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <cassert>
#include <cstddef>
#include <print>
#include <utility>

namespace support {
    using value_type = __bf16;

    class qkv_container
    {
    public:
        static auto construct(
            const configs::model_config& model_config,
            basic::matrix<value_type, row_major> q,
            basic::matrix<value_type, row_major> k,
            basic::matrix<value_type, row_major> v,
            basic::matrix<value_type, row_major> o) noexcept -> qkv_container
        {
            const auto qkv_rows   = model_config.vector_dim();
            const auto num_heads  = model_config.num_heads();
            const auto num_groups = model_config.num_kv_heads();

            return qkv_container{ std::move(q), std::move(k), std::move(v), std::move(o),
                                  qkv_rows,     num_heads,    num_groups };
        }

        auto q(const std::size_t hi) const noexcept
            -> basic::matrix_view<const value_type, row_major>
        {
            const auto d_head = m_qkv_rows / m_num_heads;
            const auto col    = hi * d_head;

            return { &m_q[0, col], m_q.rows(), d_head, m_q.capacity_row(), m_q.capacity_col() };
        }

        [[deprecated("Use wk(kv_index) function instead")]]
        auto k(const std::size_t hi) const noexcept
            -> basic::matrix_view<const value_type, row_major>
        {
            const auto d_head     = m_qkv_rows / m_num_heads;
            const auto group_size = m_num_heads / m_num_groups;
            const auto group      = hi / group_size;
            const auto col        = group * d_head;
            return { &m_k[0, col], m_k.rows(), d_head, m_k.capacity_row(), m_k.capacity_col() };
        }

        auto wk(const std::size_t kv_index) const noexcept
            -> basic::matrix_view<const value_type, row_major>
        {
            const auto d_head = m_qkv_rows / m_num_heads;
            const auto group  = kv_index;
            const auto col    = group * d_head;
            return { &m_k[0, col], m_k.rows(), d_head, m_k.capacity_row(), m_k.capacity_col() };
        }

        [[deprecated("Use wv(kv_index) function instead")]]
        auto v(const std::size_t hi) const noexcept
            -> basic::matrix_view<const value_type, row_major>
        {
            const auto d_head     = m_qkv_rows / m_num_heads;
            const auto group_size = m_num_heads / m_num_groups;
            const auto group      = hi / group_size;
            const auto col        = group * d_head;

            return { &m_v[0, col], m_v.rows(), d_head, m_v.capacity_row(), m_v.capacity_col() };
        }

        auto wv(const std::size_t kv_index) const noexcept
            -> basic::matrix_view<const value_type, row_major>
        {
            const auto d_head = m_qkv_rows / m_num_heads;
            const auto group  = kv_index;
            const auto col    = group * d_head;

            return { &m_v[0, col], m_v.rows(), d_head, m_v.capacity_row(), m_v.capacity_col() };
        }

        auto wo() const noexcept -> basic::matrix_view<const value_type, row_major>
        {
            return { &m_o[0, 0], m_o.rows(), m_o.cols(), m_o.capacity_row(), m_o.capacity_col() };
        }

    private:
        explicit qkv_container(
            basic::matrix<value_type, row_major> q,
            basic::matrix<value_type, row_major> k,
            basic::matrix<value_type, row_major> v,
            basic::matrix<value_type, row_major> o,
            const std::size_t qkv_rows,
            const std::size_t num_heads,
            const std::size_t num_groups) noexcept
            : m_q(std::move(q)),
              m_k(std::move(k)),
              m_v(std::move(v)),
              m_o(std::move(o)),
              m_qkv_rows(qkv_rows),
              m_num_heads(num_heads),
              m_num_groups(num_groups)
        {
        }

        basic::matrix<value_type, row_major> m_q;
        basic::matrix<value_type, row_major> m_k;
        basic::matrix<value_type, row_major> m_v;
        basic::matrix<value_type, row_major> m_o;
        std::size_t m_qkv_rows{};
        std::size_t m_num_heads{};
        std::size_t m_num_groups{};
    };
} // namespace support