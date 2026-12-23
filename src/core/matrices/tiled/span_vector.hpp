#pragma once

#include "../../error/error.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

template <typename T>
class span_vector
{
public:
    using value_type = T;
    using size_type  = std::size_t;
    using self_type  = span_vector;

    static auto construct(std::vector<std::span<value_type>> row, const size_type size) noexcept
        -> std::expected<self_type, status::error>
    {
        const auto chunk_size = row.front().size();
        for (auto& r : row)
        {
            if (r.size() != chunk_size) [[unlikely]]
            {
                return status::error::construct(
                    status::error_code::mismatched_length,
                    "all blocks must be of same size");
            }
        }
        return self_type{ std::move(row), size, chunk_size };
    }

    static auto construct(std::vector<std::span<value_type>> row) noexcept
        -> std::expected<self_type, status::error>
    {
        size_type size{};
        for (auto block : row)
        {
            for (auto _ : block) { ++size; }
        }
        return construct(std::move(row), size);
    }

    static auto reserve(const size_type capacity, const size_type chunk_size) noexcept -> self_type
    {
        auto elm = self_type{};
        elm.m_data.reserve(capacity);
        elm.m_size       = 0;
        elm.m_chunk_size = chunk_size;
        return elm;
    }

    auto size() const noexcept -> size_type { return m_size; }

    auto chunk_size() const noexcept -> size_type { return m_chunk_size; }

    auto chunk_count() const noexcept -> size_type { return size() / chunk_size(); }

    auto data() const noexcept -> const std::vector<std::span<value_type>>& { return m_data; }

    auto operator[](const size_type i) noexcept -> value_type&
    {
        auto [bi, li] = p_get_indices(i);
        return m_data[bi][li];
    }

    auto operator[](const size_type i) const noexcept -> const value_type&
    {
        auto [bi, li] = p_get_indices(i);
        return m_data[bi][li];
    }

    auto chunk(const size_type i) noexcept -> std::span<value_type> { return m_data[i]; }

    auto chunk(const size_type i) const noexcept -> std::span<const value_type>
    {
        return m_data[i];
    }

    void push_back(std::span<value_type> chunk) noexcept
    {
        m_data.push_back(chunk);
        m_size += chunk.size();
    }

    auto push_back_checked(std::span<value_type> chunk) noexcept
        -> std::expected<void, status::error>
    {
        if (chunk.size() != m_chunk_size) [[unlikely]]
        {
            return status::error::construct(
                status::error_code::mismatched_length,
                "all blocks must be of same size");
        }
        push_back(chunk);
        return {};
    }

private:
    auto p_get_indices(const size_type i) const noexcept -> std::pair<size_type, size_type>
    {
        auto bi = i / m_chunk_size;
        auto li = i % m_chunk_size;
        return { bi, li };
    }

    explicit span_vector() noexcept = default;

    explicit span_vector(
        std::vector<std::span<value_type>> row,
        const size_type size,
        const size_type chunk_size) noexcept
        : m_data(std::move(row)), m_size(size), m_chunk_size(chunk_size)
    {
    }

    span_vector(const span_vector&) noexcept                    = default;
    auto operator=(const span_vector&) noexcept -> span_vector& = default;

public:
    span_vector(span_vector&&)                             = default;
    auto operator=(span_vector&&) noexcept -> span_vector& = default;
    ~span_vector() noexcept                                = default;

private:
    std::vector<std::span<value_type>> m_data;
    size_type m_size{};
    size_type m_chunk_size{};
};