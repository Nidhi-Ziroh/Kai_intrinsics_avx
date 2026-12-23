#pragma once

#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <utility>
#include <vector>

class cls_token
{
public:
    using value_type  = __bf16;
    using matrix_type = tiled::row_row_major_numa_bf16;
    using error_type  = status::error;

    static auto construct(matrix_type cls) noexcept -> std::expected<cls_token, status::error>
    {
        return cls_token{ std::move(cls) };
    }

    /**
     * @brief  Inserts CLS token at row 0
     *
     */
    auto apply(matrix_type& embedding) noexcept -> std::expected<void, error_type>;

    auto forward_parallel(
        std::vector<matrix_type>& output,
        const matrix_type& patch,
        std::size_t valid_rows) noexcept -> std::expected<void, error_type>;

private:
    explicit cls_token(matrix_type cls) noexcept
        : m_cls(std::move(cls))
    {
    }

    matrix_type m_cls;
};
