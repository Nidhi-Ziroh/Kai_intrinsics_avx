#pragma once

#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"

#include <cmath>
#include <expected>

class Softmax
{
public:
    using error_type = status::error;

    [[nodiscard]]
    static auto apply(basic::matrix_view<float, row_major> mat) noexcept
        -> std::expected<void, error_type>;

    [[nodiscard]]
    static auto apply(tiled::matrix_view<float, row_major, row_major> tmat) noexcept
        -> std::expected<void, error_type>;

    [[nodiscard]]
    static auto apply(basic::matrix_view<__bf16, row_major> mat) noexcept
        -> std::expected<void, error_type>;

    [[nodiscard]]
    static auto apply(tiled::matrix_view<__bf16, row_major, row_major> tmat) noexcept
        -> std::expected<void, error_type>;
};
