#pragma once

#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"

#include <cmath>
#include <expected>

class SiLU
{
public:
    using error_type = status::error;

    static constexpr float ONE  = 1.0F;
    static constexpr float ZERO = 0.0F;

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
