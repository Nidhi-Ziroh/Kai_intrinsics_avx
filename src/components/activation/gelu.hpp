#pragma once

#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"

#include <cmath>
#include <expected>
#include <numbers>
#include <vector>

class GELU
{
public:
    using error_type = status::error;

    // scalar constants
    static constexpr float COEFF_C = 0.044715F;
    static constexpr float HALF    = 0.5F;
    static constexpr float ONE     = 1.0F;
    // √(2/π)
    static constexpr float K = std::numbers::sqrt2_v<float> * std::numbers::inv_sqrtpi_v<float>;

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

    [[nodiscard]]
    static auto apply(std::vector<tiled::row_row_major_numa_bf16>& buffer) noexcept
        -> std::expected<void, error_type>;
};
