#pragma once

#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/dispatcher.hpp"

#include <cstddef>
#include <expected>

[[nodiscard]] inline auto
scalar_mat_mul(tiled::matrix<__bf16, row_major, row_major>& input, float scalar_value)
    -> std::expected<void, status::error>
{
    if (input.data_handle() == nullptr || input.rows() == 0 || input.cols() == 0)
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "invalid matrix passed to scalar_mat_mul");
    }

    using dp              = simd::dispatch::default_bf16_ops;
    const auto scale      = dp::set1(scalar_value);
    auto* base            = input.data_handle();
    constexpr auto BW     = dp::BF16_LANE_WIDTH;
    constexpr auto FW     = dp::FP32_LANE_WIDTH;

    size_t i = 0;
    for (; i + (2 * BW) <= input.data_size(); i += (2 * BW))
    {
        const auto a = dp::load_bf16_raw(base + i);
        const auto b = dp::load_bf16_raw(base + i + BW);

        const auto [a_lo, a_hi] = dp::split_bf16(a);
        const auto [b_lo, b_hi] = dp::split_bf16(b);

        dp::store_bf16(base + i,        dp::f32_to_bf16(dp::mul(dp::bf16_to_f32(a_lo), scale)));
        dp::store_bf16(base + i + FW,   dp::f32_to_bf16(dp::mul(dp::bf16_to_f32(a_hi), scale)));
        dp::store_bf16(base + i + BW,   dp::f32_to_bf16(dp::mul(dp::bf16_to_f32(b_lo), scale)));
        dp::store_bf16(base + i + BW + FW, dp::f32_to_bf16(dp::mul(dp::bf16_to_f32(b_hi), scale)));
    }

    for (; i < input.data_size(); i++)
    {
        base[i] = static_cast<__bf16>(static_cast<float>(base[i]) * scalar_value);
    }
    return {};
}
