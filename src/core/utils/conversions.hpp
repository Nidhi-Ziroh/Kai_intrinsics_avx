#pragma once

#include "core/simd/dispatcher.hpp"

#include <cstddef>
#include <span>

inline void fp32_to_bf16(std::span<const float> fp32_arr, std::span<__bf16> bf16_arr) noexcept
{
    using dp = simd::dispatch::default_bf16_ops;

    const std::size_t size        = bf16_arr.size();
    const std::size_t aligned_end = size - (size % dp::FP32_LANE_WIDTH);

    for (std::size_t i = 0; i < aligned_end; i += dp::FP32_LANE_WIDTH)
    {
        dp::store_bf16(&bf16_arr[i], dp::f32_to_bf16(dp::load(&fp32_arr[i])));
    }

    for (std::size_t i = aligned_end; i < size; ++i)
    {
        bf16_arr[i] = dp::scalar_to_bf16(fp32_arr[i]);
    }
}
inline void fp32_to_bf16(float* fp32_arr, std::span<__bf16> bf16_arr) noexcept
{
    fp32_to_bf16(std::span<const float>{ fp32_arr, bf16_arr.size() }, bf16_arr);
}

inline void bf16_to_fp32(std::span<const __bf16> bf16_arr, std::span<float> fp32_arr) noexcept
{
    using dp = simd::dispatch::default_bf16_ops;

    const std::size_t size        = bf16_arr.size();
    const std::size_t aligned_end = size - (size % dp::BF16_LANE_WIDTH);

    for (std::size_t i = 0; i < aligned_end; i += dp::BF16_LANE_WIDTH)
    {
        const auto [lo, hi] = dp::split_bf16(dp::load_bf16_raw(&bf16_arr[i]));
        dp::store(&fp32_arr[i], dp::bf16_to_f32(lo));
        dp::store(&fp32_arr[i + dp::FP32_LANE_WIDTH], dp::bf16_to_f32(hi));
    }

    for (std::size_t i = aligned_end; i < size; ++i)
    {
        fp32_arr[i] = dp::scalar_to_float(bf16_arr[i]);
    }
}
