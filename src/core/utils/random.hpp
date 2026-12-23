#pragma once

#include "data_types.hpp"

#include "core/simd/dispatcher.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>
#include <span>
#include <type_traits>
#include <utility>

template <typename T>
inline auto generator() -> T
{
    static std::mt19937 rne(
        static_cast<std::mt19937::result_type>(
            std::chrono::steady_clock::now().time_since_epoch().count()));

    if constexpr (std::is_same_v<T, __bf16>)
    {
        static std::uniform_real_distribution<float> dist(-10.0F, 10.0F);
        return simd::dispatch::default_bf16_ops::scalar_to_bf16(dist(rne));
    }
    else if constexpr (std::is_same_v<T, bf16>)
    {
        static std::uniform_real_distribution<float> dist(-10.0F, 10.0F);
        return static_cast<bf16>(dist(rne));
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        static std::uniform_real_distribution<float> dist(-10.0F, 10.0F);
        return dist(rne);
    }
    else if constexpr (std::is_same_v<T, std::int8_t>)
    {
        static std::uniform_int_distribution<int> dist(-128, 127);
        return dist(rne);
    }
    else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>)
    {
        static std::uniform_int_distribution<T> dist(-1000, 1000);
        return dist(rne);
    }
    else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>)
    {
        static std::uniform_int_distribution<T> dist(0, 1000);
        return dist(rne);
    }

    std::unreachable();
}

template <typename T>
inline void fill_random(std::span<T> arr)
{
    std::ranges::generate(arr, generator<T>);
}

template <typename T>
struct param_value
{
    using type =
        std::conditional_t<std::is_same_v<T, __bf16> || std::is_floating_point_v<T>, float, int>;
};

template <typename T>
using param_value_t = param_value<T>::type;

template <typename T>
inline auto generator_with_seed(
    const std::uint32_t seed,
    const param_value_t<T> low,
    const param_value_t<T> high) -> T
{
    static std::mt19937 rne(seed);
    if constexpr (std::is_same_v<T, __bf16> || std::is_floating_point_v<T>)
    {
        static std::uniform_real_distribution<float> dist(low, high);
        if constexpr (std::is_same_v<T, __bf16>) { return simd::dispatch::default_bf16_ops::scalar_to_bf16(dist(rne)); }
        return dist(rne);
    }
    static std::uniform_int_distribution<int> dist(low, high);
    return dist(rne);
}

template <typename T>
inline void fill_random_with_seed(
    std::span<T> arr,
    const std::uint64_t seed,
    const param_value_t<T> low,
    const param_value_t<T> high)
{
    std::ranges::generate(
        arr,
        [seed, high, low] -> T
        {
            return generator_with_seed<T>(seed, low, high);
        });
}