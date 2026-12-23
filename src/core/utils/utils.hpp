#pragma once

#include "core/simd/dispatcher.hpp"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

template <std::integral T>
constexpr auto in_range(T from, T to) noexcept
{
    return std::ranges::views::iota(from, to);
}

template <std::ranges::viewable_range... R>
constexpr auto zipped(R&&... vr) noexcept
{
    return std::ranges::views::zip(std::forward<R>(vr)...);
}

template <std::totally_ordered T>
constexpr auto max_index(std::span<const T> array) noexcept -> std::optional<std::size_t>
{
    if (array.empty()) { return {}; }
    const auto max_it = std::ranges::max_element(array);
    return static_cast<std::size_t>(std::ranges::distance(array.begin(), max_it));
}

constexpr auto floor_divide(const std::size_t a, const std::size_t b) noexcept -> std::size_t
{
    return a / b;
}

constexpr auto floor_divide_checked(const std::size_t a, const std::size_t b) noexcept
    -> std::optional<std::size_t>
{
    if (b == 0) { return {}; }
    return a / b;
}

constexpr auto ceil_divide(const std::size_t a, const std::size_t b) noexcept -> std::size_t
{
    return (a + b - 1) / b;
}

constexpr auto ceil_divide_checked(const std::size_t a, const std::size_t b) noexcept
    -> std::optional<std::size_t>
{
    if (b == 0) { return {}; }
    return ceil_divide(a, b);
}

inline void zeroBottomHalfByAbs(std::span<__bf16> v)
{
    using dp       = simd::dispatch::default_fp32_ops;
    const size_t k = v.size() / 2; // how many to zero
    if (k == 0) { return; }

    std::vector<float> mags(v.size());
    std::ranges::transform(
        v,
        mags.begin(),
        [](__bf16 x)
        {
            return std::abs(dp::scalar_to_float(x));
        });

    // Threshold = k-th smallest magnitude
    std::nth_element(mags.begin(), mags.begin() + (k - 1), mags.end());
    const float thresh = mags[k - 1];

    // Zero everything with magnitude <= threshold
    for (auto& x : v)
    {
        if (std::abs(dp::scalar_to_float(x)) <= thresh) { x = 0.0; };
    }
}
