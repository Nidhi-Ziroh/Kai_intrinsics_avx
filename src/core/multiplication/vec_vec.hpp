#pragma once

#include <optional>
#include <ranges>
#include <span>
#include <vector>

/**
 * Following functions can be used as a reference for other implementaions
 */

/**
 * @brief performs dot product of two vectors
 *
 * @tparam T data-type
 * @param a_vec input vector a [std::span]
 * @param b_vec input vector b [std::span]
 * @return T dot product of `a_vec` and `b_vec`
 */
template <typename T>
auto vec_dot(std::span<const T> a_vec, std::span<const T> b_vec) noexcept -> T
{
    T sum{};
    for (auto&& [x, y] : std::ranges::views::zip(a_vec, b_vec)) { sum += x * y; }
    return sum;
}

/**
 * @brief performs dot product of two vectors
 *
 * @tparam T data-type
 * @param a_vec input vector a [std::span]
 * @param b_vec input vector b [std::span]
 * @return std::optional<T> dot product of `a_vec` and `b_vec` or std::nullopt if the vectors have
 * different sizes
 */
template <typename T>
auto vec_dot_checked(std::span<const T> a_vec, std::span<const T> b_vec) noexcept
    -> std::optional<T>
{
    if (a_vec.size() != b_vec.size()) { return {}; }
    T sum{};
    for (auto&& [x, y] : std::ranges::views::zip(a_vec, b_vec)) { sum += x * y; }
    return sum;
}

/**
 * @brief performs element wise multiplication of two vectors
 *
 * @tparam T data-type
 * @param a_vec input vector a [std::span]
 * @param b_vec input vector b [std::span]
 * @return std::vector<T> element wise multiplication of `a_vec` and `b_vec`
 */
template <typename T>
auto vec_mul(std::span<const T> a_vec, std::span<const T> b_vec) noexcept -> std::vector<T>
{
    std::vector<T> res(a_vec.size());
    for (auto&& [x, y, z] : std::ranges::views::zip(a_vec, b_vec, res)) { z = x * y; }
    return res;
}

/**
 * @brief performs element wise multiplication of two vectors also performs checks
 *
 * @tparam T data-type
 * @param a_vec input vector a [std::span]
 * @param b_vec input vector b [std::span]
 * @return std::optional<std::vector<T>> element wise multiplication of `a_vec` and `b_vec` or
 * std::nullopt if the vectors have different sizes
 */
template <typename T>
auto vec_mul_checked(std::span<const T> a_vec, std::span<const T> b_vec) noexcept
    -> std::optional<std::vector<T>>
{
    if (a_vec.size() != b_vec.size()) { return {}; }
    std::vector<T> res(a_vec.size());
    for (auto&& [x, y, z] : std::ranges::views::zip(a_vec, b_vec, res)) { z = x * y; }
    return res;
}
