#pragma once

#include <optional>
#include <span>
#include <vector>

namespace avx {

    [[nodiscard]]
    auto vec_dot_checked(std::span<const float> vec1, std::span<const float> vec2) noexcept
        -> std::optional<float>;

    // [[nodiscard]]
    // auto vec_mul_checked(std::span<const float> vec1, std::span<const float> vec2) noexcept
    //     -> std::optional<std::vector<float>>;
}
