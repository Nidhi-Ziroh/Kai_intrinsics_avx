#pragma once

#include <span>

namespace avx {

    [[nodiscard]]
    auto vec_dot(std::span<const float> vec1, std::span<const float> vec2) noexcept -> float;

    [[nodiscard]]
    auto vec_dot(std::span<const __bf16> vec1, std::span<const __bf16> vec2) noexcept -> float;

}