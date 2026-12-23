#include "vec_vec_checked.hpp"
#include "vec_vec.hpp"

#include <optional>
#include <span>
#include <vector>

namespace avx {

    [[nodiscard]]
    auto vec_dot_checked(std::span<const float> vec1, std::span<const float> vec2) noexcept
        -> std::optional<float>
    {
        if (vec1.size() != vec2.size()) [[unlikely]] { return {}; }
        return vec_dot(vec1, vec2);
    }

    // [[nodiscard]]
    // auto vec_mul_checked(std::span<const float> vec1, std::span<const float> vec2) noexcept
    //     -> std::optional<std::vector<float>>
    // {
    //     if (vec1.size() != vec2.size()) [[unlikely]] { return {}; }
    //     return vec_mul(vec1, vec2);
    // }
}