#include "core/utils/random.hpp"
#include "core/multiplication/avx/vec_vec.hpp"

#include <cstdlib>
#include <ranges>
#include <span>
#include <vector>

namespace {
    auto vec_dot(std::span<const float> v1, std::span<const float> v2) noexcept -> float
    {
        float res{};
        for (auto&& [x, y] : std::ranges::views::zip(v1, v2)) { res += x * y; }
        return res;
    }

    auto passed() noexcept -> bool
    {
        std::vector<float> a(16ZU * 100);
        std::vector<float> b(16ZU * 100);
        fill_random<float>(a);
        fill_random<float>(b);
        const auto r1 = vec_dot(a, b);
        const auto r2 = avx::vec_dot(a, b);
        return static_cast<int>(r1) == static_cast<int>(r2);
    }
}

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}