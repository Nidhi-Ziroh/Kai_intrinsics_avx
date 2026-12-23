#include "core/utils/random.hpp"
#include "core/multiplication/avx/vec_vec_checked.hpp"

#include <cstdlib>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace {
    inline auto vec_mul(std::span<const float> vec1, std::span<const float> vec2) noexcept
        -> std::optional<std::vector<float>>
    {
        if (vec1.size() != vec2.size()) { return {}; }
        std::vector<float> res(vec1.size());
        for (auto&& [r, x1, x2] : std::ranges::views::zip(res, vec1, vec2)) { r = x1 * x2; }
        return res;
    }

    inline auto passed() noexcept -> bool
    {
        std::vector<float> a(16ZU * 100);
        std::vector<float> b(16ZU * 100);

        fill_random<float>(a);
        fill_random<float>(b);

        for (auto& x : b) { x = -x; }

        auto res     = vec_mul(a, b);
        auto res_avx = avx::vec_mul_checked(a, b);

        if (!res || !res_avx) { return {}; }

        auto r     = std::move(*res);
        auto r_avx = std::move(*res_avx);

        return r == r_avx;
    }
}

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}