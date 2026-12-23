#include "core/utils/random.hpp"
#include "core/multiplication/avx/vec_vec.hpp"

#include <cstdlib>
#include <ranges>
#include <span>
#include <vector>

namespace {
    inline auto elem_sum(std::span<float> vec1, std::span<float> vec2) noexcept
        -> std::vector<float>
    {
        std::vector<float> res(vec1.size());
        for (auto&& [r, x1, x2] : std::ranges::views::zip(res, vec1, vec2)) { r = x1 + x2; }
        return res;
    }

    [[maybe_unused]]
    inline auto passed() noexcept -> bool
    {
        std::vector<float> a(15ZU * 100);
        std::vector<float> b(15ZU * 100);
        fill_random<float>(a);
        fill_random<float>(b);
        auto r     = elem_sum(a, b);
        auto r_avx = avx::vec_elem_sum(a, b);
        return r == r_avx;
    }
}

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}