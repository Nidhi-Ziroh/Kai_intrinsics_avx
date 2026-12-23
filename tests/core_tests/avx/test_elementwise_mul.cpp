#include "core/kernel/elementwise.hpp"
#include "core/utils/random.hpp"

#include <cstdlib>
#include <optional>
#include <print>
#include <ranges>
#include <span>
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

    inline auto run_case(std::size_t n) noexcept -> bool
    {
        std::vector<float> a(n);
        std::vector<float> b(n);
        std::vector<float> out(n);

        fill_random<float>(a);
        fill_random<float>(b);

        for (auto& x : b) { x = -x; }

        auto reference = vec_mul(a, b);

        if (!reference)
        {
            std::println("Failure: size mismatch at n = {}", n);
            return false;
        }

        kernel::elementwise_multiply(out, a, b);

        if (*reference != out)
        {
            std::println("Failure: incorrect result at n = {}", n);
            return false;
        }

        return true;
    }

    inline auto passed() noexcept -> bool
    {
        for (std::size_t const n : { 16 })
        {
            if (!run_case(n)) { return false; }
        }

        return true;
    }

}

int main()
{
    if (!passed())
    {
        std::println(" test_elementwise_mul FAILED");
        return EXIT_FAILURE;
    }

    std::println(" test_elementwise_mul PASSED");
    return EXIT_SUCCESS;
}
