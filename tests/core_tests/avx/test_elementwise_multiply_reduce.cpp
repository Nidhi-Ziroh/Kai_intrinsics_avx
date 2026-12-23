#include "core/kernel/elementwise.hpp"
#include "core/utils/random.hpp"

#include <cstdlib>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <vector>

namespace {

    inline auto vec_mul_reduce(std::span<const float> vec1, std::span<const float> vec2) noexcept
        -> std::optional<float>
    {
        if (vec1.size() != vec2.size()) { return {}; }

        float res = 0.0F;

        for (auto&& [x1, x2] : std::ranges::views::zip(vec1, vec2)) { res += x1 * x2; }

        return res;
    }

    inline auto run_case(std::size_t n) noexcept -> bool
    {
        std::vector<float> a(n);
        std::vector<float> b(n);

        fill_random<float>(a);
        fill_random<float>(b);

        for (auto& x : b) { x = -x; }

        auto reference = vec_mul_reduce(a, b);

        if (!reference)
        {
            std::println("Failure: size mismatch at n = {}", n);
            return false;
        }

        float result = 0.0F;

        result = kernel::elementwise_multiply_reduce(a, b);

        constexpr float eps = 1e-3F;
        if (std::abs(result - *reference) > eps)
        {
            std::println("Failure: incorrect result at n = {}", n);
            std::println("Expected: {}, Got: {}", *reference, result);
            return false;
        }

        return true;
    }

    inline auto passed() noexcept -> bool
    {
        for (std::size_t const n : { 16, 31, 64, 1000 })
        {
            if (!run_case(n)) { return false; }
        }

        return true;
    }

} // namespace

int main()
{
    if (!passed())
    {
        std::println(" test_elementwise_mul_reduce FAILED");
        return EXIT_FAILURE;
    }

    std::println(" test_elementwise_mul_reduce PASSED");
    return EXIT_SUCCESS;
}