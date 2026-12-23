#include "core/utils/random.hpp"
#include "core/utils/timer.hpp"
#include "core/multiplication/avx/vec_vec.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <immintrin.h>
#include <numeric>
#include <print>
#include <span>
#include <vector>

namespace {
    auto calcuate_sum_of_squares_regular(std::span<const float> data) noexcept -> float
    {
        float sum{};
        const auto add_square = [&sum](float x) -> void { sum += x * x; };
        std::ranges::for_each(data, add_square);
        return sum;
    }

    [[maybe_unused]]
    void test_sum_square() noexcept
    {
        static constexpr std::size_t SIZE = 100'000;
        {
            std::vector<float> v(SIZE);
            fill_random<float>(v);
            std::ranges::iota(v, 1);
            std::ranges::for_each(v, [](float& x) -> void { x /= 10; });
            auto watch = timer::construct();
            auto val   = calcuate_sum_of_squares_regular(v);
            watch.print_elapsed_ms();
            std::println("{}", val);
        }
        {
            std::vector<float> v(SIZE);
            fill_random<float>(v);
            std::ranges::iota(v, 1);
            std::ranges::for_each(v, [](float& x) -> void { x /= 10; });
            auto watch = timer::construct();
            auto val   = avx::sum_of_squares(v);
            watch.print_elapsed_ms();
            std::println("{}", val);
        }
        {
            std::vector<float> v(SIZE);
            fill_random<float>(v);
            std::ranges::iota(v, 1);
            std::ranges::for_each(v, [](float& x) -> void { x /= 10; });
            auto watch = timer::construct();
            auto val   = avx::vec_dot(v, v);
            watch.print_elapsed_ms();
            std::println("{}", val);
        }
        std::println();
    }
}

int main() { return EXIT_SUCCESS; }