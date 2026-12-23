#include "core/matrices/tiled/span_vector.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <ranges>
#include <span>
#include <vector>

namespace {
    [[maybe_unused]]
    void test_span_vector_construct() noexcept
    {
        const std::vector<std::vector<int>> v = {
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
        };

        std::vector<std::span<const int>> spans{};
        spans.reserve(5);

        for (auto i : std::ranges::views::iota(std::size_t{}, v.size()))
        {
            spans.emplace_back(v[i]);
        }

        auto sv = *span_vector<const int>::construct(spans);

        for (auto i : std::ranges::views::iota(std::size_t{}, sv.size()))
        {
            std::print("{} ", sv[i]);
        }
        std::println();
    }

    [[maybe_unused]]
    void test_span_vector_reserve() noexcept
    {
        const std::vector<std::vector<int>> v = {
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
            { 1, 2, 3, 4, 5, 6 },
        };

        auto sv = span_vector<const int>::reserve(5, 6);

        for (auto i : std::ranges::views::iota(std::size_t{}, v.size())) { sv.push_back(v[i]); }

        for (auto i : std::ranges::views::iota(std::size_t{}, sv.size()))
        {
            std::print("{} ", sv[i]);
        }
        std::println();
    }
}

int main() { return EXIT_SUCCESS; }