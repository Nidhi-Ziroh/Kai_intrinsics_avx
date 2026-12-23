
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include <cstddef>
#include <cstdlib>
#include <numaif.h>
#include <print>
#include <vector>

namespace {
    [[maybe_unused]]
    void test_basic_matrix()
    {
        std::println("Numa test");
        const std::size_t node_id = 0;
        auto mat_numa =
            basic::matrix<__bf16, row_major, std::vector, numa_allocator<__bf16>>::construct(
                16,
                32,
                node_id)
                .value();
        auto viewres = mat_numa.view();

        auto mat_non_numa = basic::matrix<__bf16, row_major>::construct(16, 32).value();

        void* pages[] = { mat_numa.data_handle() };
        int status    = -1;
        move_pages(0, 1, pages, nullptr, &status, 0);
        std::println("allocated on numa node: {} (expected: {})", status, node_id);
    }

    void test_tile_matrix()
    {
        std::println("Numa test");
        const std::size_t node_id = 2;
        auto mat_numa =
            tiled::matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>::
                construct(16, 32, 16, 32, 3)
                    .value();

        void* pages[] = { mat_numa.data_handle() };
        int status    = -1;
        move_pages(0, 1, pages, nullptr, &status, 0);
        std::println("allocated on numa node: {} (expected: {})", status, node_id);
    }

    void test_numa_size()
    {
        std::size_t size = (100 * (1024 * 1024 * 1024)) / 4;
        auto* ptr        = (float*)numa_alloc_onnode(size * sizeof(float), 0);
        void* pages[]    = { ptr };
        int status       = -1;
        move_pages(0, 1, pages, nullptr, &status, 0);
        std::println("allocated on numa node: {} (expected: {})", status, 0);
    }
}

int main()
{
    test_numa_size();
    return EXIT_SUCCESS;
}