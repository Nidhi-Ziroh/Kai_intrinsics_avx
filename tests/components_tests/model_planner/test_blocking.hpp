#include "components/planner/model_planner/matrix_blocking.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"

#include <cstddef>
#include <print>

inline auto test_blocking()
{
    const std::size_t total_cols  = 6;
    const std::size_t total_cores = 5;
    const std::size_t core_index  = 3;
    const std::size_t total_rows  = 3;
    const std::size_t k           = 12;

    auto to_be_multiplied =
        *blocking::get_indexes_for_core<float>(total_cores, core_index, total_rows, total_cols);

    std::println("the core ID: {}", core_index);
    std::println("the row and col indexes assigned: ");
    for (auto i : to_be_multiplied) { std::println("r{} c{}", i.first, i.second); }

    auto memory_needed =
        blocking::get_multiplication_memory_required<float>(total_rows, total_cols, k);
    std::println("memory required: {} bytes", memory_needed.value());

    auto m1 = *basic::matrix<__bf16, row_major>::construct(16, 2048);
    auto m2 = *basic::matrix<__bf16, row_major>::construct(2048, 128);

    auto done = blocking::block_matrices(m1.view(), m2.view());
    if (done.has_value()) { std::println("succeded!"); }
    else
    {
        std::print("{}", done.error().message());
    }

    print_tile_matrix_info(done->first.view());
    print_tile_matrix_info(done->second.view());
}
