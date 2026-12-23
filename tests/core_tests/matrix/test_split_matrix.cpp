#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/utils/random.hpp"
#include <cstdlib>
#include <expected>
#include <span>
#include <vector>

namespace{
    auto test_horizontal_split() -> std::expected<void, status::error>{
        auto input_matrix_result = basic::matrix<__bf16, row_major>::construct(9, 10);
        if(!input_matrix_result){
            return input_matrix_result.error().propagate();
        }
        auto& input_matrix = *input_matrix_result;
        fill_random(std::span(input_matrix.data()));
        print_matrix(input_matrix, "Input Matrix");

        const std::vector<std::size_t> node_ids{0,0};
        auto vec_matrix_res = split_matrix_horizontal(input_matrix, node_ids);
        if(!vec_matrix_res){
            return vec_matrix_res.error().propagate();
        }
        auto& vec_matrix = *vec_matrix_res;
        for(const auto& mat: vec_matrix)
        {
            print_matrix(mat, "Split Matrix");
        }
        return{};
    };

    auto test_vertical_split() -> std::expected<void, status::error>{
        auto input_matrix_result = basic::matrix<__bf16, row_major>::construct(10, 9);
        if(!input_matrix_result){
            return input_matrix_result.error().propagate();
        }
        auto& input_matrix = *input_matrix_result;
        fill_random(std::span(input_matrix.data()));
        print_matrix(input_matrix, "Input Matrix");

        const std::vector<std::size_t> node_ids{0,0};
        auto vec_matrix_res = split_matrix_vertically(input_matrix, node_ids);
        if(!vec_matrix_res){
            return vec_matrix_res.error().propagate();
        }
        auto& vec_matrix = *vec_matrix_res;
        for(const auto& mat: vec_matrix)
        {
            print_matrix(mat, "Split Matrix");
        }
        return{};
    };
}

auto main() -> int
{
    test_horizontal_split();
    test_vertical_split();
    return EXIT_SUCCESS;
}