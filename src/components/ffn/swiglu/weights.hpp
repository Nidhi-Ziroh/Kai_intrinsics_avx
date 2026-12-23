#pragma once

#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include <expected>
#include <utility>
#include <vector>

namespace weights {

    struct ffn_weights
    {
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;
        std::vector<matrix_type> w1;
        std::vector<matrix_type> w2;
        std::vector<matrix_type> w3;

        ffn_weights(
            std::vector<matrix_type> w1,
            std::vector<matrix_type> w2,
            std::vector<matrix_type> w3)
            : w1(std::move(w1)), w2(std::move(w2)), w3(std::move(w3))
        {
        }

        [[deprecated("Directly Pass Basic Matrix Weight")]]
        static auto construct(matrix_type w1, matrix_type w2, matrix_type w3) noexcept
            -> std::expected<ffn_weights, status::error>;

        static auto construct(
            basic::matrix<__bf16, row_major>& w1,
            basic::matrix<__bf16, row_major>& w2,
            basic::matrix<__bf16, row_major>& w3) noexcept
            -> std::expected<ffn_weights, status::error>;
    };

} // namespace weights
