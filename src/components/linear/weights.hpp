#pragma once

#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"

#include <cstddef>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    struct linear_weights
    {
        using value_type       = __bf16;
        using matrix_type      = tiled::row_row_major_numa_bf16;
        using matrix_type_fp32 = tiled::row_row_major_numa_fp32;

        std::vector<matrix_type> weight;
        std::vector<matrix_type> bias;
        std::vector<matrix_type_fp32> bias_fp32;

        explicit linear_weights(
            std::vector<matrix_type> weight_vec,
            std::vector<matrix_type> bias_vec,
            std::vector<matrix_type_fp32> bias_fp32_vec)
            : weight(std::move(weight_vec)),
              bias(std::move(bias_vec)),
              bias_fp32(std::move(bias_fp32_vec))
        {
        }

        explicit linear_weights(std::vector<matrix_type> weight_vec)
            : weight(std::move(weight_vec))
        {
        }

        [[nodiscard]] static auto construct(
            basic::matrix<__bf16, row_major>& weight_matrix,
            basic::matrix<__bf16, row_major>& bias_matrix) noexcept
            -> std::expected<linear_weights, status::error>;

        [[nodiscard]] static auto
        construct_without_bias(basic::matrix<__bf16, row_major>& weight_matrix) noexcept
            -> std::expected<linear_weights, status::error>;
    };

} // namespace weights
