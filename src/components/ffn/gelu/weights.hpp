#pragma once

#include "core/error/error.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    struct ffn_gelu_weights
    {
        using value_type       = __bf16;
        using matrix_type      = tiled::row_row_major_numa_bf16;
        using matrix_type_fp32 = tiled::row_row_major_numa_fp32;

        std::vector<matrix_type> w1;
        std::vector<matrix_type> w2;

        std::optional<std::vector<matrix_type>> bias_w1;
        std::optional<std::vector<matrix_type>> bias_w2;
        std::optional<std::vector<matrix_type_fp32>> bias_w1_fp32;
        std::optional<std::vector<matrix_type_fp32>> bias_w2_fp32;

        ffn_gelu_weights(
            std::vector<matrix_type> w1,
            std::vector<matrix_type> w2,
            std::optional<std::vector<matrix_type>> bias_w1,
            std::optional<std::vector<matrix_type>> bias_w2,
            std::optional<std::vector<matrix_type_fp32>> bias_w1_fp32,
            std::optional<std::vector<matrix_type_fp32>> bias_w2_fp32)
            : w1(std::move(w1)),
              w2(std::move(w2)),
              bias_w1(std::move(bias_w1)),
              bias_w2(std::move(bias_w2)),
              bias_w1_fp32(std::move(bias_w1_fp32)),
              bias_w2_fp32(std::move(bias_w2_fp32))

        {
        }

        static auto construct(
            basic::matrix<__bf16, row_major>& w1,
            basic::matrix<__bf16, row_major>& w2,
            basic::matrix<__bf16, row_major>& b1,
            basic::matrix<__bf16, row_major>& b2) noexcept
            -> std::expected<ffn_gelu_weights, status::error>;
    };
} // namespace weights
