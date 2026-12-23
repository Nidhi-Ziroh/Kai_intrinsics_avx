#pragma once

#include "core/error/error.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    struct classification_head_weights
    {
        using value_type = __bf16;

        using matrix_type = tiled::row_row_major_numa_bf16;

        std::vector<matrix_type> m_weight;

        explicit classification_head_weights(std::vector<matrix_type> tiled_weight)
            : m_weight(std::move(tiled_weight))
        {
        }

        static auto construct(const basic::matrix<__bf16, row_major>& w1)
            -> std::expected<classification_head_weights, status::error>;
    };

}