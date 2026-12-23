#pragma once

#include "core/error/error.hpp"
#include "core/kernel/conversions.hpp"
#include "core/kernel/pack_b.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {
    struct lm_head_weights
    {
        using value_type  = __bf16;
        using matrix_type = tiled::matrix<value_type, row_major, row_major>;

        std::size_t m_actual_cols;
        std::vector<matrix_type> m_weight;
        std::vector<tiled::row_row_major_numa_bf16> m_weight_padded;

        explicit lm_head_weights(
            std::vector<matrix_type> tiled_weight,
            std::vector<tiled::row_row_major_numa_bf16> tiled_weight_padded,
            std::size_t actual_cols)
            : m_weight(std::move(tiled_weight)),
              m_weight_padded(std::move(tiled_weight_padded)),
              m_actual_cols(actual_cols)
        {
        }

        static auto construct(const basic::matrix<__bf16, row_major>& w1)
            -> std::expected<lm_head_weights, status::error>;
    };

} // namespace weights