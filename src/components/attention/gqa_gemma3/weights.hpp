#pragma once

#include "components/config/model_config.hpp"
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
    struct gqa_weights_qknorm
    {
        using value_type        = __bf16;
        using matrix_type       = tiled::matrix<value_type, row_major, row_major>;
        using matrix_type_fp32  = tiled::matrix<float, row_major, row_major>;
        using basic_matrix_type = basic::matrix<value_type, row_major>;

        std::vector<matrix_type> weight_q;
        std::vector<matrix_type> weight_k;
        std::vector<matrix_type> weight_v;

        std::vector<value_type> q_norm;
        std::vector<value_type> k_norm;

        std::vector<matrix_type> weight_o;

        static auto construct(
            const configs::model_config& config,
            basic_matrix_type& query_weight,
            basic_matrix_type& key_weight,
            basic_matrix_type& value_weight,
            std::vector<value_type>& query_norm,
            std::vector<value_type>& key_norm,
            basic_matrix_type& output_weight) -> std::expected<gqa_weights_qknorm, status::error>;
    };
} // namespace weights