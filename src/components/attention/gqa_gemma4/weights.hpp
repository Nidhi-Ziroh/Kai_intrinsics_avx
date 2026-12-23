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
#include <vector>

namespace weights {

    struct gqa_weights_gemma4
    {
        using value_type        = __bf16;
        using matrix_type       = tiled::row_row_major_numa_bf16;
        using basic_matrix_type = basic::matrix<value_type, row_major>;

        std::vector<matrix_type> weight_q;
        std::vector<matrix_type> weight_k; // empty for KV-shared layers
        std::vector<matrix_type> weight_v; // empty for KV-shared layers

        std::vector<value_type> q_norm;
        std::vector<value_type> k_norm; // empty for KV-shared layers

        std::vector<matrix_type> weight_o;

        auto has_kv() const noexcept -> bool { return !weight_k.empty() && !weight_v.empty(); }

        // key_weight / value_weight / key_norm: nullptr for KV-shared layers.
        static auto construct(
            const configs::model_config& config,
            basic_matrix_type& query_weight,
            basic_matrix_type* key_weight,
            basic_matrix_type* value_weight,
            std::vector<value_type>& query_norm,
            std::vector<value_type>* key_norm,
            basic_matrix_type& output_weight) -> std::expected<gqa_weights_gemma4, status::error>;
    };
} // namespace weights