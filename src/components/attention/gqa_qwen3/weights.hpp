#pragma once

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/kernel/pack_b.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "optimizer/model_planner.hpp"
#include <cstddef>
#include <cstdio>
#include <expected>
#include <mutex>
#include <optional>
#include <print>
#include <ranges>
#include <utility>
#include <vector>

namespace qk_norm {
    namespace weights {
        struct gqa_weights
        {
            using value_type             = __bf16;
            using matrix_type            = tiled::row_row_major_numa_bf16;
            using matrix_type_fp32       = tiled::row_row_major_numa_fp32;
            using basic_matrix_type      = basic::matrix<__bf16, row_major>;
            using basic_matrix_fp32_type = basic::matrix<float, row_major>;

            std::vector<matrix_type> weight_q;
            std::vector<matrix_type> weight_k;
            std::vector<matrix_type> weight_v;

            std::optional<std::vector<matrix_type>> bias_q; // May be deprecated
            std::optional<std::vector<matrix_type>> bias_k; // May be deprecated
            std::optional<std::vector<matrix_type>> bias_v; // May be deprecated
            std::optional<std::vector<matrix_type>> bias_o; // May be deprecated
            std::optional<std::vector<matrix_type_fp32>> bias_q_fp32;
            std::optional<std::vector<matrix_type_fp32>> bias_k_fp32;
            std::optional<std::vector<matrix_type_fp32>> bias_v_fp32;
            std::optional<std::vector<matrix_type_fp32>> bias_o_fp32;

            std::vector<matrix_type> weight_o;

            // Qwen3's architectural delta: a per-head RMSNorm gamma applied to Q and
            // K between the projection and RoPE. Qwen2.5 has a QKV bias instead.
            std::vector<value_type> q_norm;
            std::vector<value_type> k_norm;

            // Populated only when KAI_QKV_PER_NODE is set. Each node stores a group.
            std::vector<matrix_type> weight_q_per_node;
            std::vector<matrix_type> weight_k_per_node;
            std::vector<matrix_type> weight_v_per_node;
            std::vector<matrix_type_fp32> bias_q_per_node_fp32;
            std::vector<matrix_type_fp32> bias_k_per_node_fp32;
            std::vector<matrix_type_fp32> bias_v_per_node_fp32;

            explicit gqa_weights(
                std::vector<matrix_type> query_weight,
                std::vector<matrix_type> key_weight,
                std::vector<matrix_type> value_weight,
                std::vector<matrix_type> q_bias,
                std::vector<matrix_type> k_bias,
                std::vector<matrix_type> v_bias,
                std::vector<matrix_type> output_weight,
                std::optional<std::vector<matrix_type>> output_bias);

            explicit gqa_weights(
                std::vector<matrix_type> query_weight,
                std::vector<matrix_type> key_weight,
                std::vector<matrix_type> value_weight,
                std::vector<matrix_type> output_weight)
                : weight_q(std::move(query_weight)),
                  weight_k(std::move(key_weight)),
                  weight_v(std::move(value_weight)),
                  weight_o(std::move(output_weight))
            {
            }

            auto build_qkv_per_node_split(
                const configs::model_config& config,
                const basic_matrix_type& query_weight,
                const basic_matrix_type& key_weight,
                const basic_matrix_type& value_weight,
                const basic_matrix_type& q_bias,
                const basic_matrix_type& k_bias,
                const basic_matrix_type& v_bias) -> std::expected<void, status::error>;

            [[deprecated]] static auto construct_deprecated(
                const configs::model_config& model_config,
                const basic_matrix_type& query_weight,
                const basic_matrix_type& key_weight,
                const basic_matrix_type& value_weight,
                const basic_matrix_type& q_bias,
                const basic_matrix_type& k_bias,
                const basic_matrix_type& v_bias,
                const basic_matrix_type& output_weight,
                std::optional<basic_matrix_type> output_bias = std::nullopt) noexcept
                -> std::expected<gqa_weights, status::error>;

            [[deprecated]] [[nodiscard]] static auto construct(
                const configs::model_config& config,
                const basic_matrix_type& query_weight,
                const basic_matrix_type& key_weight,
                const basic_matrix_type& value_weight,
                const basic_matrix_type& output_weight) noexcept
                -> std::expected<gqa_weights, status::error>;

            [[nodiscard]] static auto construct(
                const configs::model_config& config,
                basic_matrix_type& query_weight,
                basic_matrix_type& key_weight,
                basic_matrix_type& value_weight,
                basic_matrix_type& q_bias,
                basic_matrix_type& k_bias,
                basic_matrix_type& v_bias,
                basic_matrix_type& output_weight,
                std::optional<std::vector<matrix_type>> relative_bias_encoding = std::nullopt)
                -> std::expected<gqa_weights, status::error>;

            /** Qwen3 entry point: no QKV bias, but Q/K RMSNorm gammas. */
            [[nodiscard]] static auto construct(
                const configs::model_config& config,
                basic_matrix_type& query_weight,
                basic_matrix_type& key_weight,
                basic_matrix_type& value_weight,
                std::vector<value_type> query_norm,
                std::vector<value_type> key_norm,
                basic_matrix_type& output_weight) -> std::expected<gqa_weights, status::error>;

            static auto construct_with_o_bias(
                const configs::model_config& config,
                basic_matrix_type& query_weight,
                basic_matrix_type& key_weight,
                basic_matrix_type& value_weight,
                basic_matrix_type& q_bias,
                basic_matrix_type& k_bias,
                basic_matrix_type& v_bias,
                basic_matrix_type& output_weight,
                basic_matrix_type& o_bias) -> std::expected<gqa_weights, status::error>;

            static auto construct_vit_huge_weights(
                const configs::model_config& config,
                basic_matrix_type& query_weight,
                basic_matrix_type& key_weight,
                basic_matrix_type& value_weight,
                basic_matrix_type& q_bias,
                basic_matrix_type& k_bias,
                basic_matrix_type& v_bias,
                basic_matrix_type& output_weight,
                basic_matrix_type& o_bias) -> std::expected<gqa_weights, status::error>;
        };
    } // namespace weights
} // namespace qk_norm