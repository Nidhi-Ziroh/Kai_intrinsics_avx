#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <utility>
#include <vector>
namespace model {
    namespace qwen3 {
        struct attention_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type q;
            matrix_type k;
            matrix_type v;
            std::vector<__bf16> q_norm;
            std::vector<__bf16> k_norm;
            matrix_type o;

            attention_weights(
                matrix_type q,
                matrix_type k,
                matrix_type v,
                std::vector<__bf16> q_norm,
                std::vector<__bf16> k_norm,
                matrix_type o) noexcept
                : q(std::move(q)),
                  k(std::move(k)),
                  v(std::move(v)),
                  q_norm(std::move(q_norm)),
                  k_norm(std::move(k_norm)),
                  o(std::move(o))
            {
            }

            static auto construct(
                matrix_type q,
                matrix_type k,
                matrix_type v,
                std::vector<__bf16> q_norm,
                std::vector<__bf16> k_norm,
                matrix_type o) noexcept -> attention_weights
            {
                return { std::move(q),      std::move(k),      std::move(v),
                         std::move(q_norm), std::move(k_norm), std::move(o) };
            }
        };

        struct mlp_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type gate;
            matrix_type up;
            matrix_type down;

            mlp_weights(matrix_type gate, matrix_type up, matrix_type down) noexcept
                : gate(std::move(gate)), up(std::move(up)), down(std::move(down))
            {
            }

            static auto construct(matrix_type gate, matrix_type up, matrix_type down) noexcept
                -> mlp_weights
            {
                return { std::move(gate), std::move(up), std::move(down) };
            }
        };

        struct block_layer_weights
        {
            std::vector<__bf16> input_rmsnorm;
            std::vector<__bf16> post_attn_rmsnorm;

            attention_weights attn;
            mlp_weights mlp;

            block_layer_weights(
                std::vector<__bf16> input_rmsnorm,
                std::vector<__bf16> post_attn_rmsnorm,
                attention_weights attn,
                mlp_weights mlp) noexcept
                : input_rmsnorm(std::move(input_rmsnorm)),
                  post_attn_rmsnorm(std::move(post_attn_rmsnorm)),
                  attn(std::move(attn)),
                  mlp(std::move(mlp))
            {
            }

            static auto construct(
                std::vector<__bf16> input_rmsnorm,
                std::vector<__bf16> post_attn_rmsnorm,
                attention_weights attn,
                mlp_weights mlp) noexcept -> block_layer_weights
            {
                return { std::move(input_rmsnorm),
                         std::move(post_attn_rmsnorm),
                         std::move(attn),
                         std::move(mlp) };
            }
        };

        struct decoder_weights
        {
            using value_type = __bf16;
            block_layer_weights layer_wts;
        };
    } // namespace qwen3
    // namespace support
} // namespace model