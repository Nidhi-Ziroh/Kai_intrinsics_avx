#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include <utility>
#include <vector>

namespace model {
    namespace Flan_T5_decoder {
        struct attention_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type q;
            matrix_type k;
            matrix_type v;
            matrix_type o;

            attention_weights(matrix_type q, matrix_type k, matrix_type v, matrix_type o) noexcept
                : q(std::move(q)), k(std::move(k)), v(std::move(v)), o(std::move(o))
            {
            }

            static auto
            construct(matrix_type q, matrix_type k, matrix_type v, matrix_type o) noexcept
                -> attention_weights
            {
                return { std::move(q), std::move(k), std::move(v), std::move(o) };
            }
        };

        struct DenseReluDense
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type wi_0;
            matrix_type wi_1;
            matrix_type wo;

            DenseReluDense(matrix_type wi_0, matrix_type wi_1, matrix_type wo) noexcept
                : wi_0(std::move(wi_0)), wi_1(std::move(wi_1)), wo(std::move(wo))
            {
            }

            static auto construct(matrix_type wi_0, matrix_type wi_1, matrix_type wo) noexcept
                -> DenseReluDense
            {
                return { std::move(wi_0), std::move(wi_1), std::move(wo) };
            }
        };

        struct block_layer_weights
        {
            std::vector<__bf16> self_attn_norm;
            std::vector<__bf16> cross_attn_norm;
            std::vector<__bf16> dense_norm;

            attention_weights self_attn;
            attention_weights cross_attn;
            DenseReluDense dense;

            block_layer_weights(
                std::vector<__bf16> self_attn_norm,
                std::vector<__bf16> cross_attn_norm,
                std::vector<__bf16> dense_norm,
                attention_weights self_attn,
                attention_weights cross_attn,
                DenseReluDense dense) noexcept
                : self_attn_norm(std::move(self_attn_norm)),
                  cross_attn_norm(std::move(cross_attn_norm)),
                  dense_norm(std::move(dense_norm)),
                  self_attn(std::move(self_attn)),
                  cross_attn(std::move(cross_attn)),
                  dense(std::move(dense))
            {
            }

            static auto construct(
                std::vector<__bf16> self_attn_norm,
                std::vector<__bf16> cross_attn_norm,
                std::vector<__bf16> dense_norm,
                attention_weights self_attn,
                attention_weights cross_attn,
                DenseReluDense dense) noexcept -> block_layer_weights
            {
                return { std::move(self_attn_norm), std::move(cross_attn_norm),
                         std::move(dense_norm),     std::move(self_attn),
                         std::move(cross_attn),     std::move(dense) };
            }
        };

        struct decoder_weights
        {
            std::vector<block_layer_weights> blocks;

            decoder_weights(std::vector<block_layer_weights> blocks) noexcept
                : blocks(std::move(blocks))
            {
            }

            static auto construct(std::vector<block_layer_weights> blocks) noexcept
                -> decoder_weights
            {
                return { std::move(blocks) };
            }
        };
    } // namespace Flan_T5_decoder
} // namespace model