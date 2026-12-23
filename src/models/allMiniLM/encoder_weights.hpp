#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <utility>
#include <vector>

namespace model {
    namespace allMiniLM {
        struct attention_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type q;
            matrix_type k;
            matrix_type v;

            matrix_type bias_q;
            matrix_type bias_k;
            matrix_type bias_v;

            matrix_type o;
            matrix_type bias_o;

            attention_weights(
                matrix_type q,
                matrix_type k,
                matrix_type v,
                matrix_type bias_q,
                matrix_type bias_k,
                matrix_type bias_v,
                matrix_type o,
                matrix_type bias_o) noexcept
                : q(std::move(q)),
                  k(std::move(k)),
                  v(std::move(v)),
                  bias_q(std::move(bias_q)),
                  bias_k(std::move(bias_k)),
                  bias_v(std::move(bias_v)),
                  o(std::move(o)),
                  bias_o(std::move(bias_o))
            {
            }

            static auto construct(
                matrix_type q,
                matrix_type k,
                matrix_type v,
                matrix_type bias_q,
                matrix_type bias_k,
                matrix_type bias_v,
                matrix_type o,
                matrix_type bias_o) noexcept -> attention_weights
            {
                return { std::move(q),      std::move(k),      std::move(v), std::move(bias_q),
                         std::move(bias_k), std::move(bias_v), std::move(o), std::move(bias_o) };
            }
        };

        struct mlp_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type intermediate;
            matrix_type bias_intermediate;

            matrix_type output;
            matrix_type bias_output;

            mlp_weights(
                matrix_type intermediate,
                matrix_type bias_intermediate,
                matrix_type output,
                matrix_type bias_output) noexcept
                : intermediate(std::move(intermediate)),
                  bias_intermediate(std::move(bias_intermediate)),
                  output(std::move(output)),
                  bias_output(std::move(bias_output))
            {
            }

            static auto construct(
                matrix_type intermediate,
                matrix_type bias_intermediate,
                matrix_type output,
                matrix_type bias_output) noexcept -> mlp_weights
            {
                return { std::move(intermediate),
                         std::move(bias_intermediate),
                         std::move(output),
                         std::move(bias_output) };
            }
        };

        struct block_layer_weights
        {
            std::vector<__bf16> input_ln;
            std::vector<__bf16> input_ln_bias;

            attention_weights attn;
            mlp_weights mlp;

            std::vector<__bf16> post_ln;
            std::vector<__bf16> post_ln_bias;

            block_layer_weights(
                std::vector<__bf16> input_ln,
                std::vector<__bf16> input_ln_bias,
                attention_weights attn,
                mlp_weights mlp,
                std::vector<__bf16> post_ln,
                std::vector<__bf16> post_ln_bias) noexcept
                : input_ln(std::move(input_ln)),
                  input_ln_bias(std::move(input_ln_bias)),
                  attn(std::move(attn)),
                  mlp(std::move(mlp)),
                  post_ln(std::move(post_ln)),
                  post_ln_bias(std::move(post_ln_bias))
            {
            }

            static auto construct(
                std::vector<__bf16> input_ln,
                std::vector<__bf16> input_ln_bias,
                attention_weights attn,
                mlp_weights mlp,
                std::vector<__bf16> post_ln,
                std::vector<__bf16> post_ln_bias) noexcept -> block_layer_weights
            {
                return { std::move(input_ln), std::move(input_ln_bias), std::move(attn),
                         std::move(mlp),      std::move(post_ln),       std::move(post_ln_bias) };
            }
        };

        struct encoder_weights
        {
            using value_type = __bf16;

            block_layer_weights layer_wts;

            explicit encoder_weights(block_layer_weights layer_wts) noexcept
                : layer_wts(std::move(layer_wts))
            {
            }
        };
    } // namespace allMiniLM
} // namespace model