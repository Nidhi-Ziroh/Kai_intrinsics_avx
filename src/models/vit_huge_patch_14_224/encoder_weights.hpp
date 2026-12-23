#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <utility>
#include <vector>

namespace model {
    namespace vit_huge {
        struct attention_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type q;
            matrix_type k;
            matrix_type v;
            matrix_type o;

            matrix_type q_bias;
            matrix_type k_bias;
            matrix_type v_bias;
            matrix_type o_bias;

            attention_weights(
                matrix_type q,
                matrix_type k,
                matrix_type v,
                matrix_type o,
                matrix_type q_bias,
                matrix_type k_bias,
                matrix_type v_bias,
                matrix_type o_bias) noexcept
                : q(std::move(q)),
                  k(std::move(k)),
                  v(std::move(v)),
                  o(std::move(o)),
                  q_bias(std::move(q_bias)),
                  k_bias(std::move(k_bias)),
                  v_bias(std::move(v_bias)),
                  o_bias(std::move(o_bias))
            {
            }

            static auto construct(
                matrix_type q,
                matrix_type k,
                matrix_type v,
                matrix_type o,
                matrix_type q_bias,
                matrix_type k_bias,
                matrix_type v_bias,
                matrix_type o_bias) noexcept -> attention_weights
            {
                return {
                    std::move(q),      std::move(k),      std::move(v),      std::move(o),
                    std::move(q_bias), std::move(k_bias), std::move(v_bias), std::move(o_bias)
                };
            }
        };

        struct mlp_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type up_proj;   // intermediate_dense
            matrix_type down_proj; // output_dense

            matrix_type up_bias;
            matrix_type down_bias;

            mlp_weights(
                matrix_type up_proj,
                matrix_type down_proj,
                matrix_type up_bias,
                matrix_type down_bias) noexcept
                : up_proj(std::move(up_proj)),
                  down_proj(std::move(down_proj)),
                  up_bias(std::move(up_bias)),
                  down_bias(std::move(down_bias))
            {
            }

            static auto construct(
                matrix_type up_proj,
                matrix_type down_proj,
                matrix_type up_bias,
                matrix_type down_bias) noexcept -> mlp_weights
            {
                return { std::move(up_proj),
                         std::move(down_proj),
                         std::move(up_bias),
                         std::move(down_bias) };
            }
        };

        struct encoder_block_weights
        {
            using value_type = __bf16;

            std::vector<value_type> ln_before_weight;
            std::vector<value_type> ln_before_bias;

            attention_weights attn;

            std::vector<value_type> ln_after_weight;
            std::vector<value_type> ln_after_bias;

            mlp_weights mlp;

            encoder_block_weights(
                std::vector<value_type> ln_before_weight,
                std::vector<value_type> ln_before_bias,
                attention_weights attn,
                std::vector<value_type> ln_after_weight,
                std::vector<value_type> ln_after_bias,
                mlp_weights mlp) noexcept
                : ln_before_weight(std::move(ln_before_weight)),
                  ln_before_bias(std::move(ln_before_bias)),
                  attn(std::move(attn)),
                  ln_after_weight(std::move(ln_after_weight)),
                  ln_after_bias(std::move(ln_after_bias)),
                  mlp(std::move(mlp))
            {
            }

            static auto construct(
                std::vector<value_type> ln_before_weight,
                std::vector<value_type> ln_before_bias,
                attention_weights attn,
                std::vector<value_type> ln_after_weight,
                std::vector<value_type> ln_after_bias,
                mlp_weights mlp) noexcept -> encoder_block_weights
            {
                return { std::move(ln_before_weight), std::move(ln_before_bias), std::move(attn),
                         std::move(ln_after_weight),  std::move(ln_after_bias),  std::move(mlp) };
            }
        };

        struct encoder_weights
        {
            encoder_block_weights layer_wts;
        };
    } // namespace vit_huge
} // namespace model