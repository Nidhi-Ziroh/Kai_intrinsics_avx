#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace model {
    namespace phi4_mini_instruct {
        struct norm
        {
            std::optional<std::vector<__bf16>> weight;

            auto is_valid() const -> bool { return weight.has_value(); }
        };

        struct attention_wt
        {
            std::optional<basic::matrix<__bf16, row_major>> o_proj_weight;
            std::optional<basic::matrix<__bf16, row_major>> qkv_proj_weight;

            auto is_valid() const -> bool
            {
                return qkv_proj_weight.has_value() && o_proj_weight.has_value();
            }
        };

        struct mlp
        {
            std::optional<basic::matrix<__bf16, row_major>> down_proj_weight;
            std::optional<basic::matrix<__bf16, row_major>> gate_up_proj_weight;

            auto is_valid() const -> bool
            {
                return gate_up_proj_weight.has_value() && down_proj_weight.has_value();
            }
        };

        struct layer_weight
        {
            norm input_layernorm;
            mlp mlp_weights;
            norm post_attn_layernorm;
            attention_wt attn;

            auto is_valid() const -> bool
            {
                return input_layernorm.is_valid() && attn.is_valid() &&
                       post_attn_layernorm.is_valid() && mlp_weights.is_valid();
            }
        };

        struct hf_weights
        {
            std::optional<basic::matrix<__bf16, row_major>> token_embedding;
            std::vector<layer_weight> blocks;
            norm final_layernorm;
            std::optional<basic::matrix<__bf16, row_major>> lm_head;

            auto get_block(std::size_t index) -> layer_weight* { return &blocks[index]; }

            auto block_count() const -> int { return static_cast<int>(blocks.size()); }

            auto is_valid() const -> bool
            {
                if (!token_embedding.has_value()) { return false; }
                if (!final_layernorm.is_valid()) { return false; }
                if (!lm_head.has_value()) { return false; }
                for (const auto& block : blocks)
                {
                    if (!block.is_valid()) { return false; }
                }
                return true;
            }

            hf_weights(std::size_t num_layer)
                : blocks(num_layer)
            {
            }
        };
    } // namespace phi4_mini_instruct
} // namespace model