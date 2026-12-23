#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "encoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace vit_base {

        struct hf_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            std::optional<matrix_type> patch_proj_weight;
            std::optional<std::vector<value_type>> patch_proj_bias;

            std::optional<matrix_type> cls_token;

            std::optional<matrix_type> position_embeddings;

            std::vector<std::optional<encoder_weights>> encoders;

            std::optional<std::vector<value_type>> final_ln_weight;
            std::optional<std::vector<value_type>> final_ln_bias;

            std::optional<matrix_type> classifier_weight;
            std::optional<std::vector<value_type>> classifier_bias;

            auto is_valid() const noexcept -> bool
            {
                return patch_proj_weight.has_value() && patch_proj_bias.has_value() &&
                       cls_token.has_value() && position_embeddings.has_value() &&
                       final_ln_weight.has_value() && final_ln_bias.has_value() &&
                       classifier_weight.has_value() && classifier_bias.has_value() &&
                       !encoders.empty();
            }
        };

    } // namespace vit_base
} // namespace model