#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "encoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace bert {
        struct hf_weights
        {
            std::optional<basic::matrix<__bf16, row_major>> word_embeddings;
            std::optional<basic::matrix<__bf16, row_major>> position_embeddings;
            std::optional<basic::matrix<__bf16, row_major>> token_type_embeddings;

            std::optional<std::vector<__bf16>> embedding_ln_gamma;
            std::optional<std::vector<__bf16>> embedding_ln_beta;

            std::vector<std::optional<bert::encoder_weights>> layers;

            std::optional<basic::matrix<__bf16, row_major>> mlm_transform_weight;
            std::optional<basic::matrix<__bf16, row_major>> mlm_transform_bias;

            std::optional<std::vector<__bf16>> mlm_ln_gamma;
            std::optional<std::vector<__bf16>> mlm_ln_beta;

            std::optional<basic::matrix<__bf16, row_major>> lm_head_weight;
            std::optional<basic::matrix<__bf16, row_major>> lm_head_bias;

            auto is_valid() const noexcept -> bool
            {
                return word_embeddings.has_value() && position_embeddings.has_value() &&
                       token_type_embeddings.has_value() && embedding_ln_gamma.has_value() &&
                       embedding_ln_beta.has_value() && !layers.empty() &&
                       mlm_transform_weight.has_value() && mlm_ln_gamma.has_value() &&
                       lm_head_weight.has_value();
            }
        };

    } // namespace bert
} // namespace model