#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "encoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace allMiniLM {
        struct hf_weights
        {
            std::optional<basic::matrix<__bf16, row_major>> word_embeddings;
            std::optional<basic::matrix<__bf16, row_major>> position_embeddings;
            std::optional<basic::matrix<__bf16, row_major>> token_type_embeddings;

            std::optional<std::vector<__bf16>> embedding_ln_gamma;
            std::optional<std::vector<__bf16>> embedding_ln_beta;

            std::vector<std::optional<encoder_weights>> layers;

            std::optional<basic::matrix<__bf16, row_major>> pooler_weight;
            std::optional<basic::matrix<__bf16, row_major>> pooler_bias;

            auto is_valid() const noexcept -> bool
            {
                return word_embeddings.has_value() && position_embeddings.has_value() &&
                       token_type_embeddings.has_value() && embedding_ln_gamma.has_value() &&
                       embedding_ln_beta.has_value() && !layers.empty();
            }
        };

    } // namespace allMiniLM
} // namespace model