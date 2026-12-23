#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "models/gemma2_2b_it/decoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace gemma2_2b_it {
        struct hf_weights
        {
            std::optional<basic::matrix<__bf16, row_major>> token_embedding;
            std::vector<std::optional<model::gemma2_2b_it::decoder_weights>> decoders;

            std::optional<std::vector<__bf16>> final_norm;
            std::optional<basic::matrix<__bf16, row_major>> lm_head;

            auto is_valid() const noexcept -> bool
            {
                return token_embedding.has_value() && final_norm.has_value() && !decoders.empty();
            }
        };
    } // namespace gemma2_2b_it
}