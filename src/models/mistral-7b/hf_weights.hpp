#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "models/mistral-7b/decoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace mistral_7b {
        struct hf_weights
        {
            std::optional<tiled::matrix<__bf16, row_major, row_major>> token_embedding;
            std::vector<std::optional<mistral_7b::decoder_weights>> decoders;

            std::optional<std::vector<__bf16>> final_rmsnorm;
            std::optional<basic::matrix<__bf16, row_major>> lm_head;

            auto is_valid() const noexcept -> bool
            {
                return token_embedding.has_value() && final_rmsnorm.has_value() &&
                       lm_head.has_value() && !decoders.empty();
            }
        };
    } // namespace mistral_7b
}
