#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace gemma4_e4b_it {
        struct hf_weights
        {

            std::optional<tiled::matrix<__bf16, row_major, row_major>> token_embedding;

            std::vector<std::optional<gemma4_e4b_it::decoder_weights>> decoders; // 42

            std::optional<std::vector<__bf16>> final_rmsnorm;        // [2560], no +1
            std::optional<basic::matrix<__bf16, row_major>> lm_head;

            std::optional<basic::matrix<__bf16, row_major>> ple_embedding;

            std::optional<basic::matrix<__bf16, row_major>> ple_model_projection;

            std::optional<std::vector<__bf16>> ple_projection_norm;

            auto is_valid() const noexcept -> bool
            {
                return token_embedding.has_value() && final_rmsnorm.has_value() &&
                       lm_head.has_value() && ple_embedding.has_value() &&
                       ple_model_projection.has_value() && ple_projection_norm.has_value() &&
                       !decoders.empty();
            }
        };
    } // namespace gemma4_e4b_it
} // namespace model