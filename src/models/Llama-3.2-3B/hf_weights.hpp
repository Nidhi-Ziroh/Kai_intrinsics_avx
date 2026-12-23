#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"

#include <optional>
#include <vector>
namespace model {
    namespace llama_3_2_3B {
        struct hf_weights
        {
            std::optional<tiled::matrix<__bf16, row_major, row_major>> token_embedding;
            std::vector<std::optional<llama_3_2_3B::decoder_weights>> decoders;

            std::optional<std::vector<__bf16>> final_rmsnorm;
            std::optional<basic::matrix<__bf16, row_major>> lm_head;

            auto is_valid() const noexcept -> bool
            {
                return token_embedding.has_value() && final_rmsnorm.has_value() &&
                       lm_head.has_value() && !decoders.empty();
            }
        };
    } // namespace llama_3_2_3B
} // namespace model