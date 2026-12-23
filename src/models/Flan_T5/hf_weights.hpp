#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include "decoder_weights.hpp"
#include "encoder_weights.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace Flan_T5 {

        struct hf_weights
        {
            using value_type = __bf16;

            std::optional<basic::matrix<value_type, row_major>> shared_embedding;

            std::optional<basic::matrix<__bf16, row_major>> encoder_relative_bias_encoding;
            std::optional<basic::matrix<__bf16, row_major>> decoder_relative_bias_encoding;

            std::optional<Flan_T5_decoder::decoder_weights> decoder;
            std::optional<Flan_T5_encoder::encoder_weights> encoder;

            std::optional<std::vector<__bf16>> encoder_final_layer_norm;
            std::optional<std::vector<__bf16>> decoder_final_layer_norm;

            std::optional<basic::matrix<value_type, row_major>> lm_head;

            auto is_valid() const noexcept -> bool
            {
                return shared_embedding.has_value() && encoder.has_value() && decoder.has_value() &&
                       lm_head.has_value() && encoder_relative_bias_encoding.has_value() &&
                       decoder_relative_bias_encoding.has_value() &&
                       encoder_final_layer_norm.has_value() && decoder_final_layer_norm.has_value();
            }
        };

    } // namespace Flan_T5
} // namespace model