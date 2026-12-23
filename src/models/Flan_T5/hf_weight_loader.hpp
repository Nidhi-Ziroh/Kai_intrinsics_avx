#pragma once

#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "models/Flan_T5/decoder_weights.hpp"
#include "models/Flan_T5/encoder_weights.hpp"
#include "models/Flan_T5/hf_weights.hpp"

#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
namespace model {
    namespace Flan_T5 {
        auto hf_load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::Flan_T5::hf_weights& model,
            const configs::model_config& config) -> std::expected<void, status::error>;
    } // namespace Flan_T5
} // namespace model