#pragma once

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "models/mistral-7b/decoder_weights.hpp"
#include "models/mistral-7b/hf_weights.hpp"

#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mistral_7b {
    auto hf_load_weights(
        const std::unordered_map<std::string, safe_tensor::tensor>& raw,
        model::mistral_7b::hf_weights& model,
        const std::size_t num_layers) -> std::expected<void, status::error>;
} // namespace mistral_7b
