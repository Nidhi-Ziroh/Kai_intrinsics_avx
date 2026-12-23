#pragma once

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "models/gemma2_2b_it/decoder_weights.hpp"
#include "models/gemma2_2b_it/hf_weights.hpp"

#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gemma2_2b_it {
    auto hf_load_weights(
        const std::unordered_map<std::string, safe_tensor::tensor>& raw,
        model::gemma2_2b_it::hf_weights& model,
        const std::size_t num_layers) -> std::expected<void, status::error>;
} // namespace gemma2_2b_it