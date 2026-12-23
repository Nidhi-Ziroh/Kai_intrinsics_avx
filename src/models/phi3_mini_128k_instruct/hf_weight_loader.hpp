#pragma once

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"

#include "hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>

namespace model {
    namespace phi3_mini_128k_instruct {
        auto load_hf_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::phi3_mini_128k_instruct::hf_weights& model) -> std::expected<void, status::error>;
    }
} // namespace phi3_mini_128k_instruct}