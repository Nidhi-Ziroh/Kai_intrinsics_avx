#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "hf_weights.hpp"

#include <charconv>
#include <cstddef>
#include <expected>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace model {
    namespace whisper {
        auto hf_load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::whisper::hf_weights& model,
            configs::model_config& config) -> std::expected<void, status::error>;
    } // namespace whisper
} // namespace model