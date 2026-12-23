#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"

#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "models/vit_base_patch_16_224/hf_weight_loader.hpp"
#include "models/vit_base_patch_16_224/hf_weights.hpp"
#include "models/vit_base_patch_16_224/transformer.hpp"

#include "core/matrices/numa_allocator.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "runtime/inference_params.hpp"

#include <math.h>

#include <cstddef>
#include <fstream>
#include <iostream>
#include <optional>
#include <print>
#include <utility>
#include <vector>

inline void run_vit_model()
{
    // 1. Load safetensors
    model::vit_base::hf_weights model{};

    auto maybe_safetensor = safe_tensor_loader::load(
        "/home/igneta/ziroh/weights/vit_base/"
        "model.safetensors");

    auto safetensor = std::move(*maybe_safetensor);

    auto result = hf_load_weights(safetensor.get_tensors(), model, 12);

    if (!result)
    {
        std::println("load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid()) { std::cout << "Model weights invalid\n"; }
    else
    {
        std::cout << "Model weights valid\n";
    }

    std::cout << "Safetensors loaded\n";

    // 2. Model config
    auto C = configs::model_config::construct(
        197, // context_len
        768, // hidden dim
        16,  // num_heads
        16,  // num_kv_heads
        64,
        12,           // num_blocks
        1e-12F,       // rms_norm_eps
        10000.0F,     // rope_theta (unused)
        3072,         // inner_dim
        1024,         // num_classes
        "vit-large",  // model name
        {},           // eos ids
        std::nullopt, // group_norm_groups
        std::nullopt, // partial_rotatory_factor
        std::nullopt, // sliding_window_size
        224,          // image_size
        16,           // patch_size
        3             // num_channels
    );

    std::cout << "Model config constructed\n";
    // 3. Construct transformer
    auto T = model::vit_base::transformer::construct(C, std::move(model));
    std::cout << "Transformer construction attempted\n";

    if (!T)
    {
        std::println("transformer construct failed: {}", T.error().message());
        return;
    }

    std::cout << "Transformer constructed\n";

    /**
     * Load test image
     * Python preprocessing output shape:
     * (3, 224, 224)
     */

    using matrix_type = tiled::row_row_major_numa_bf16;

    constexpr std::size_t img_channel = 3;
    constexpr std::size_t H           = 224;
    constexpr std::size_t W           = 224;
    constexpr std::size_t patch_size  = 16;

    auto maybe_image = matrix_type::construct(img_channel, H * W, img_channel, W);
    if (!maybe_image)
    {
        std::println("image matrix creation failed: {}", maybe_image.error().message());
        return;
    }

    auto image = std::move(*maybe_image);

    std::ifstream file(
        "/home/igneta/ziroh/runtime/tests/model_tests/vit_base_patch_16_224/"
        "test_image.txt");

    if (!file)
    {
        std::cout << "Failed to open image file\n";
        return;
    }

    float value       = NAN;
    std::size_t idx   = 0;
    auto input_vector = std::vector<float>(3 * 224 * 224, 0);
    while (file >> value) { input_vector[idx++] = (value); }

    std::cout << "Image loaded: " << idx << " values\n";

    std::cout << "Running forward pass\n";

    configs::inference_param params;
    params.max_length = 256;
    auto m_batch      = configs::batch_config::construct();
    m_batch.add(configs::prompt_metadata::construct(0, 197, 0, params.max_length));

    logging::print_matrix(image, "Image");
    auto pred_class = T->forward(input_vector, m_batch);

    // if (!pred_class.has_value())
    // {
    //     std::println("Prediction failed");
    //     return;
    // }

    // expected predicted class: 285
    std::println("Predicted class: {} (confidence {})", pred_class.class_id, pred_class.confidence);
}

auto main() -> int
{
    run_vit_model();
    return 0;
}