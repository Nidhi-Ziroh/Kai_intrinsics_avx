#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"

#include "core/matrices/matrix_logger.hpp"
#include "models/vit_huge_patch_14_224/hf_weight_loader.hpp"
#include "models/vit_huge_patch_14_224/hf_weights.hpp"
#include "models/vit_huge_patch_14_224/transformer.hpp"

#include "core/matrices/tiled/matrix.hpp"
#include "runtime/inference_params.hpp"

#include <math.h>

#include <cstddef>
#include <fstream>
#include <iostream>
#include <optional>
#include <print>
#include <utility>

inline void run_vit_model()
{
    // 1. Load safetensors
    model::vit_huge::hf_weights model{};

    auto maybe_safetensor = safe_tensor_loader::load(
        "/home/intel/ziroh/kanishka/kai_intrinsics/src/models/vit_huge_patch_14_224/"
        "vit_huge_weights/model.safetensors");

    auto safetensor = std::move(*maybe_safetensor);

    auto result = hf_load_weights(safetensor.get_tensors(), model, 32);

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
        257,          // context_len
        1280,         // hidden dim
        16,           // num_heads
        16,           // num_kv_heads
        80,           // head_dim
        32,           // num_blocks
        1e-12F,       // rms_norm_eps
        10000.0F,     // rope_theta (unused)
        5120,         // inner_dim
        10,           // num_classes
        "vit-huge",   // model name
        {},           // eos ids
        std::nullopt, // group_norm_groups
        std::nullopt, // partial_rotatory_factor
        std::nullopt, // sliding_window_size
        224,          // image_size
        14,           // patch_size
        3             // num_channels
    );

    std::cout << "Model config constructed\n";
    // 3. Construct transformer
    auto T = model::vit_huge::transformer::construct(C, std::move(model));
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
    constexpr std::size_t patch_size  = 14;

    auto maybe_image = matrix_type::construct(img_channel, H * W, img_channel, W);
    if (!maybe_image)
    {
        std::println("image matrix creation failed: {}", maybe_image.error().message());
        return;
    }

    auto image = std::move(*maybe_image);

    std::ifstream file(
        "/home/intel/ziroh/kanishka/kai_intrinsics/tests/model_tests/vit_huge_patch_14_224/"
        "test_image2.txt");

    if (!file)
    {
        std::cout << "Failed to open image file\n";
        return;
    }

    float value     = NAN;
    std::size_t idx = 0;

    while (file >> value) { image.data()[idx++] = static_cast<__bf16>(value); }

    std::cout << "Image loaded: " << idx << " values\n";

    std::cout << "Running forward pass\n";

    for (int iteration = 0; iteration < 2; ++iteration)
    {
        std::println("Iteration {}", iteration);

        configs::inference_param params;
        params.max_length = 512;

        auto m_batch = configs::batch_config::construct();
        m_batch.add(configs::prompt_metadata::construct(0, 257, 0, params.max_length));

        logging::print_matrix(image, "Image");

        auto pred_class = T->forward(image, m_batch);

        std::println("Predicted class: {} (confidence {})", pred_class.class_id, pred_class.confidence);
    }
    T->reset();
}

auto main() -> int
{
    run_vit_model();
    return 0;
}