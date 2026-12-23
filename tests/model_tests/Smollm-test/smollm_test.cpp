#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "models/smollm/hf_weight_loader.hpp"
#include "models/smollm/hf_weights.hpp"
#include "models/smollm/transformer.hpp"

#include <cstddef>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

inline void run_smollm()
{

    model::smollm::hf_weights model{};
    auto maybe_safetensorL = safe_tensor_loader::load(
        "/home/anuragh.bhardwaj/new_smollm/kai_intrinsics/SmolLM-135M-Instruct/model.safetensors");
    auto safetensorL = std::move(*maybe_safetensorL);
    auto result      = load_weights(safetensorL.get_tensors(), model);

    if (!result)
    {
        std::println("Safetensor load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid()) { std::print("not loaded"); }
    else
    {
        std::println("Safetensor loaded");
    }

    std::vector<size_t> tokens = {
       13701, 314, 253, 7607, 282
        // 4253, 330, 5920, 3948, 288,  260, 1909,  282,  476, 504, 3236, 282,
        // 29547, 18,  411, 260,  1919, 282, 476,  504,  3236, 282, 29547, 2227, 198, 198, 828,  1780,
        // 56,    277, 30,  2295, 4253, 330, 5920, 3948, 288,  260, 1909,  282,  476, 504, 3236, 282,
        // 29547, 18,  411, 260,  1919, 282, 476,  504,  3236, 282, 29547, 2227, 198, 198, 828,  1780
    };
    /**
     * @brief Expected output
     final_rms_result:
        0.11133    0.20898    0.04834  ...   -0.05127    0.10596   -0.53906
        -0.59375   -0.01514   -0.19141  ...  -0.33789   -0.18262   0.15527
        0.13184    0.18848   -0.44336  ...   -0.33789   -0.68359    0.16699
        ...
        0.49805   -0.49023   -0.21973  ...    0.05566    0.09473   -0.11963
        0.01294    0.26562    0.27539  ...    0.35742   -0.06738    0.55859
        0.07520    0.24023    0.47852  ...   -0.29102   -0.28711    0.91016

        Generated token: 56, 277, 30, 2295, 4253, 330, 5920, 3948, 288, 260, 1909, 282, 476, 504,
     3236, 282
     *
     */

    auto model_config = configs::model_config::construct(
        128,
        /* context_len */ 2048,
        /* vector_dim */ 576,
        /* num_heads */ 9,
        /* num_kv_heads */ 3,
        /* num_blocks */ 30,
        /* rms_norm_eps */ 1e-05,
        /* rope theta */ 1000,
        /* inner_dim */ 1536,
        /* vocab_len */ 49152,
        /* model_name */ "SmolLM-135M",
        /* max seq len */ 128,
        /* eos_ids */ std::unordered_set<std::size_t>{ 2 });

    auto T = model::smollm::transformer::construct(model_config, std::move(model));

    auto generated = T->forward(tokens);
    std::println("Generated token: {}", generated);
    tokens.push_back(generated);
    T->resize_for_next_token();

    for (int i = 0; i < 16; ++i)
    {
        generated = T->forward_next(generated);
        tokens.push_back(generated);
        std::println("Generated token: {}", generated);
        T->resize_for_next_token();
    }
}

auto main() -> int
{
    run_smollm();
    return 0;
}