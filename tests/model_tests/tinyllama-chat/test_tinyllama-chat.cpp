#pragma once

#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "models/tinyllama-chat/hf_weight_loader.hpp"
#include "models/tinyllama-chat/hf_weights.hpp"
#include "models/tinyllama-chat/transformer.hpp"

#include <cstddef>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

inline void run_tinyllama_chat()
{
    model::tinyllama_chat::hf_weights model{};
    auto maybe_st = safe_tensor_loader::load(
        "/home/intel/ziroh/sushmanth/KAI_INTRINSICS/tinyllama-chat/kai_intrinsics/"
        "tinyllama_weights");

    auto safetensorL = std::move(*maybe_st);
    auto result      = hf_load_weights(safetensorL.get_tensors(), model, /*num_layers=*/22);

    if (!result)
    {
        std::println("load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid()) { std::print("not loaded"); }
    else
    {
        std::println("loaded");
    }

    std::println("TinyLLaMA weights loaded");

    auto C = configs::model_config::construct(
        /*seq_len=*/128,
        /*context_len=*/2048,
        /*vector_dim=*/2048,
        /*num_heads=*/32,
        /*num_kv_heads=*/4,
        /*num_blocks=*/22,
        1e-05F,
        10000.0F,
        /*inner_dim=*/5632,
        /*vocab_len=*/32000,
        "tinyllama-1.1b",
        128,
        std::unordered_set<std::size_t>{ 2 });

    std::vector<std::size_t> tokens{
        1,     29871, 450,   732,   29915, 29879, 263,   6591,  29892, 29871, 29966, 1203,  310,
        9821,  29892, 263,   1445,  29901, 29871, 13,    450,   825,   310,   4512,  29892, 322,
        29915, 29879, 263,   21075, 10787, 13,    1,     29871, 450,   732,   29915, 29879, 263,
        6591,  29892, 29871, 29966, 1203,  310,   9821,  29892, 263,   1445,  29901, 29871, 13,
        450,   825,   310,   4512,  29892, 322,   29915, 29879, 263,   21075, 10787, 13,    1,
        29871, 450,   732,   29915, 29879, 263,   6591,  29892, 29871, 29966, 1203,  310,   9821,
        29892, 263,   1445,  29901, 29871, 13,    450,   825,   310,   4512,  29892, 322,   29915,
        29879, 263,   21075, 10787, 13,    1,     29871, 450,   732,   29915, 29879, 263,   6591,
        29892, 29871, 29966, 1203,  310,   9821,  29892, 263,   1445,  29901, 29871, 13,    450,
        825,   310,   4512,  29892, 322,   29915, 29879, 263,   21075, 10787, 13
    };
    /**
     * @brief Expected output
        final_rms_result:
        -0.45117    0.67969   -0.82812  ...   -3.39062   -0.75781    0.13379
        -0.31055    2.09375   -0.70703  ...    2.68750    2.37500   -0.68750
        -1.23438    0.61328    0.63672  ...   -1.61719   -0.05493    0.07275
        ...
        2.15625    0.71875   -0.96484  ...    2.43750   -0.43164   -0.03125
        -0.38086   0.43164   -0.28711  ...   -8.31250   -0.36328   -0.19043
        2.12500    0.56250   -0.76953  ...  -12.37500   -0.13770   -0.14453

        Generated token: 28401, 29871, 450, 732, 29915, 29879, 263, 6591, 29892, 29871, 13, 450,
     825, 310, 4512, 29892, 322
     *
     */
    auto T         = model::tinyllama_chat::transformer::construct(C, std::move(model));
    auto generated = T->forward(tokens);
    tokens.push_back(generated);
    std::println("Generated token: {}", generated);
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
    run_tinyllama_chat();
    {
        return 0;
    }
}