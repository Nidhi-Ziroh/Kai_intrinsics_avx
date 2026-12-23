#pragma once

#include "../../components/loader/common/safe_tensor_loader.hpp"
#include "../../components/loader/gpt-2/hf_weight_loader.hpp"
#include "../../components/loader/gpt-2/hf_weights.hpp"

#include <print>
#include <utility>

inline void run_test_loader()
{
    hf_weights model{};
    auto maybe_safetensorL = safe_tensor_loader::load("src/components/loader/model.safetensors");
    auto safetensorL       = std::move(*maybe_safetensorL);
    auto result            = load_weights(safetensorL.get_tensors(), model, 12); // no. of decoders

    if (!result)
    {
        std::println("load failed: {}", result.error().message());
        return;
    }
    if (!model.is_valid()) { std::print("not loaded"); }

    std::println(
        "R: {}, C: {}",
        model.decoders[11].layer_wts.attention_wts.bias.rows(),
        model.decoders[11].layer_wts.attention_wts.bias.cols());
    std::println("model loaded successfully");
}