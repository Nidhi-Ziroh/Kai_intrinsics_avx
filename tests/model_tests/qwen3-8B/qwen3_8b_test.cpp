#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "core/utils/timer.hpp"
#include "models/qwen3/hf_weight_loader.hpp"
#include "models/qwen3/hf_weights.hpp"
#include "models/qwen3/transformer.hpp"
#include "runtime/inference_params.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <iostream>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>


inline void run_qwen3_8B()
{
    model::qwen3::hf_weights model{};
    std::println("loading weight:");
    auto maybe_safetensorL = safe_tensor_loader::load("/home/ubuntu/nidhi/qwen3-8b");
    if (!maybe_safetensorL)
    {
        std::println("Safetensor load failed: {}", maybe_safetensorL.error().message());
        return;
    }
    std::println("weights path works: ");
    auto safetensorL = std::move(*maybe_safetensorL);
    auto result       = hf_load_weights(safetensorL.get_tensors(), model, 36);
    if (!result)
    {
        std::println("Safetensor load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid()) { std::print("not loaded"); }
    else { std::println("Safetensor loaded"); }
    

    auto model_config = configs::model_config::construct(
        /*context_len=*/40960,
        /*vector_dim=*/4096,
        /*num_heads=*/32,
        /*num_kv_heads=*/8,
        /*head_dim=*/128,
        /*num_blocks=*/36,
        /*rms_norm_eps*/ 1e-06F,
        /*rope_theta*/ 1000000.0F,
        /*inner_dim=*/12288,
        /*vocab_len=*/151936,
        /*model_name*/ "qwen3-8B",
        std::unordered_set<std::size_t>{ 151645 });
        

    std::vector<std::size_t> input_ids{
    151643, 9286,  16488, 11229, 5942,  525,   40928, 18512, 323,   45790, 19102, 1741,  438,
    18478,  11,    17017, 11,    6731,  11,    73606, 11,    17903, 11,    323,   12344, 3412,
    13,     4220,  10847, 5942,  23643, 12767, 14713, 315,   821,   311,   10542, 12624, 11,
    1281,   19898, 11,    323,   1824,  15987, 5480,  27746, 13,    758,   18478, 11,    15235,
    28844,  16026, 304,   13191, 14421, 18808, 323,   11220, 34549, 22183, 13,    758,   17017,
    11,     432,   8609,  11140, 16124, 11,    10091, 15276, 11,    323,   68611, 11133, 14830,
    13,     45845, 15409, 990,   15235, 311,   3410,  34549, 6832,  11449, 323,   47132, 12629,
    5413,   13,    758,   73606, 323,   17903, 11,    15235, 20081, 38193, 12645, 323,   24514,
    10646,  5942,  13,    23405, 11,    15235, 31405, 3412,  7375,  42780, 12344, 52998, 553,
    41018,  6351,  29425, 323,   46490, 13,    27893, 11,    20443, 11229, 374
};

    auto T = model::qwen3::transformer::construct(model_config, std::move(model));
    if (auto err = status::check_error(T))
    {
        std::cout << err->message() << '\n';
        return;
    }
    std::cout << "Transformer created\n";

    auto tokens = input_ids;
    configs::inference_param params;
    params.max_length = 128;

    auto batch = configs::batch_config::construct();
    batch.add(
        configs::prompt_metadata::construct(
            0,
            tokens.size(),
            tokens.size() - 1,
            0,
            tokens.size() - 1,
            0,
            params.max_length));

    auto generated = T->forward(tokens, batch);
    tokens.push_back(generated);
    std::println("Generated token: {}", generated);
    T->resize_for_next_token();

    for (int i = 0; i < 16; ++i)
    {
        batch.prompt_at(0).increment_sequence_number();
        generated = T->forward_next(generated, batch);
        std::println(", {}", generated);
        tokens.push_back(generated);
        T->resize_for_next_token();
    }
    T->reset();
}

auto main() -> int
{

    run_qwen3_8B();
    return 0;
}