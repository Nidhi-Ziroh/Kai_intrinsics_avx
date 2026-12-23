#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "core/utils/timer.hpp"
#include "models/Llama-3.2-1B/hf_weight_loader.hpp"
#include "models/Llama-3.2-1B/hf_weights.hpp"
#include "models/Llama-3.2-1B/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <iostream>
#include <optional>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

inline void run_Llama_model()
{
    model::llama3_2::hf_weights model{};

    auto maybe_safetensorL = safe_tensor_loader::load(
        "/home/intel/ziroh/sushmanth/KAI_INTRINSICS/Llama_3.2_1b/weights/Llama-3.2-1B-Instruct");
    std::println("safetensorL loaded");

    auto safetensorL = std::move(*maybe_safetensorL);
    std::println(
        "Total number oftensors loaded: {}",
        safetensorL.get_tensors().size()); // 16th layer+2 (each layer 9tensors)

    auto result = hf_load_weights(safetensorL.get_tensors(), model, 16);
    if (!result)
    {
        std::println("hf_load_weights failed: {}", result.error().message());
        return;
    }
    if (!model.is_valid()) { std::print("model not loaded"); }
    else
    {
        std::println("model loaded");
    }

    std::println("hf weight loader working and weights are loaded");

    std::vector<std::size_t> const tokens{
        128000, 43,    81101, 220,   18,    13,    17,    220,   16,    33,    763,   1257, 374,
        264,    17251, 3686,  13171, 4221,  1646,  6319,  369,   11297, 7754,  93685, 287,  9256,
        389,    5211,  15204, 58827, 6067,  13,    3161,  1193,  832,   7239,  5137,  11,   433,
        39954,  5178,  323,   4732,  11,    3339,  433,   14791, 369,   6964,  7766,  11,   2254,
        45478,  11,    323,   11295, 1760,  67247, 13,    18185, 1202,  9333,  1404,  11,   433,
        649,    3790,  264,   8205,  315,   5933,  4221,  9256,  1778,  439,   29385, 2065, 11,
        3488,   36864, 11,    323,   2082,  13291, 449,   13579, 13708, 13,    11699, 7754, 2442,
        49983,  7138,  6276,  433,   311,   6013,  1080,  1964,  4501,  311,   52032, 11,   3339,
        433,    5505,  369,   6369,  63005, 323,   30244, 15592, 8522,  13,    47717, 3629, 10932,
        433,    994,   40370, 11,    5044,  10648, 11,    323,   24047, 40075, 527
    };

    /*output would be ----
    <|begin_of_text|>Llama 3.2 1B Instruct is a compact yet capable language model designed for
     efficient instruction-following tasks on resource-constrained systems. With only one
    billion parameters, it balances performance and speed, making it suitable for edge devices,
    local inference, and rapid prototyping. Despite its smaller size, it can handle a variety of
    natural language tasks such as summarization, question answering, and code assistance with
    reasonable accuracy. Its instruction-tuned nature allows it to respond coherently to
    prompts, making it useful for chatbots and lightweight AI applications. Developers often
    prefer it when latency, memory usage, and deployment simplicity are


         6646, 13, 445, 81101, 220, 18, 13, 17, 220, 16, 33, 763, 1257, 374, 264, 2294
         considered. Llama 3.2 1B Instruct is a great
    */
    std::println("tokens: {} ", tokens.size());

    const std::unordered_set<std::size_t> eos_id = { 128001, 128008, 128009 };

    auto C = configs::model_config::construct(
        /*context_len=*/131072,
        /*vector_dim=*/2048,
        /*num_heads=*/32,
        /*num_kv_heads=*/8,
        /*num_blocks=*/16,
        /*rms_norm_eps=*/1e-05F,
        /*rope_theta=*/500000.0F,
        /*inner_dim=*/8192,
        /*vocab_len=*/128256,
        /*model_name=*/"Llama-3.2-1B",
        eos_id,
        std::nullopt,
        std::nullopt);

    auto T = model::llama3_2::transformer::construct(C, std::move(model));

    if (auto err = status::check_error(T))
    {
        std::cout << err->message() << '\n';
        return;
    }

    std::cout << "Transformer created\n";

    configs::inference_param params;
    params.max_length = 128;

    auto input = tokens;

    auto batch = configs::batch_config::construct();
    batch.add(
        configs::prompt_metadata::construct(0, input.size(), input.size() - 1, params.max_length));

    auto generated = T->forward(input, batch);
    input.push_back(generated);

    std::println("Generated token: {}", generated);

    T->resize_for_next_token();

    auto watch = timer::construct();

    for (int i = 0; i < 16; ++i)
    {
        watch.reset();

        batch.prompt_at(0).increment_sequence_number();

        generated = T->forward_next(generated, batch);

        std::println(", {}", generated);

        input.push_back(generated);

        T->resize_for_next_token();
    }

    T->reset();
}
auto main() -> int
{
    run_Llama_model();
    return 0;
}