#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "core/utils/timer.hpp"
#include "models/Llama-3.2-3B/hf_weight_loader.hpp"
#include "models/Llama-3.2-3B/hf_weights.hpp"
#include "models/Llama-3.2-3B/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <iostream>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

inline auto run_llama() -> void
{
    model::llama_3_2_3B::hf_weights model{};

    auto maybe_st = safe_tensor_loader::load(
        "/home/intel/ziroh/sushmanth/KAI_INTRINSICS/Llama_3.2_3b/weights/Llama-3.2-3B-Instruct");

    if (!maybe_st)
    {
        std::println("failed to load safetensors");
        return;
    }

    auto safetensorL = std::move(*maybe_st);

    auto result = hf_load_weights(safetensorL.get_tensors(), model, 28);

    if (!result)
    {
        std::println("load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid())
    {
        std::println("model invalid");
        return;
    }

    std::println("weights loaded");

    std::vector<std::size_t> input_ids{
        128000, 31636, 2349,  374,   832,   315,   279,   1455,  26422, 11774, 13176, 279,   1917,
        3432,   11,    28987, 61951, 11,    37671, 11,    323,   3823,  34775, 13,    720,   49,
        3876,   3728,  20472, 617,   6197,  311,   50684, 25685, 10054, 11,    7859,  9581,  5990,
        11,     323,   810,   21420, 14560, 9282,  4455,  1778,  439,   90127, 11,    37846, 82,
        11,     323,   8798,  58365, 13,    720,   72326, 4007,  45475, 12912, 11,    18435, 60701,
        11,     323,   37647, 6962,  20748, 311,   2731,  3619,  1268,  1521,  4442,  12446, 323,
        1268,   814,   649,   387,   36090, 660,   13,    720,   35725, 365,   481,   4907,  8336,
        1778,   439,   13238, 11,    10160, 11,    323,   17055, 64465, 2410,  527,   1694,  8040,
        311,    8108,  44393, 389,   31376, 40373, 323,   4827,  12782, 20748, 13,    720,   78706,
        1392,   323,   11351, 527,   1101,  3318,  3871,  311,   4305,  10396, 430

        // 128000,
        // 12840,
        // 374,
        // 16796,
        // 949
    };

    /*
    final norm: 96core
    0.01672   -0.42969   -0.21289  ...    0.42969    0.34180    0.25586
    -0.53906   -1.02344    2.60938  ...    0.51562   -0.06738   -0.92188
    -0.52734   -0.29883    2.98438  ...    0.68359   -1.63281    0.18848
    ...
    -1.05469   -2.25000    2.60938  ...   -1.57812   -1.22656    0.01807
    0.86719   -1.34375   -0.18945  ...    2.23438   -0.05493    0.73828
    -1.04688   -3.50000   -1.60938  ...   -1.22656    0.53125   -0.65625

    [64,3072]
    final norm:
    -0.80859   -2.65625    2.10938  ...    0.57422    1.05469    0.25000
    0.50781   -2.18750    0.29688  ...    1.60938   -1.50000    0.83594
    0.36523   -0.42188   -1.32031  ...    4.03125   -0.87109    0.68750
    ...
    1.03906    2.20312   -0.01477  ...    1.63281    0.79297   -0.82031
    1.11719    1.96875    2.68750  ...   -3.26562   -1.10156   -1.23438
    -0.11133    1.17969    2.96875  ...   -0.01953    0.19824   -0.97656
    */

    //[12192,22556,4500,11,8108,12571,11,323,6144,5933,71699,13,720,44259,82,649,1304]

    auto C = configs::model_config::construct(
        131072,
        3072,
        24,
        8,
        28,
        1e-05F,
        500000.0F,
        8192,
        128256,
        "Llama-3.2-3B",
        std::unordered_set<std::size_t>{ 128001, 128008, 128009 });

    auto T = model::llama_3_2_3B::transformer::construct(C, std::move(model));

    if (auto err = status::check_error(T))
    {
        std::cout << err->message() << '\n';
        return;
    }

    std::cout << "Transformer created\n";

    configs::inference_param params;
    params.max_length = 128;

    auto tokens = input_ids;

    auto batch = configs::batch_config::construct();
    batch.add(
        configs::prompt_metadata::construct(
            0,
            tokens.size(),
            tokens.size() - 1,
            params.max_length));

    auto generated = T->forward(tokens, batch);
    tokens.push_back(generated);

    std::println("Generated token: {}", generated);

    T->resize_for_next_token();

    auto watch = timer::construct();

    for (int i = 0; i < 16; ++i)
    {
        watch.reset();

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
    run_llama();
    return 0;
}