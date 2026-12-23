#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "core/utils/timer.hpp"
#include "models/qwen3/hf_weight_loader.hpp"
#include "models/qwen3/hf_weights.hpp"
#include "models/qwen3/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <print>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

inline void run_qwen3_1_7B()
{
    model::qwen3::hf_weights model{};
    std::println("loading weight:");
    const auto* weights_env = std::getenv("KAI_WEIGHTS_DIR");
    const std::string weights_dir =
        (weights_env != nullptr) ? weights_env : "/home/igneta/ziroh/weights/qwen3_1p7b/";
    std::println("Loading weights from {}", weights_dir);
    auto maybe_safetensorL = safe_tensor_loader::load(weights_dir);
    std::println("weights path works: ");
    auto safetensorL = std::move(*maybe_safetensorL);
    auto result      = hf_load_weights(safetensorL.get_tensors(), model, 28);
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

    auto model_config = configs::model_config::construct(
        /*context_len=*/40960,
        /*vector_dim=*/2048,
        /*num_heads=*/16,
        /*num_kv_heads=*/8,
        /*head_dim=*/128,
        /*num_blocks=*/28,
        /*rms_norm_eps*/ 1e-06F,
        /*rope_theta*/ 1000000.0F,
        /*inner_dim=*/6144,
        /*vocab_len=*/151936,
        /*model_name*/ "Qwen/Qwen3-1.7B",
        std::unordered_set<std::size_t>{ 151645, 151643 });

    std::vector<std::size_t> input_ids{
        // 151643, 9286,  16488, 11229, 5942,  525,   40928, 18512, 323,   45790, 19102, 1741,  438,
        // 18478,  11,    17017, 11,    6731,  11,    73606, 11,    17903, 11,    323,   12344,
        // 3412,
        // 13,     4220,  10847, 5942,  23643, 12767, 14713, 315,   821,   311,   10542, 12624, 11,
        // 1281,   19898, 11,    323,   1824,  15987, 5480,  27746, 13,    758,   18478, 11, 15235,
        // 28844,  16026, 304,   13191, 14421, 18808, 323,   11220, 34549, 22183, 13,    758, 17017,
        // 11,     432,   8609,  11140, 16124, 11,    10091, 15276, 11,    323,   68611, 11133,
        // 14830,
        // 13,     45845, 15409, 990,   15235, 311,   3410,  34549, 6832,  11449, 323,   47132,
        // 12629,
        // 5413,   13,    758,   73606, 323,   17903, 11,    15235, 20081, 38193, 12645, 323, 24514,
        // 10646,  5942,  13,    23405, 11,    15235, 31405, 3412,  7375,  42780, 12344, 52998, 553,
        // 41018,  6351,  29425, 323,   46490, 13,    27893, 11,    20443, 11229, 374

        // 2753,  11,    279,   3283,  374,  537,   5488,  1052,  374,   264,   3072,  32505, 38159,
        // 13,    1096,  1841,  11,    3527, 3286,  311,   264,   25026, 518,   264,   32505, 2498,
        // 1101,  4889,  34090, 220,   19,   518,   23651, 20691, 11,    374,   12596, 1172,  389,
        // 24421, 323,   2337,  3625,  986,  9104,  13,    3197,  1251,  1969,  3783,  5021,  1091,
        // 220,   16,    20,    4420,  369,  264,   21516, 11,    5776,  21914, 7337,  990,   279,
        // 1841,  11,    892,   572,   2182, 705,   1537,  10464, 11,    311,   8809,  6310,  323,
        // 311,   13216, 10555, 19777, 315,  17903, 624,   3983,  3425,  4325,  374,   518,   279,
        // 16733, 476,   304,   28790, 11,   305,   14277, 264,   13753, 21516, 8458,  264,   12610,
        // 10552, 13,    576,   3283,  594,  78275, 323,   13589, 782,   482,   9652,  2727,  279,
        // 3491,  374,   537,   264,   6853, 315,   13753, 272,   3435,  714,   4751

        128000,
        12840,
        374,
        16796,
        949
    };

    /**
     * @brief Expected output
     final norm:
    -0.07080    0.59375   -1.12500  ...   -1.12500    0.15137    1.24219
    0.54297    0.86719   -1.13281  ...   -0.89844    0.34766    1.58594
    -0.98828   -0.11328   -1.76562  ...   -2.59375    0.36328    0.90625
    ...
    -0.19043    0.75000    0.19531  ...    0.56250    0.08252    0.07861
    -0.69141   -0.62891    0.70312  ...    0.31250    0.02283    1.29688
    0.80469   -1.18750   -1.40625  ...    0.14941    1.04688   -0.30859

    [64,2048]
    final norm:
    1.68750    0.97266    2.09375  ...   -0.22461    0.43750   -0.05640
    0.98047    0.16211    0.92188  ...   -0.50391    0.96484    1.44531
    -0.25195    0.56250    2.17188  ...    0.32031    0.83203   -0.22949
    ...
    0.06079    0.40625   -0.48242  ...   -1.07031   -0.44336    2.15625
    0.62891    0.42969    0.45117  ...   -0.44336    0.24121    0.05322
    0.51562   -0.26172   -0.12891  ...   -1.45312   -0.04688   -0.08154

    Generated token:13791, 4849, 279, 1616, 582, 3887, 323, 975, 11, 10004, 29969, 10488, 369,
    18770, 323, 15024
     *
     */
    auto T = model::qwen3::transformer::construct(model_config, std::move(model));

    if (auto err = status::check_error(T))
    {
        std::cout << err->message() << '\n';
        return;
    }

    std::cout << "Transformer created\n";

    for (int iterations = 0; iterations < 1; ++iterations)
    {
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
}
auto main() -> int
{
    run_qwen3_1_7B();
    {
        return 0;
    }
}