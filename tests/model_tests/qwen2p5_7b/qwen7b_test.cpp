#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/utils/timer.hpp"
#include "models/qwen2.5-1.5B/hf_weight_loader.hpp"
#include "models/qwen2.5-1.5B/hf_weights.hpp"
#include "models/qwen2.5-1.5B/transformer.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <stdlib.h>
#include <unordered_set>
#include <utility>
#include <vector>

inline void run_qwen_1_5B()
{
    model::qwen::hf_weights model{};

    auto maybe_safetensorL =
        safe_tensor_loader::load("/home/igneta/ziroh/weights/qwen_7b_instruct/");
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
        152064,
        3584,
        28,
        4,
        128,
        28,
        1e-06F,
        1000000.0F,
        18944,
        152064,
        "Qwen/Qwen2.5-7B-Instruct",
        std::unordered_set<std::size_t>{ 2 });

    auto T = model::qwen::transformer::construct(model_config, std::move(model));

    std::vector<std::size_t> input_ids{
        2753,  11,    279,   3283,  374,  537,   5488,  1052,  374,   264,   3072,  32505, 38159,
        13,    1096,  1841,  11,    3527, 3286,  311,   264,   25026, 518,   264,   32505, 2498,
        1101,  4889,  34090, 220,   19,   518,   23651, 20691, 11,    374,   12596, 1172,  389,
        24421, 323,   2337,  3625,  986,  9104,  13,    3197,  1251,  1969,  3783,  5021,  1091,
        220,   16,    20,    4420,  369,  264,   21516, 11,    5776,  21914, 7337,  990,   279,
        1841,  11,    892,   572,   2182, 705,   1537,  10464, 11,    311,   8809,  6310,  323,
        311,   13216, 10555, 19777, 315,  17903, 624,   3983,  3425,  4325,  374,   518,   279,
        16733, 476,   304,   28790, 11,   305,   14277, 264,   13753, 21516, 8458,  264,   12610,
        10552, 13,    576,   3283,  594,  78275, 323,   13589, 782,   482,   9652,  2727,  279,
        3491,  374,   537,   264,   6853, 315,   13753, 272,   3435,  714,   4751
    };

    /**
     * @brief Expected output

    First token:
    */

    for (int iterations = 0; iterations < 200; iterations++)
    {
        auto tokens  = input_ids;
        auto m_batch = configs::batch_config::construct();
        m_batch.add(
            configs::prompt_metadata::construct(
                0,
                tokens.size(),
                tokens.size() - 1,
                0,
                tokens.size() - 1,
                0,
                32));
        auto watch     = timer::construct();
        auto generated = T->forward(tokens, m_batch);
        watch.print_elapsed_ms();
        tokens.push_back(generated);

        std::println("First token: {}", generated);
        T->resize_for_next_token();

        for (int i = 0; i < 0; ++i)
        {
            auto watch = timer::construct();
            m_batch.prompt_at(0).increment_sequence_number();
            generated = T->forward_next(generated, m_batch);
            // watch.print_elapsed_ms();
            std::println("{} ,", generated);
            T->resize_for_next_token();
        }
        T->reset();
    }
}

auto main() -> int
{
    run_qwen_1_5B();
    {
        return 0;
    }
}