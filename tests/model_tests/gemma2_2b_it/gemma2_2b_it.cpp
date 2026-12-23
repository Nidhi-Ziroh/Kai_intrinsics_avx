#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "core/utils/timer.hpp"
#include "models/gemma2_2b_it/hf_weight_loader.hpp"
#include "models/gemma2_2b_it/hf_weights.hpp"
#include "models/gemma2_2b_it/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <optional>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

static inline auto run_gemma_2_2b_it() -> void
{
    model::gemma2_2b_it::hf_weights model{};

    auto maybe_st = safe_tensor_loader::load("/home/igneta/ziroh/weights/gemma2");

    if (!maybe_st)
    {
        std::println("safetensor load failed");
        return;
    }

    auto safetensors = std::move(*maybe_st);

    constexpr std::size_t num_layers = 26;

    auto result = gemma2_2b_it::hf_load_weights(safetensors.get_tensors(), model, num_layers);

    if (!result)
    {
        std::println("weight load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid())
    {
        std::println("model invalid after load");
        return;
    }

    std::println("Gemma-2-2B-IT weights loaded");

    // set m_dk=256 is model_config.hpp before running.

    std::vector<std::size_t> const input_ids{
        2,     15528, 590,   1938,  577,   13237, 18038, 476,   3821,  13060, 674,   7744,  7880,
        17831, 1378,  14242, 2204,  24571, 2346,  1089,  80872, 689,   23186, 604,   736,   3724,
        5255,  27723, 2121,  2270,  603,   665,   2,     15528, 590,   1938,  577,   13237, 18038,
        476,   3821,  13060, 674,   7744,  7880,  17831, 1378,  14242, 2204,  24571, 2346,  1089,
        80872, 689,   23186, 604,   736,   3724,  5255,  27723, 2121,  2270,  603,   665,   2,
        15528, 590,   1938,  577,   13237, 18038, 476,   3821,  13060, 674,   7744,  7880,  17831,
        1378,  14242, 2204,  24571, 2346,  1089,  80872, 689,   23186, 604,   736,   3724,  5255,
        27723, 2121,  2270,  603,   665,   2,     15528, 590,   1938,  577,   13237, 18038, 476,
        3821,  13060, 674,   7744,  7880,  17831, 1378,  14242, 2204,  24571, 2346,  1089,  80872,
        689,   23186, 604,   736,   3724,  5255,  27723, 2121,  2270,  603,   665
    };

    /*
    final rms o/p:
    -0.15723   -0.02441    0.30859  ...   -1.91406   -0.13867   -0.67188
    -0.85156    0.28906   -0.78516  ...    3.42188    0.26172   -0.16309
     0.32617   -0.22168   -0.46289  ...    3.25000   -1.00000    2.78125
    ...
     0.85938   -2.35938   -0.87500  ...   -3.10938   -0.31250    0.49609
    -0.29883   -0.71094   -0.58984  ...   -6.21875    0.50781   -0.06348
     1.09375   -2.89062   -0.96484  ...   -7.28125    0.98828    0.78125
    */

    //    Generated tokens :235265, 235248, 109, 1596, 603, 476, 3298, 576, 476, 17760, 2872,
    //    235269, 6869, 577, 2121, 861, 7374

    auto model_config = configs::model_config::construct(
        8192,
        2304,
        8,
        4,
        256,
        26,
        1e-6F,
        10000.0F,
        9216,
        256000,
        "google/gemma-2-2b-it",
        std::unordered_set<std::size_t>{ 1, 107 });

    auto T = model::gemma2_2b_it::transformer::construct(model_config, std::move(model));

    if (auto err = status::check_error(T))
    {
        std::println("transformer construction failed: {}", err->message());
        return;
    }

    std::println("Transformer created");

    for (int iterations = 0; iterations < 1; iterations++)
    {
        auto tokens = input_ids;

        configs::inference_param params;
        params.max_length = 128;

        auto m_batch = configs::batch_config::construct();
        m_batch.add(
            configs::prompt_metadata::construct(
                0,
                tokens.size(),
                tokens.size() - 1,
                params.max_length));

        auto generated = T->forward(tokens, m_batch);
        tokens.push_back(generated);

        std::println("Generated token: {}", generated);
        T->resize_for_next_token();

        auto watch = timer::construct();

        for (int i = 0; i < 15; ++i)
        {
            watch.reset();

            m_batch.prompt_at(0).increment_sequence_number();

            generated = T->forward_next(generated, m_batch);

            std::println(", {}", generated);

            T->resize_for_next_token();
        }

        T->reset();
    }
}

auto main() -> int
{
    run_gemma_2_2b_it();
    return 0;
}