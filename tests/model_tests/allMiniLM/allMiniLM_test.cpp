#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "models/allMiniLM/hf_weights.hpp"
#include "models/allMiniLM/hf_weights_loader.hpp"
#include "models/allMiniLM/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <optional>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

    inline void run_minilm_l6_v2()
    {
        model::allMiniLM::hf_weights model{};

        auto maybe_safetensor =
            safe_tensor_loader::load("/home/intii/kai_intrinsics/weights/all-MiniLM-L6-v2");

        if (!maybe_safetensor)
        {
            std::println("Safetensor directory load failed");
            return;
        }

        auto safetensor = std::move(*maybe_safetensor);

        auto result = hf_load_weights(safetensor.get_tensors(), model, 6);

        if (!result)
        {
            std::println("Safetensor load failed: {}", result.error().message());
            return;
        }

        if (!model.is_valid())
        {
            std::println("Model structure invalid");
            return;
        }

        std::println("Safetensor loaded");

        std::vector<std::size_t> const tokens{
            101,   10938, 2121,  4372,  16044, 2099,  4294,  2015, 2024,  4235,  2109,  2005,
            3019,  2653,  6364,  8518,  5994,  21641, 14402, 3945, 26384, 5464,  6254,  9324,
            2075,  7861,  8270,  4667,  4245,  6123,  8787,  6630, 4083,  1998,  8114,  28937,
            2408,  2715,  3698,  4083,  3001,  1012,  2023,  3327, 2139,  8569,  12588, 5537,
            2003,  15734, 3668,  2000,  3965,  1037,  19204, 4175, 2485,  2000,  2028,  3634,
            1998,  3174,  2809,  9398,  19204, 2015,  2061,  2008, 11687, 4667,  3136,  3961,
            10124, 2096,  4722,  23435, 22334, 2015,  2064,  2145, 2022,  5362,  20456, 6741,
            2011,  6741,  2076,  7781,  1012,  1996,  7863,  2003, 2000,  11949, 7861,  8270,
            4667,  4245,  2597,  2389,  17181, 19204, 6809,  4800, 2132,  2969,  3086,  23032,
            3145,  3643,  21796, 21961, 7264,  5438,  2830,  2897, 13791, 2015,  6741,  3671,
            3989,  5248,  1998,  2345,  5537,  27852, 2503,  10
        };

        // Mean Pool o/p:
        // -0.09912 - 0.15527 0.13574 ... 0.11279 0.05103 0.06787
        // [1, 384]

        auto model_config = configs::model_config::construct(
            128,
            384,
            12,
            12,
            32,
            6,
            1e-12F,
            0.0F,
            1536,
            30522,
            "sentence-transformers/all-MiniLM-L6-v2",
            std::unordered_set<std::size_t>{ 0 },
            std::nullopt);

        auto T = model::allMiniLM::transformer::construct(model_config, std::move(model));

        if (!T)
        {
            std::println("Transformer construction failed: {}", T.error().message());
            return;
        }

        std::println("Transformer constructed");

        configs::inference_param params;
        params.max_length = tokens.size();

        auto batch = configs::batch_config::construct();
        batch.add(
            configs::prompt_metadata::construct(
                0,
                tokens.size(),
                tokens.size() - 1,
                tokens.size()));

        auto out_tokens = T->forward(tokens, batch);
    }
}

auto main() -> int
{
    run_minilm_l6_v2();
    return 0;
}
