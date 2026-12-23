#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "models/bert_base/hf_weights.hpp"
#include "models/bert_base/hf_weights_loader.hpp"
#include "models/bert_base/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
    auto run_bert_base() -> void
    {
        model::bert::hf_weights model{};

        // auto maybe_safetensor = safe_tensor_loader::load(
        //     "/home/intel/ziroh/litul/kai_intrinsics/weights/bert-base-uncased");

        auto maybe_safetensor =
            safe_tensor_loader::load("/home/intii/kai_intrinsics/weights/bert-base-uncased");

        if (!maybe_safetensor)
        {
            std::println("Safetensor directory load failed");
            return;
        }

        auto safetensor = std::move(*maybe_safetensor);

        constexpr std::size_t num_layers = 12;

        auto result = hf_load_weights(safetensor.get_tensors(), model, num_layers);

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
            101,  2651,  1045,  2215,  2000,  5362, 9570,  1037,  2146,  6251,  2008,  2003,  2881,
            2000, 3231,  1996,  5248,  1997,  1037, 16520, 2653,  103,   2011,  2164,  3674,  24059,
            1998, 22726, 15672, 2061,  2008,  1996, 19204, 17629, 7137,  1037,  12949, 2312,  2193,
            1997, 19204, 2015,  2005,  4106,  2096, 8498,  24402, 6149,  2791,  1998,  15563, 2802,
            1996, 2972,  5537,  2302,  10449, 6721, 2030,  25120, 2616,  103,   12725, 2008,  1996,
            3252, 3464,  18920, 1998,  6179,  2005, 2139,  8569,  12588, 5682,  2023,  6251,  4247,
            2000, 3073,  3176,  15902, 6123,  2023, 6251,  4247,  2000,  3073,  3176,  15902, 6123,
            2023, 6251,  4247,  2000,  3073,  3176, 15902, 6123,  2023,  6251,  4247,  2000,  3073,
            3176, 15902, 6123,  2023,  6251,  4247, 2000,  3073,  3176,  15902, 6123,  2023,  6251,
            4247, 2000,  3073,  3176,  15902, 6123, 2023,  6251,  4247,  2000,  102
        };

        /*
        final rms o/p:
        -0.92578    3.87500   -0.31055  ...   -0.33789    1.18750   -0.15039
        -2.84375    0.66406   -1.68750  ...    0.31250    0.28906   -1.36719
        -2.04688    2.21875   -0.75391  ...    1.13281   -0.14844    0.16797
        ...
        -0.30078   -2.35938   -2.35938  ...    5.34375   -1.16406    2.12500
        1.40625    1.35938   -3.17188  ...    3.28125    0.53516   -0.32617
        -0.91016   -2.81250   -0.87109  ...   -2.43750    2.50000    1.16406
        */

        //    Generated tokens : 1010, 1998

        auto model_config = configs::model_config::construct(
            128,
            768,
            12,
            12,
            64,
            12,
            1e-12F,
            0.0F,
            3072,
            30522,
            "bert-base-uncased",
            std::unordered_set<std::size_t>{ 0 });

        auto T = model::bert::transformer::construct(model_config, std::move(model));

        if (auto err = status::check_error(T))
        {
            std::println("Transformer construction failed: {}", err->message());
            return;
        }

        std::println("Transformer constructed");

        configs::inference_param params;
        params.max_length = tokens.size();

        auto batch = configs::batch_config::construct();
        // batch.add(
        //     configs::prompt_metadata::construct(
        //         0,
        //         tokens.size(),
        //         tokens.size() - 1,
        //         tokens.size()));

        auto mlm_output = T->forward(tokens, batch);

        for (const auto token_id : mlm_output)
        {
            std::println("Predicted token id = {}", token_id);
        }
    }
} // namespace

auto main() -> int
{
    run_bert_base();
    return 0;
}