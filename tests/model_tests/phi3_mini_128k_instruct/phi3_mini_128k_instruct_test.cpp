#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error.hpp"
#include "models/phi3_mini_128k_instruct/decoder_weights.hpp"
#include "models/phi3_mini_128k_instruct/hf_weight_loader.hpp"
#include "models/phi3_mini_128k_instruct/hf_weights.hpp"
#include "models/phi3_mini_128k_instruct/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <cstdlib>
#include <expected>
#include <iostream>
#include <print>
#include <stdlib.h>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
    auto run_phi3_mini_128k_instruct() -> std::expected<void, status::error>
    {
        //* Input
        std::vector<std::size_t> input_token_ids{
            1939,  29892, 278,   4272,  338,   451,   5934,  727,   338,   263,   4158,  8818,
            29875, 3273,  482,   29889, 910,   1804,  29892, 2756,  11925, 304,   263,   22775,
            472,   263,   8818,  29875, 2317,  925,   5377,  29175, 29871, 29946, 472,   23166,
            18117, 29892, 338,   8833,  871,   373,   8753,  333,   1036,  322,   2645,  5528,
            944,   14826, 29889, 1932,  2305,  1818,  4480,  5520,  1135,  29871, 29896, 29945,
            6233,  363,   263,   7776,  29892, 3371,  13361, 537,   17162, 671,   278,   1804,
            29892, 607,   471,   1925,  701,   1833,  6709,  29892, 304,   29383, 20330, 322,
            304,   12266, 8671,  18893, 310,   8608,  362,   29889, 6246,  3692,  4856,  338,
            472,   278,   4799,  637,   470,   297,   29093, 23586, 29892, 447,   6504,  263,
            13328, 7776,  9242,  263,   15499, 7980,  29889, 450,   4272,  29915, 29879, 17847,
            29875, 322,   9628,  681,   457,   11444, 4083,  278
        };
        std::cout << "Number of Tokens: " << input_token_ids.size() << '\n';

        // *WEIGHT LOADER PART*
        // -------------------------------------------------------------------------------

        const std::unordered_set<std::size_t> eos_id{ 32000 };
        // const std::size_t ceil_token = ceil_divide(input_token_ids.size(), 32) * 32;
        auto phi3_mini_128k_config = configs::model_config::construct(
            131072,
            3072,
            32,
            32,
            96,
            32,
            1e-05F,
            10000.0F,
            8192,
            32064,
            "Phi-3-mini-128k-instruct",
            eos_id);

        model::phi3_mini_128k_instruct::hf_weights model(phi3_mini_128k_config.num_blocks());
        auto loader_result = safe_tensor_loader::load("../../../Phi-3-mini-128k-instruct");
        if (!loader_result) { return loader_result.error().propagate(); }

        auto weights_result = load_hf_weights(loader_result->get_tensors(), model);
        if (!weights_result) { return weights_result.error().propagate(); }

        if (!model.is_valid())
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "Invalid model weight structure!");
        }

        auto phi3_decoder_weight_result =
            model::phi3_mini_128k_instruct::decoder_weights::construct(
                std::move(model),
                phi3_mini_128k_config);
        if (!phi3_decoder_weight_result) { return phi3_decoder_weight_result.error().propagate(); }
        auto& phi3_decoder_weight = *phi3_decoder_weight_result;
        std::println("{}", "Decoder Weight are Loaded Successfully!");

        // * Transformer SETUP
        // -------------------------------------------------------------------------------------
        auto transformer_result = model::phi3_mini_128k_instruct::transformer::construct(
            phi3_mini_128k_config,
            std::move(phi3_decoder_weight));
        if (!transformer_result) { return transformer_result.error().propagate(); }
        auto& transformer = *transformer_result;
        std::println("{}", "Transformer Created Successfully;");
        /**
        * @brief Expected output
        Final Norm Res:
            Final Norm 0:
             0.16992    1.22656    0.48242  ...    1.10938    1.00781    0.84375
            -0.45312    1.29688    1.35938  ...   -0.23633   -0.58203   -0.35547
            -0.93359    1.54688    0.75781  ...   -0.44727    0.68359   -0.70703
            ...
            -1.15625    0.92578    1.15625  ...    0.21582   -0.69141    0.28516
            -0.63281    1.13281    1.30469  ...   -0.23926   -0.50000    0.37109
            -0.05957   -0.03784    0.87500  ...   -0.48242    0.41797   -0.14453

            [64,3072]
            Final Norm 1:
            -0.72266    1.29688    2.09375  ...   -1.03906   -0.03833   -0.62891
             0.48242   -0.51953    1.31250  ...    1.31250   -0.74609   -0.00328
            -0.65234    0.77344    0.59375  ...    0.33398    1.69531   -0.12695
            ...
            -0.31836    0.58984    1.31250  ...   -1.27344   -0.19434   -0.01868
            -0.61719    1.01562    1.22656  ...   -0.11133   -0.05005    0.00319
            -1.18750    1.31250    1.05469  ...   -0.39844   -1.10156    0.58203

        Generated Tokens: 6588, 4480, 931, 363, 263, 7776, 297, 29093, 23586, 338, 29871, 29896,
        29896, 6233, 29889, 1205, 278, 4480, 508, 367, 1568, 5520, 2645, 364, 1878, 7234, 29892,
        373, 4723, 1975, 322, 2645, 4319
        *
        */

        // * Token Generation
        // --------------------------------------------------------------------------------------
        constexpr std::size_t max_new_tokens = 1;
        configs::inference_param params;
        params.max_length = 128;
        auto m_batch      = configs::batch_config::construct();
        m_batch.add(
            configs::prompt_metadata::construct(
                0,
                input_token_ids.size(),
                input_token_ids.size() - 1,
                params.max_length));

        auto first_token_result = transformer.forward(input_token_ids, m_batch);
        if (!first_token_result) { return first_token_result.error().propagate(); }
        auto generated_token = *first_token_result;
        input_token_ids.push_back(generated_token);

        transformer.resize_for_next_token();

        std::println("Generated Tokens: {}", generated_token);
        for (std::size_t step = 0; step < max_new_tokens; ++step)
        {
            m_batch.prompt_at(0).increment_sequence_number();
            auto next_token_result = transformer.forward_next(generated_token, m_batch);
            if (!next_token_result) { return next_token_result.error().propagate(); }
            generated_token = *next_token_result;
            input_token_ids.push_back(generated_token);
            std::print("{}, ", generated_token);
            transformer.resize_for_next_token();
        }

        std::cout << '\n';
        return {};
    }
} // namespace

auto main() -> int
{
    const auto result = run_phi3_mini_128k_instruct();
    if (!result)
    {
        std::println("Model failed: {}", result.error().message());
        return EXIT_FAILURE;
    }

    std::println("Model finished sucessfully.");
    return EXIT_SUCCESS;
}