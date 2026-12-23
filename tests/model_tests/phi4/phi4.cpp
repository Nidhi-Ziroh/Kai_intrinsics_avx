#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error.hpp"
#include "models/phi-4/decoder_weights.hpp"
#include "models/phi-4/hf_weight_loader.hpp"
#include "models/phi-4/hf_weights.hpp"
#include "models/phi-4/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <cstdlib>
#include <expected>
#include <iostream>
#include <optional>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
    auto run_phi4_mini_instruct() -> std::expected<void, status::error>
    {
        std::vector<std::size_t> input_token_ids{

            73410, 853,   5025,  1001,  328,   290,   1645,  11629, 16691, 68777,  6809,  13501,
            13,    7931,  290,   4241,  3120,  18803, 11,    12379, 40466, 102984, 679,   38560,
            290,   2006,  1665,  4561,  11,    1101,  11,    23892, 11,    326,    3158,  2164,
            13,    69208, 2238,  472,   42981, 11,    64508, 11,    326,   32857,  679,   2452,
            480,   4149,  395,   9195,  316,   5092,  12079, 483,   5036,  5251,   290,   28753,
            3518,  12068, 13,    623,   6179,  853,   13906, 34768, 11206, 395,    7524,  11,
            16246, 4501,  326,   13008, 316,   11621, 7124,  591,   2296,  13350,  11,    7058,
            34098, 11,    326,   18417, 18921, 13,    81176, 679,   1217,  91309,  25909, 591,
            6340,  1819,  37314, 11,    1238,  8450,  11,    326,   2296,  148676, 11,    1118,
            1652,  6005,  19866, 945,   34229, 326,   7627,  6028,  17361, 8364,   5856,  316,
            23053, 11686, 326,   2413,  11,    6340,  853,   10518

        };

        // output would be == == == ==

        // 261,6933, 5430, 306, 290, 20072, 5735, 13, 16610, 13008, 679, 1339, 3741, 316, 3158,
        // 7774, 2164

        // 261, 6933, 5430, 306, 20072, 13, 16610, 13008, 1954, 679, 3158, 316, 12990, 24431, 8437,
        // 11, 5443, 134004, 11, 326, 17874, 3230, 11722, 11, 1118, 679, 18055, 10323, 2631, 326,
        //  7448, 24693, 13,

        std::cout << "Number of Tokens: " << input_token_ids.size() << '\n';

        const std::unordered_set<std::size_t> eos_id{ 32000 };

        auto phi4_mini_config = configs::model_config::construct(
            131072, // context_len
            3072,   // vector_dim
            24,     // num_heads
            8,      // num_kv_heads
            128,
            32,                    // num_blocks
            1e-5F,                 // rms_norm_eps
            10000.0F,              // rope_theta
            8192,                  // inner_dim
            200064,                // vocab_len
            "Phi-4-mini-instruct", // model_name
            eos_id,                // eos_ids
            std::nullopt,          // group_norm_groups
            0.75F);                // scaling fact

        model::phi4_mini_instruct::hf_weights model(phi4_mini_config.num_blocks());
        auto loader_result = safe_tensor_loader::load("/home/ubuntu/nidhi/phi4-mini-instruct");
        if (!loader_result) { return loader_result.error().propagate(); }

        auto weights_result = load_hf_weights(loader_result->get_tensors(), model);
        if (!weights_result) { return weights_result.error().propagate(); }

        if (!model.is_valid())
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "Invalid model weight structure!");
        }

        auto decoder_weight_result = model::phi4_mini_instruct::decoder_weights::construct(
            std::move(model),
            phi4_mini_config);
        if (!decoder_weight_result) { return decoder_weight_result.error().propagate(); }
        auto& decoder_weight = *decoder_weight_result;
        std::println("{}", "Decoder Weight are Loaded Successfully!");

        auto transformer_result = model::phi4_mini_instruct::transformer::construct(
            phi4_mini_config,
            std::move(decoder_weight));
        if (!transformer_result) { return transformer_result.error().propagate(); }
        auto& transformer = *transformer_result;
        std::println("{}", "Transformer Created Successfully;");

        constexpr std::size_t max_new_tokens = 32;
        configs::inference_param params;
        params.max_length = 128;
        auto m_batch      = configs::batch_config::construct();
        m_batch.add(
            configs::prompt_metadata::construct(
                0,
                input_token_ids.size(),
                input_token_ids.size() - 1,
                0,
                input_token_ids.size() - 1,
                0,
                params.max_length));

        auto generated_token = transformer.forward(input_token_ids, m_batch);
        input_token_ids.push_back(generated_token);

        transformer.resize_for_next_token();

        std::println("Generated Tokens: {}", generated_token);
        for (std::size_t step = 0; step < max_new_tokens; ++step)
        {
            m_batch.prompt_at(0).increment_sequence_number();
            generated_token = transformer.forward_next(generated_token, m_batch);
            input_token_ids.push_back(generated_token);
            std::println("{}, ", generated_token);
            transformer.resize_for_next_token();
        }

        std::cout << '\n';
        return {};
    }
} // namespace

auto main() -> int
{
    const auto result = run_phi4_mini_instruct();
    if (!result)
    {
        std::println("Model failed: {}", result.error().message());
        return EXIT_FAILURE;
    }

    std::println("Model finished sucessfully.");
    return EXIT_SUCCESS;
}