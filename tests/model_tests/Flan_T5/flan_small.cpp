#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error.hpp"
#include "models/Flan_T5/hf_weight_loader.hpp"
#include "models/Flan_T5/hf_weights.hpp"
#include "models/Flan_T5/transformer.hpp"

#include <cstddef>
#include <cstdlib>
#include <expected>
#include <optional>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
    inline auto Flan() -> std::expected<std::size_t, status::error>
    {
        model::Flan_T5::hf_weights model{};
        std::println("Flan t5 small weight");

        auto maybe_safetensorL =
            safe_tensor_loader::load("/home/tirupati-dash/Flan_T5_XL/kai_intrinsics/Flan_small");
        auto safetensorL                             = std::move(*maybe_safetensorL);
        const std::unordered_set<std::size_t> eos_id = { 1 };

        auto model_config = configs::model_config::construct(
            /* context_len */ 512,

            /* vector_dim */ 512,

            /* num_heads */ 6,

            /* num_kv_heads */ 6,

            /* head_dim */ 64,

            /* decoder_blocks */ 8,

            /* rms_norm_eps */ 1e-6F,

            /* rope_theta */ 0.0F,

            /* inner_dim */ 1024,

            /* vocab_len */ 32128,

            /* model_name */ "google/flan-t5-small",

            /* eos_ids */ eos_id,

            /* group_norm_groups */ std::nullopt,

            /* partial_rotary_factor */ std::nullopt,

            /* sliding_window_size */ std::nullopt,

            /* image_size */ std::nullopt,

            /* patch_size */ std::nullopt,

            /* num_channels */ std::nullopt,

            /* decoder_start_token_id */ 0,

            /* num_mel_bins */ std::nullopt,

            /* encoder_blocks */ 8);
        auto result = hf_load_weights(safetensorL.get_tensors(), model, model_config);
        if (!result)
        {
            std::println("Safetensor load failed: {}", result.error().message());
            return 0;
        }

        if (!model.is_valid()) { std::print("not loaded"); }
        else
        {
            std::println("Safetensor loaded");
        }

        auto T = model::Flan_T5::transformer::construct(model_config, std::move(model));
        std::println("Transformer created");

        std::vector<std::size_t> const input_ids_1{

            13959, 1566, 12,    2968,  10,   5879, 1036, 65,    582,   46,    359,   1464, 16,
            186,   844,  13,    2056,  11,   3867, 5,    23066, 169,   1437,  1036,  2250, 12,
            8341,  508,  17953, 7,     6,    2862, 4264, 6,     11,    143,   20099, 24,   133,
            36,    1256, 12,    3442,  338,  1435, 2254, 5,     86,    4640,  6,     175,  2250,
            2094,  6659, 16,    28252, 53,   6716, 11,   3,     29288, 5872,  5,     86,   5127,
            6,     79,   199,   13436, 9729, 11,   1172, 1455,  5,     25537, 169,   1437, 1036,
            12,    734,  884,   3889,  11,   1172, 1357, 492,   5,     282,   25850, 1438, 916,
            12,    1604, 6,     1437,  1036, 1002, 33,   2852,  72,    3919,  11,    2918, 5,
            611,   6,    2428,  224,   38,   331,  463,  6,     825,   7280,  2020,  6,    2725,
            655,   6,    11,    4570,  2367, 359,  4064, 13,    585,   5,     13246

            // 5879, 29, 14891, 3, 547, 266, 13998, 24960, 16, 3, 6014, 5728, 15, 17589, 64,
            // 5623(for the 24 core)

            // 5879 ,29 ,18 ,439 ,9 ,1536 ,229 ,236 ,13998 ,7 ,24960 ,16 ,3 ,6014 ,5728 ,15 ,7
            // ,17589 ,64 ,5623 ,5 ,316 ,3 ,18503 ,35 ,3 ,18503 ,35 ,3 ,18503 ,35 ,3 ,18503 for
            // 96cores
        };

        for (int iterations = 0; iterations < 1; iterations++)
        {
            std::vector<std::size_t> tokens;
            auto m_batch = configs::batch_config::construct();
            // m_batch.add(configs::prompt_metadata::construct(0, input_ids_1.size(), 0, 0, 0, 32));

            // auto generated = T->forward(input_ids_1, model_config, m_batch);
            // if (!generated.has_value())
            // {

            //     std::println("Generation failed");
            //     return status::error::construct(status::error_code::invalid_arguments);
            // }
            // std::println("Generated token: {}", generated.value());

            // tokens.push_back(generated.value());

            // T->resize_for_next_token();

            // for (int i = 0; i < 32; ++i)
            // {

            //     m_batch.prompt_at(0).increment_sequence_number();

            //     auto next = T->forward_next(generated.value(), m_batch);

            //     if (!next)
            //     {
            //         std::println("forward_next failed");
            //         return 0;
            //     }

            //     generated = std::move(next);

            //     // if (generated.value() == 1) { break; }

            //     tokens.push_back(generated.value());

            //     T->resize_for_next_token();
            // }
            std::println("Final tokens:");

            for (const auto token : tokens) { std::print("{} ,", token); }

            std::println("");
        }
    }
} // namespace
auto main() -> int
{
    std::println("inside main");
    Flan();
    {
        return 0;
    }
} // namespace