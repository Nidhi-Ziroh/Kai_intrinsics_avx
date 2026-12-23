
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
        std::println("Flan t5 weight");

        auto maybe_safetensorL =
            safe_tensor_loader::load("/home/tirupati-dash/Flan_T5_XL/kai_intrinsics/Flan_Large");
        auto safetensorL = std::move(*maybe_safetensorL);

        const std::unordered_set<std::size_t> eos_id = { 1 };

        auto model_config = configs::model_config::construct(
            /* context_len */ 512, // from n_positions
            /* vector_dim */ 1024, // d_model
            /* num_heads */ 16,
            /* num_kv_heads */ 16,    // T5 uses full attention heads
            /* head_dim */ 64,        // d_kv
            /* decoder_blocks */ 24,  // num_decoder_layers
            /* rms_norm_eps */ 1e-6F, // layer_norm_epsilon
            /* rope_theta */ 0.0F,    // T5 does not use RoPE
            /* inner_dim */ 2816,     // d_ff
            /* vocab_len */ 32128,    // vocab_size
            /* model_name */ "Flan-T5-Large",
            /* eos_ids */ eos_id,
            /* group_norm_groups */ std::nullopt,
            /* partial_rotary_factor */ std::nullopt,
            /* sliding_window_size */ std::nullopt,
            /* image_size */ std::nullopt,
            /* patch_size */ std::nullopt,
            /* num_channels */ std::nullopt,
            /* decoder_start_token_id */ 0,
            /* num_mel_bins */
            std::nullopt,
            /* encoder_blocks */ 24 // num_layers
        );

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
            // 128 tokens

            // Artificial intelligence is rapidly evolving and reshaping how people interact with
            // technology in everyday life. From virtual assistants and recommendation systems to
            // healthcare diagnostics and autonomous vehicles, AI is becoming deeply integrated into
            // modern society. Its ability to process large amounts of data and identify patterns
            // allows organizations to make better decisions, improve efficiency, and deliver
            // personalized experiences. However, this growth also raises important concerns about
            // privacy, ethics, and job displacement. As AI systems become more powerful, it is
            // essential to ensure they are designed responsibly and used in ways that benefit
            // humanity as a whole. Balancing innovation with ethical considerations will be key

            // 125, 19, 3, 9, 23,
            // 3,   58, 1

            24714, 6123, 19,   7313, 16556, 11,    3,     60,    7,    9516,  53,  149,  151,
            6815,  28,   748,  16,   4604,  280,   5,     1029,  4291, 6165,  7,   11,   10919,
            1002,  12,   4640, 7028, 7,     11,    21286, 3203,  6,    7833,  19,  2852, 7447,
            4580,  139,  941,  2710, 5,     94,    7,     1418,  12,   433,   508, 6201, 13,
            331,   11,   2862, 4264, 1250,  2371,  12,    143,   394,  3055,  6,   1172, 3949,
            6,     11,   2156, 9354, 2704,  5,     611,   6,     48,   1170,  92,  3033, 7,
            359,   3315, 81,   4570, 6,     16083, 6,     11,    613,  27780, 5,   282,  7833,
            1002,  582,  72,   2021, 6,     34,    19,    1832,  12,   766,   79,  33,   876,
            31893, 11,   261,  16,   1155,  24,    1656,  12540, 38,   3,     9,   829,  5,
            4011,  9,    4733, 4337, 28,    11398, 4587,  7,     56,   36,    843

            // output
            // 7833, 19, 2852, 3, 9, 2021, 1464, 21, 3, 60, 7, 9516, 53, 149, 151, 6815]
            // Final Generated Text: AI is becoming a powerful tool for reshaping how people
            // interact
        };

        // dec token
        std::size_t const input_ids_2{ 0 };

        for (int iterations = 0; iterations < 1; iterations++)
        {
            std::vector<std::size_t> tokens;
            auto m_batch = configs::batch_config::construct();
            m_batch.add(configs::prompt_metadata::construct(0, input_ids_1.size(), 0, 32));

            auto generated = T->forward(input_ids_1, model_config, m_batch);
            if (!generated.has_value())
            {

                std::println("Generation failed");
                return status::error::construct(status::error_code::invalid_arguments);
            }
            std::println("Generated token: {}", generated.value());

            tokens.push_back(generated.value());

            T->resize_for_next_token();

            for (int i = 0; i < 32; ++i)
            {

                m_batch.prompt_at(0).increment_sequence_number();

                auto next = T->forward_next(generated.value(), m_batch);

                if (!next)
                {
                    std::println("forward_next failed");
                    return 0;
                }

                generated = std::move(next);

                tokens.push_back(generated.value());

                T->resize_for_next_token();
            }
            std::println("Final tokens:");

            for (const auto token : tokens) { std::println("{} ", token); }

            std::println("");
        }
    }
} // namespace

auto main() -> int
{

    // std::cout << std::unitbuf;
    // std::cerr << std::unitbuf;

    // std::ofstream file("weight2.txt");

    // file << "starting\n";
    //  file.flush();
    std::println("inside main");
    Flan();
    {
        return 0;
    }
    // file.flush();
} // namespace