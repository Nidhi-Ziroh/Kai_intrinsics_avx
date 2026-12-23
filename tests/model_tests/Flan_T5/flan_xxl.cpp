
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
        std::println("Flan t5 xxl weight");

        auto maybe_safetensorL = safe_tensor_loader::load(
            "/home/intel/ziroh/Tirupati/kai_intrinsics/kai_intrinsics/Flan");
        auto safetensorL = std::move(*maybe_safetensorL);

        const std::unordered_set<std::size_t> eos_id = { 1 };

        auto model_config = configs::model_config::construct(
            /* context_len */ 512,

            /* vector_dim */ 4096,

            /* num_heads */ 64,

            /* num_kv_heads */ 64,

            /* head_dim */ 64,

            /* decoder_blocks */ 24,

            /* rms_norm_eps */ 1e-6F,

            /* rope_theta */ 0.0F,

            /* inner_dim */ 10240,

            /* vocab_len */ 32128,

            /* model_name */ "google/flan-t5-xxl",

            /* eos_ids */ eos_id,

            /* group_norm_groups */ std::nullopt,

            /* partial_rotary_factor */ std::nullopt,

            /* sliding_window_size */ std::nullopt,

            /* image_size */ std::nullopt,

            /* patch_size */ std::nullopt,

            /* num_channels */ std::nullopt,

            /* decoder_start_token_id */ 0,

            /* num_mel_bins */ std::nullopt,

            /* encoder_blocks */ 24);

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

        };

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
    std::println("inside main");
    Flan();
    {
        return 0;
    }
} // namespace