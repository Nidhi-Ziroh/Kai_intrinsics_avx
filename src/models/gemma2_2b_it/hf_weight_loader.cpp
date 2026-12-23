#include "hf_weight_loader.hpp"

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "models/gemma2_2b_it/decoder_weights.hpp"
#include "models/gemma2_2b_it/hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gemma2_2b_it {
    auto hf_load_weights(
        const std::unordered_map<std::string, safe_tensor::tensor>& raw,
        model::gemma2_2b_it::hf_weights& model,
        const std::size_t num_layers) -> std::expected<void, status::error>
    {
        const auto add_one_to_gamma = [](std::vector<__bf16>& gamma) noexcept
        {
            for (auto& v : gamma) { v = v + static_cast<__bf16>(1.0F); }
        };

        {
            auto emb = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at("model.embed_tokens.weight"));

            if (!emb) { return emb.error().propagate(); }

            model.token_embedding = std::move(*emb);
        }

        {
            auto norm = safe_tensor_loader::tensor_to_vector<__bf16>(raw.at("model.norm.weight"));

            if (!norm) { return norm.error().propagate(); }

            add_one_to_gamma(*norm);
            model.final_norm = std::move(*norm);
        }

        model.decoders.clear();
        model.decoders.resize(num_layers);

        std::expected<void, status::error> first_error{};

    #pragma omp parallel for num_threads(96)
        for (std::size_t i = 0; i < num_layers; ++i)
        {
            if (!first_error.has_value()) { continue; }

            const auto p = "model.layers." + std::to_string(i) + ".";

            auto in_norm =
                safe_tensor_loader::tensor_to_vector<__bf16>(raw.at(p + "input_layernorm.weight"));

            auto post_attn_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                raw.at(p + "post_attention_layernorm.weight"));

            auto pre_ffn_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                raw.at(p + "pre_feedforward_layernorm.weight"));

            auto post_ffn_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                raw.at(p + "post_feedforward_layernorm.weight"));

            if (!in_norm || !post_attn_norm || !pre_ffn_norm || !post_ffn_norm)
            {
    #pragma omp critical
                {
                    if (first_error.has_value())
                    {
                        first_error = std::unexpected(
                            status::error::construct(
                                status::error_code::invalid_operation,
                                "layernorm load failed"));
                    }
                }
                continue;
            }

            add_one_to_gamma(*in_norm);
            add_one_to_gamma(*post_attn_norm);
            add_one_to_gamma(*pre_ffn_norm);
            add_one_to_gamma(*post_ffn_norm);

            auto q = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "self_attn.q_proj.weight"));
            auto k = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "self_attn.k_proj.weight"));
            auto v = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "self_attn.v_proj.weight"));
            auto o = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "self_attn.o_proj.weight"));

            if (!q || !k || !v || !o)
            {
    #pragma omp critical
                {
                    if (first_error.has_value())
                    {
                        first_error = std::unexpected(
                            status::error::construct(
                                status::error_code::invalid_operation,
                                "attention load failed"));
                    }
                }
                continue;
            }

            q->transpose();
            k->transpose();
            v->transpose();
            o->transpose();

            auto attn = model::gemma2_2b_it::attention_weights::construct(
                std::move(*q),
                std::move(*k),
                std::move(*v),
                std::move(*o));

            auto gate = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "mlp.gate_proj.weight"));
            auto up = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "mlp.up_proj.weight"));
            auto down = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at(p + "mlp.down_proj.weight"));

            if (!gate || !up || !down)
            {
    #pragma omp critical
                {
                    if (first_error.has_value())
                    {
                        first_error = std::unexpected(
                            status::error::construct(
                                status::error_code::invalid_operation,
                                "mlp load failed"));
                    }
                }
                continue;
            }

            gate->transpose();
            up->transpose();
            down->transpose();

            auto mlp = model::gemma2_2b_it::mlp_weights::construct(
                std::move(*gate),
                std::move(*up),
                std::move(*down));

            auto block = model::gemma2_2b_it::block_layer_weights::construct(
                std::move(*in_norm),
                std::move(*post_attn_norm),
                std::move(*pre_ffn_norm),
                std::move(*post_ffn_norm),
                std::move(attn),
                std::move(mlp));

            model.decoders.at(i) = model::gemma2_2b_it::decoder_weights{ std::move(block) };
        }
        auto lm_head =
            basic::matrix<__bf16, row_major>::construct_from(model.token_embedding.value());
        lm_head.transpose();
        model.lm_head = std::move(lm_head);
        if (!first_error) { return first_error; }

        return {};
    }
} // namespace gemma2_2b_it
