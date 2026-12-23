#include "hf_weight_loader.hpp"

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"
#include "hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>

namespace model {
    namespace llama3_2 {
        auto hf_load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::llama3_2::hf_weights& model,
            const std::size_t num_layers) -> std::expected<void, status::error>
        {
            {
                auto emb = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at("model.embed_tokens.weight"));
                auto lm = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at("model.embed_tokens.weight"));

                if (!emb) { return emb.error().propagate(); }
                if (!lm) { return lm.error().propagate(); }
                auto embeddings = tiled::matrix<__bf16, row_major, row_major>::construct_from(
                    emb.value(),
                    emb->rows(),
                    emb->cols());
                model.token_embedding = std::move(*embeddings);
                lm->transpose();
                model.lm_head = std::move(lm.value());
            }

            {
                auto norm =
                    safe_tensor_loader::tensor_to_vector<__bf16>(raw.at("model.norm.weight"));
                if (!norm) { return norm.error().propagate(); }

                model.final_rmsnorm = std::move(*norm);
            }

            model.decoders.clear();
            model.decoders.resize(num_layers);

            std::expected<void, status::error> first_error{};

        #pragma omp parallel for
            for (std::size_t i = 0; i < num_layers; ++i)
            {
                if (!first_error.has_value()) { continue; }

                const auto p = "model.layers." + std::to_string(i) + ".";

                auto in_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "input_layernorm.weight"));

                auto post_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "post_attention_layernorm.weight"));

                if (!in_norm || !post_norm)
                {
                    {
                        if (first_error.has_value())
                        {
                            first_error = std::unexpected(
                                status::error::construct(
                                    status::error_code::invalid_operation,
                                    "rmsnorm load failed"));
                        }
                    }
                    continue;
                }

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

                auto attn = model::llama3_2::attention_weights::construct(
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

                auto mlp = model::llama3_2::mlp_weights::construct(
                    std::move(*gate),
                    std::move(*up),
                    std::move(*down));

                auto block = model::llama3_2::block_layer_weights::construct(
                    std::move(*in_norm),
                    std::move(*post_norm),
                    std::move(attn),
                    std::move(mlp));

                model.decoders[i] = model::llama3_2::decoder_weights{ std::move(block) };
            }

            if (!first_error) { return first_error; }

            return {};
        }
    } // namespace llama3_2
} // namespace model
