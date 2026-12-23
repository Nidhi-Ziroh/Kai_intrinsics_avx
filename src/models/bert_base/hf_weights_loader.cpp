#include "hf_weights_loader.hpp"

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "hf_weights.hpp"
#include "models/bert_base/encoder_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

auto hf_load_weights(
    const std::unordered_map<std::string, safe_tensor::tensor>& raw,
    model::bert::hf_weights& model,
    const std::size_t num_layers) -> std::expected<void, status::error>
{
    using loader = safe_tensor_loader;

    {
        auto word = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at("bert.embeddings.word_embeddings.weight"));
        if (!word) { return word.error().propagate(); }
        model.word_embeddings = std::move(*word);
    }

    {
        auto pos = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at("bert.embeddings.position_embeddings.weight"));
        if (!pos) { return pos.error().propagate(); }
        model.position_embeddings = std::move(*pos);
    }

    {
        auto tok = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at("bert.embeddings.token_type_embeddings.weight"));
        if (!tok) { return tok.error().propagate(); }
        model.token_type_embeddings = std::move(*tok);
    }

    {
        auto gamma = loader::tensor_to_vector<__bf16>(raw.at("bert.embeddings.LayerNorm.gamma"));
        auto beta  = loader::tensor_to_vector<__bf16>(raw.at("bert.embeddings.LayerNorm.beta"));

        if (!gamma || !beta)
        {
            return status::error::construct(
                status::error_code::invalid_operation,
                "embedding LayerNorm load failed");
        }

        model.embedding_ln_gamma = std::move(*gamma);
        model.embedding_ln_beta  = std::move(*beta);
    }

    model.layers.clear();
    model.layers.resize(num_layers);

    std::expected<void, status::error> first_error{};

    for (std::size_t i = 0; i < num_layers; ++i)
    {
        if (!first_error.has_value()) { continue; }

        const auto p = "bert.encoder.layer." + std::to_string(i) + ".";

        auto input_ln_gamma =
            loader::tensor_to_vector<__bf16>(raw.at(p + "attention.output.LayerNorm.gamma"));
        auto input_ln_beta =
            loader::tensor_to_vector<__bf16>(raw.at(p + "attention.output.LayerNorm.beta"));

        if (!input_ln_gamma || !input_ln_beta)
        {
            first_error = std::unexpected(
                status::error::construct(
                    status::error_code::invalid_operation,
                    "attention LayerNorm load failed"));
            continue;
        }

        auto q_w =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.self.query.weight"));
        auto q_b =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.self.query.bias"));

        auto k_w =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.self.key.weight"));
        auto k_b =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.self.key.bias"));

        auto v_w =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.self.value.weight"));
        auto v_b =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.self.value.bias"));

        auto o_w = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at(p + "attention.output.dense.weight"));
        auto o_b =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "attention.output.dense.bias"));

        if (!q_w || !q_b || !k_w || !k_b || !v_w || !v_b || !o_w || !o_b)
        {
            first_error = std::unexpected(
                status::error::construct(
                    status::error_code::invalid_operation,
                    "attention weight load failed"));
            continue;
        }

        q_w->transpose();
        k_w->transpose();
        v_w->transpose();
        o_w->transpose();

        auto attn = model::bert::attention_weights::construct(
            std::move(*q_w),
            std::move(*k_w),
            std::move(*v_w),
            std::move(*q_b),
            std::move(*k_b),
            std::move(*v_b),
            std::move(*o_w),
            std::move(*o_b));

        auto ffn1_w =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "intermediate.dense.weight"));
        auto ffn1_b =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "intermediate.dense.bias"));

        auto ffn2_w =
            loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "output.dense.weight"));
        auto ffn2_b = loader::tensor_to_matrix<__bf16, row_major>(raw.at(p + "output.dense.bias"));

        auto post_ln_gamma = loader::tensor_to_vector<__bf16>(raw.at(p + "output.LayerNorm.gamma"));
        auto post_ln_beta  = loader::tensor_to_vector<__bf16>(raw.at(p + "output.LayerNorm.beta"));

        if (!ffn1_w || !ffn1_b || !ffn2_w || !ffn2_b || !post_ln_gamma || !post_ln_beta)
        {
            first_error = std::unexpected(
                status::error::construct(status::error_code::invalid_operation, "ffn load failed"));
            continue;
        }

        ffn1_w->transpose();
        ffn2_w->transpose();

        auto mlp = model::bert::mlp_weights::construct(
            std::move(*ffn1_w),
            std::move(*ffn1_b),
            std::move(*ffn2_w),
            std::move(*ffn2_b));

        auto block = model::bert::block_layer_weights::construct(
            std::move(*input_ln_gamma),
            std::move(*input_ln_beta),
            std::move(attn),
            std::move(mlp),
            std::move(*post_ln_gamma),
            std::move(*post_ln_beta));

        auto& layer_slot = model.layers.at(i);
        layer_slot       = model::bert::encoder_weights{ std::move(block) };
    }

    if (!first_error) { return first_error; }

    {
        auto trans_w = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at("cls.predictions.transform.dense.weight"));
        auto trans_b = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at("cls.predictions.transform.dense.bias"));

        auto ln_gamma =
            loader::tensor_to_vector<__bf16>(raw.at("cls.predictions.transform.LayerNorm.gamma"));
        auto ln_beta =
            loader::tensor_to_vector<__bf16>(raw.at("cls.predictions.transform.LayerNorm.beta"));

        if (!trans_w || !trans_b || !ln_gamma || !ln_beta)
        {
            return status::error::construct(
                status::error_code::invalid_operation,
                "mlm head load failed");
        }

        trans_w->transpose();

        model.mlm_transform_weight = std::move(*trans_w);
        model.mlm_transform_bias   = std::move(*trans_b);
        model.mlm_ln_gamma         = std::move(*ln_gamma);
        model.mlm_ln_beta          = std::move(*ln_beta);

        auto lm = loader::tensor_to_matrix<__bf16, row_major>(
            raw.at("bert.embeddings.word_embeddings.weight"));

        auto lm_bias = loader::tensor_to_matrix<__bf16, row_major>(raw.at("cls.predictions.bias"));

        if (!lm || !lm_bias)
        {
            return status::error::construct(
                status::error_code::invalid_operation,
                "lm head load failed");
        }

        lm->transpose();

        model.lm_head_weight = std::move(*lm);
        model.lm_head_bias   = std::move(*lm_bias);
    }

    return {};
}
