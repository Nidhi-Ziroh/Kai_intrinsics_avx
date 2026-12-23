#include "hf_weight_loader.hpp"

#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "models/Flan_T5/decoder_weights.hpp"
#include "models/Flan_T5/encoder_weights.hpp"
#include "models/Flan_T5/hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace model {
    namespace Flan_T5 {
        auto hf_load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::Flan_T5::hf_weights& model,
            const configs::model_config& config) -> std::expected<void, status::error>
        {
            using namespace model;

            auto num_encoder_layers = config.encoder_blocks();
            auto num_decoder_layers = config.num_blocks();

            auto shared =
                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(raw.at("shared.weight"));

            if (!shared) { return std::unexpected(shared.error().propagate()); }

            model.shared_embedding = std::move(*shared);

            auto enc_rel_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"));

            if (!enc_rel_bias) { return enc_rel_bias.error().propagate(); }

            model.encoder_relative_bias_encoding = std::move(*enc_rel_bias);

            auto dec_rel_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                raw.at("decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"));

            if (!dec_rel_bias) { return dec_rel_bias.error().propagate(); }

            model.decoder_relative_bias_encoding = std::move(*dec_rel_bias);

            auto enc_final_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                raw.at("encoder.final_layer_norm.weight"));

            if (!enc_final_norm) { return enc_final_norm.error().propagate(); }

            model.encoder_final_layer_norm = std::move(*enc_final_norm);

            auto dec_final_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                raw.at("decoder.final_layer_norm.weight"));

            if (!dec_final_norm) { return dec_final_norm.error().propagate(); }

            model.decoder_final_layer_norm = std::move(*dec_final_norm);

            auto lm_head =
                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(raw.at("lm_head.weight"));

            if (!lm_head) { return std::unexpected(lm_head.error().propagate()); }

            lm_head->transpose();

            model.lm_head = std::move(*lm_head);

            // encoder block started here

            std::vector<Flan_T5_encoder::block_layer_weights> enc_blocks;
            enc_blocks.reserve(num_encoder_layers.value());

            for (std::size_t i = 0; i < num_encoder_layers; ++i)

            {
                const auto p = "encoder.block." + std::to_string(i) + ".";

                auto self_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layer.0.layer_norm.weight"));

                auto ff_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layer.1.layer_norm.weight"));

                if (!self_norm || !ff_norm)
                {
                    return std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "encoder norm load failed"));
                }

                auto q = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.q.weight"));
                auto k = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.k.weight"));
                auto v = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.v.weight"));
                auto o = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.o.weight"));

                if (!q || !k || !v || !o)
                {
                    return std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "encoder attention load failed"));
                }

                q->transpose();
                k->transpose();
                v->transpose();
                o->transpose();

                auto attn = Flan_T5_encoder::attention_weights::construct(
                    std::move(*q),
                    std::move(*k),
                    std::move(*v),
                    std::move(*o));

                auto wi_0 = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.DenseReluDense.wi_0.weight"));

                auto wi_1 = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.DenseReluDense.wi_1.weight"));

                auto wo = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.DenseReluDense.wo.weight"));

                if (!wi_0 || !wi_1 || !wo)
                {
                    return std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "encoder ffn load failed"));
                }

                wi_0->transpose();
                wi_1->transpose();
                wo->transpose();

                auto ffn = Flan_T5_encoder::DenseReluDense::construct(
                    std::move(*wi_0),
                    std::move(*wi_1),
                    std::move(*wo));

                enc_blocks.emplace_back(
                    std::move(*self_norm),
                    std::move(*ff_norm),
                    std::move(attn),
                    std::move(ffn));
            }

            model.encoder = Flan_T5_encoder::encoder_weights::construct(std::move(enc_blocks));

            // decoder block started here
            std::vector<Flan_T5_decoder::block_layer_weights> dec_blocks;
            dec_blocks.reserve(num_decoder_layers);

            for (std::size_t i = 0; i < num_decoder_layers; ++i)
            {
                const auto p = "decoder.block." + std::to_string(i) + ".";

                auto self_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layer.0.layer_norm.weight"));
                auto cross_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layer.1.layer_norm.weight"));
                auto ff_norm = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layer.2.layer_norm.weight"));

                if (!self_norm || !cross_norm || !ff_norm)
                {
                    return std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "decoder norm load failed"));
                }

                auto sq = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.q.weight"));
                auto sk = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.k.weight"));
                auto sv = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.v.weight"));
                auto so = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.0.SelfAttention.o.weight"));

                auto cq = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.EncDecAttention.q.weight"));
                auto ck = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.EncDecAttention.k.weight"));
                auto cv = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.EncDecAttention.v.weight"));
                auto co = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.1.EncDecAttention.o.weight"));

                if (!sq || !sk || !sv || !so || !cq || !ck || !cv || !co)
                {
                    return std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "decoder attention load failed"));
                }

                sq->transpose();
                sk->transpose();
                sv->transpose();
                so->transpose();
                cq->transpose();
                ck->transpose();
                cv->transpose();
                co->transpose();

                auto self_attn = Flan_T5_decoder::attention_weights::construct(
                    std::move(*sq),
                    std::move(*sk),
                    std::move(*sv),
                    std::move(*so));

                auto cross_attn = Flan_T5_decoder::attention_weights::construct(
                    std::move(*cq),
                    std::move(*ck),
                    std::move(*cv),
                    std::move(*co));

                auto wi_0 = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.2.DenseReluDense.wi_0.weight"));
                auto wi_1 = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.2.DenseReluDense.wi_1.weight"));
                auto wo = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "layer.2.DenseReluDense.wo.weight"));

                if (!wi_0 || !wi_1 || !wo)
                {
                    return std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "decoder ffn load failed"));
                }

                wi_0->transpose();
                wi_1->transpose();
                wo->transpose();

                auto ffn = Flan_T5_decoder::DenseReluDense::construct(
                    std::move(*wi_0),
                    std::move(*wi_1),
                    std::move(*wo));

                dec_blocks.emplace_back(
                    std::move(*self_norm),
                    std::move(*cross_norm),
                    std::move(*ff_norm),
                    std::move(self_attn),
                    std::move(cross_attn),
                    std::move(ffn));
            }

            model.decoder = Flan_T5_decoder::decoder_weights::construct(std::move(dec_blocks));

            return {};
        }
    } // namespace Flan_T5
} // namespace model
