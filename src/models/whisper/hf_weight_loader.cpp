#include "hf_weight_loader.hpp"

#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "hf_weights.hpp"
#include <charconv>
#include <cstddef>
#include <expected>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace model {
    namespace whisper {
        auto hf_load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::whisper::hf_weights& model,
            configs::model_config& config) -> std::expected<void, status::error>
        {
            constexpr std::string_view enc_prefix = "model.encoder.";
            model.m_encoder_weights.m_conv_weights.resize(2);
            model.m_encoder_weights.m_encoder_layer_weights.resize(config.encoder_blocks().value());
            for (auto& m_encoder_layer_weight : model.m_encoder_weights.m_encoder_layer_weights)
            {
                m_encoder_layer_weight.m_ffn_weight.resize(2);
            }

            model.m_decoder_weights.m_decoder_layer_weights.resize(config.num_blocks());
            for (auto& m_decoder_layer_weight : model.m_decoder_weights.m_decoder_layer_weights)
            {
                m_decoder_layer_weight.m_ffn_weight.resize(2);
            }

            using kv_t = std::pair<const std::string, safe_tensor::tensor>;

            std::vector<const kv_t*> items;
            items.reserve(raw.size());
            for (const auto& kv : raw) { items.emplace_back(&kv); }

        #pragma omp parallel for schedule(static)
            for (auto& item : items)
            {
                const auto& [name, tensor] = *item;
                const std::string_view name_view(name);
                if (name_view[6] == 'e')
                {
                    const std::string_view encoder_rest = name_view.substr(enc_prefix.size());
                    const std::size_t dot               = encoder_rest.find('.');
                    const std::string_view key          = encoder_rest.substr(0, dot);
                    const std::string_view tail         = encoder_rest.substr(dot + 1);

                    if (key[0] == 'e')
                    {
                        auto wt = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        model.m_encoder_weights.m_embed_positions_weight = std::move(*wt);
                    }
                    else if (key.size() == 5 && key[0] == 'c')
                    {
                        const int conv_idx = (key[4] - '1');

                        auto& conv = model.m_encoder_weights.m_conv_weights[conv_idx];

                        if (tail == "bias")
                        {
                            auto bias   = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                            conv.m_bias = std::move(*bias);
                        }
                        else
                        {
                            auto weight =
                                safe_tensor_loader::tensor_to_tiled<__bf16, row_major, row_major>(
                                    tensor);
                            weight->transpose();
                            conv.m_weight = std::move(*weight);
                        }
                    }
                    else if (key == "layer_norm")
                    {
                        auto& ln = model.m_encoder_weights.m_layer_norm_weight;
                        if (tail == "bias")
                        {
                            auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                            ln.m_bias = std::move(*bias);
                        }
                        else
                        {
                            auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                            ln.m_weight = std::move(*weight);
                        }
                    }
                    else
                    {
                        const std::size_t layer_dot          = tail.find('.');
                        const std::string_view layer_idx_str = tail.substr(0, layer_dot);
                        std::size_t layer_idx_int            = 0;
                        std::from_chars(
                            layer_idx_str.data(),
                            layer_idx_str.data() + layer_idx_str.size(),
                            layer_idx_int);

                        const std::string_view layer_str  = tail.substr(layer_dot + 1);
                        const std::size_t layer_dot_key   = layer_str.find('.');
                        const std::string_view layer_key  = layer_str.substr(0, layer_dot_key);
                        const std::string_view layer_tail = layer_str.substr(layer_dot_key + 1);

                        auto& layer_wt =
                            model.m_encoder_weights.m_encoder_layer_weights[layer_idx_int];

                        if (layer_key.size() == 3 && layer_key.starts_with("fc"))
                        {
                            const std::size_t ffn_idx = (layer_key[2] - '1');
                            auto& ffn                 = layer_wt.m_ffn_weight[ffn_idx];

                            if (layer_tail == "bias")
                            {
                                auto bias =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                ffn.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                weight->transpose();
                                ffn.m_weight = std::move(*weight);
                            }
                        }
                        else if (layer_key == "final_layer_norm")
                        {
                            auto& final_ln = layer_wt.m_final_layer_norm_weight;
                            if (layer_tail == "bias")
                            {
                                auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                final_ln.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                final_ln.m_weight = std::move(*weight);
                            }
                        }
                        else if (layer_key == "self_attn_layer_norm")
                        {
                            auto& attn_ln = layer_wt.m_self_attn_layer_norm_weight;
                            if (layer_tail == "bias")
                            {
                                auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                attn_ln.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                attn_ln.m_weight = std::move(*weight);
                            }
                        }
                        else
                        {
                            const std::size_t attn_dot       = layer_tail.find('.');
                            const std::string_view attn_key  = layer_tail.substr(0, attn_dot);
                            const std::string_view attn_tail = layer_tail.substr(attn_dot + 1);

                            auto& self_attn = layer_wt.m_attn_weight;

                            if (attn_key == "k_proj")
                            {
                                auto weight =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                self_attn.m_k_proj_weight = std::move(*weight);
                                self_attn.m_k_proj_weight->transpose();
                            }
                            else if (attn_key == "out_proj")
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_out_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_out_proj_weight = std::move(*weight);
                                    self_attn.m_out_proj_weight->transpose();
                                }
                            }
                            else if (attn_key == "q_proj")
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_q_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_q_proj_weight = std::move(*weight);
                                    self_attn.m_q_proj_weight->transpose();
                                }
                            }
                            else
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_v_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_v_proj_weight = std::move(*weight);
                                    self_attn.m_v_proj_weight->transpose();
                                }
                            }
                        }
                    }
                }
                else
                {
                    const std::string_view decoder_rest = name_view.substr(
                        enc_prefix.size()); // model.encoder and model.decoder have same size
                    const std::size_t dot       = decoder_rest.find('.');
                    const std::string_view key  = decoder_rest.substr(0, dot);
                    const std::string_view tail = decoder_rest.substr(dot + 1);

                    if (key == "embed_positions")
                    {
                        auto wt = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        model.m_decoder_weights.m_embed_positions_weight = std::move(*wt);
                    }
                    else if (key == "embed_tokens")
                    {
                        auto wt = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        model.m_decoder_weights.m_embed_tokens_weight = std::move(*wt);
                    }
                    else if (key == "layer_norm")
                    {
                        auto& ln = model.m_decoder_weights.m_layer_norm;
                        if (tail == "bias")
                        {
                            auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                            ln.m_bias = std::move(*bias);
                        }
                        else
                        {
                            auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                            ln.m_weight = std::move(*weight);
                        }
                    }
                    else
                    {
                        const std::size_t layer_dot          = tail.find('.');
                        const std::string_view layer_idx_str = tail.substr(0, layer_dot);
                        std::size_t layer_idx_int            = 0;
                        std::from_chars(
                            layer_idx_str.data(),
                            layer_idx_str.data() + layer_idx_str.size(),
                            layer_idx_int);

                        const std::string_view layer_str  = tail.substr(layer_dot + 1);
                        const std::size_t layer_dot_key   = layer_str.find('.');
                        const std::string_view layer_key  = layer_str.substr(0, layer_dot_key);
                        const std::string_view layer_tail = layer_str.substr(layer_dot_key + 1);

                        auto& layer_wt =
                            model.m_decoder_weights.m_decoder_layer_weights[layer_idx_int];

                        if (layer_key == "encoder_attn")
                        {
                            const std::size_t attn_dot       = layer_tail.find('.');
                            const std::string_view attn_key  = layer_tail.substr(0, attn_dot);
                            const std::string_view attn_tail = layer_tail.substr(attn_dot + 1);

                            auto& encoder_attn = layer_wt.m_encoder_attn_weight;

                            if (attn_key == "k_proj")
                            {
                                auto weight =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                weight->transpose();
                                encoder_attn.m_k_proj_weight = std::move(*weight);
                            }
                            else if (attn_key == "out_proj")
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    encoder_attn.m_out_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    weight->transpose();
                                    encoder_attn.m_out_proj_weight = std::move(*weight);
                                }
                            }
                            else if (attn_key == "q_proj")
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    encoder_attn.m_q_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    weight->transpose();
                                    encoder_attn.m_q_proj_weight = std::move(*weight);
                                }
                            }
                            else
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    encoder_attn.m_v_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    weight->transpose();
                                    encoder_attn.m_v_proj_weight = std::move(*weight);
                                }
                            }
                        }
                        else if (layer_key == "encoder_attn_layer_norm")
                        {
                            auto& attn_ln = layer_wt.m_encoder_attn_layer_norm_weight;
                            if (layer_tail == "bias")
                            {
                                auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                attn_ln.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                attn_ln.m_weight = std::move(*weight);
                            }
                        }
                        else if (layer_key.size() == 3 && layer_key.starts_with("fc"))
                        {
                            const std::size_t ffn_idx = (layer_key[2] - '1');
                            auto& ffn                 = layer_wt.m_ffn_weight[ffn_idx];

                            if (layer_tail == "bias")
                            {
                                auto bias =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                ffn.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                weight->transpose();
                                ffn.m_weight = std::move(*weight);
                            }
                        }
                        else if (layer_key == "final_layer_norm")
                        {
                            auto& final_ln = layer_wt.m_final_layer_norm_weight;
                            if (layer_tail == "bias")
                            {
                                auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                final_ln.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                final_ln.m_weight = std::move(*weight);
                            }
                        }
                        else if (layer_key == "self_attn")
                        {
                            const std::size_t attn_dot       = layer_tail.find('.');
                            const std::string_view attn_key  = layer_tail.substr(0, attn_dot);
                            const std::string_view attn_tail = layer_tail.substr(attn_dot + 1);

                            auto& self_attn = layer_wt.m_attn_weight;

                            if (attn_key == "k_proj")
                            {
                                auto weight =
                                    safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                                weight->transpose();
                                self_attn.m_k_proj_weight = std::move(*weight);
                            }
                            else if (attn_key == "out_proj")
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_out_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    weight->transpose();
                                    self_attn.m_out_proj_weight = std::move(*weight);
                                }
                            }
                            else if (attn_key == "q_proj")
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_q_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    weight->transpose();
                                    self_attn.m_q_proj_weight = std::move(*weight);
                                }
                            }
                            else
                            {
                                if (attn_tail == "bias")
                                {
                                    auto bias =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    self_attn.m_v_proj_bias = std::move(*bias);
                                }
                                else
                                {
                                    auto weight =
                                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                                            tensor);
                                    weight->transpose();
                                    self_attn.m_v_proj_weight = std::move(*weight);
                                }
                            }
                        }
                        else
                        {
                            auto& attn_ln = layer_wt.m_self_attn_layer_norm_weight;
                            if (layer_tail == "bias")
                            {
                                auto bias = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                attn_ln.m_bias = std::move(*bias);
                            }
                            else
                            {
                                auto weight = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                                attn_ln.m_weight = std::move(*weight);
                            }
                        }
                    }
                }
            }

            if (!model.m_decoder_weights.m_lm_head_weight.has_value())
            {
                model.m_decoder_weights.m_lm_head_weight =
                    basic::matrix<__bf16, row_major>::construct_from(
                        model.m_decoder_weights.m_embed_tokens_weight.value());
                model.m_decoder_weights.m_lm_head_weight->transpose();
            }
            return {};
        }
    } // namespace whisper
} // namespace model
