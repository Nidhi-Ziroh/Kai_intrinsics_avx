#include "hf_weights.hpp"

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include <optional>
#include <vector>

namespace model {
    namespace whisper {

        auto valid_layer_norm(const layer_norm_weight& ln) noexcept -> bool
        {
            return not_empty(ln.m_bias) && not_empty(ln.m_weight);
        }

        auto valid_ffn(const ffn_layer_weight& ffn) noexcept -> bool
        {
            return has_value(ffn.m_weight) && has_value(ffn.m_bias);
        }

        auto valid_self_attn(const self_attn_weight& attn) noexcept -> bool
        {
            return has_value(attn.m_k_proj_weight) && has_value(attn.m_q_proj_weight) &&
                   has_value(attn.m_v_proj_weight) && has_value(attn.m_out_proj_weight) &&
                   has_value(attn.m_q_proj_bias) && has_value(attn.m_v_proj_bias) &&
                   has_value(attn.m_out_proj_bias);
        }

        auto valid_conv(const conv_weight& conv) noexcept -> bool
        {
            return has_value(conv.m_weight) && not_empty(conv.m_bias);
        }

        auto encoder_weight::valid_encoder() noexcept -> bool
        {

            if (!has_value(m_embed_positions_weight) || !not_empty(m_conv_weights) ||
                !valid_layer_norm(m_layer_norm_weight) || !not_empty(m_encoder_layer_weights))
            {
                return false;
            }

            for (const auto& conv : m_conv_weights)
            {
                if (!valid_conv(conv)) { return false; }
            }

            for (const auto& layer : m_encoder_layer_weights)
            {
                if (!valid_self_attn(layer.m_attn_weight) ||
                    !valid_layer_norm(layer.m_self_attn_layer_norm_weight) ||
                    !valid_layer_norm(layer.m_final_layer_norm_weight) ||
                    !not_empty(layer.m_ffn_weight))
                {
                    return false;
                }

                for (const auto& ffn : layer.m_ffn_weight)
                {
                    if (!valid_ffn(ffn)) { return false; }
                }
            }

            return true;
        }

        auto decoder_weight::valid_decoder() noexcept -> bool
        {

            if (!has_value(m_embed_positions_weight) || !has_value(m_embed_tokens_weight) ||
                !valid_layer_norm(m_layer_norm) || !not_empty(m_decoder_layer_weights) ||
                !has_value(m_lm_head_weight))
            {
                return false;
            }

            for (const auto& layer : m_decoder_layer_weights)
            {
                if (!valid_self_attn(layer.m_attn_weight) ||
                    !valid_self_attn(layer.m_encoder_attn_weight) ||
                    !valid_layer_norm(layer.m_self_attn_layer_norm_weight) ||
                    !valid_layer_norm(layer.m_encoder_attn_layer_norm_weight) ||
                    !valid_layer_norm(layer.m_final_layer_norm_weight) ||
                    !not_empty(layer.m_ffn_weight))
                {
                    return false;
                }

                for (const auto& ffn : layer.m_ffn_weight)
                {
                    if (!valid_ffn(ffn)) { return false; }
                }
            }

            return true;
        }

    } // namespace whisper
} // namespace model
