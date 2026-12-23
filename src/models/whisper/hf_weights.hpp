#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include <optional>
#include <vector>
namespace model {
    namespace whisper {

        struct conv_weight
        {
            std::vector<__bf16> m_bias;
            std::optional<tiled::matrix<__bf16, row_major, row_major>> m_weight;
        };

        struct layer_norm_weight
        {
            std::vector<__bf16> m_bias;
            std::vector<__bf16> m_weight;
        };

        struct ffn_layer_weight
        {
            std::optional<basic::matrix<__bf16, row_major>> m_bias;
            std::optional<basic::matrix<__bf16, row_major>> m_weight;
        };

        struct self_attn_weight
        {
            std::optional<basic::matrix<__bf16, row_major>> m_k_proj_weight;

            std::optional<basic::matrix<__bf16, row_major>> m_out_proj_bias;
            std::optional<basic::matrix<__bf16, row_major>> m_out_proj_weight;

            std::optional<basic::matrix<__bf16, row_major>> m_q_proj_bias;
            std::optional<basic::matrix<__bf16, row_major>> m_q_proj_weight;

            std::optional<basic::matrix<__bf16, row_major>> m_v_proj_bias;
            std::optional<basic::matrix<__bf16, row_major>> m_v_proj_weight;
        };

        struct encoder_layer_weight
        {
            std::vector<ffn_layer_weight> m_ffn_weight;
            layer_norm_weight m_final_layer_norm_weight;
            self_attn_weight m_attn_weight;
            layer_norm_weight m_self_attn_layer_norm_weight;
        };

        inline auto has_value(const auto& opt) noexcept -> bool { return opt.has_value(); }

        inline auto not_empty(const auto& v) noexcept -> bool { return !v.empty(); }

        struct encoder_weight
        {
            std::optional<basic::matrix<__bf16, row_major>> m_embed_positions_weight;
            std::vector<conv_weight> m_conv_weights;
            layer_norm_weight m_layer_norm_weight;
            std::vector<encoder_layer_weight> m_encoder_layer_weights;

            auto valid_encoder() noexcept -> bool;
        };

        struct decoder_layer_weight
        {
            self_attn_weight m_encoder_attn_weight;
            layer_norm_weight m_encoder_attn_layer_norm_weight;
            std::vector<ffn_layer_weight> m_ffn_weight;
            layer_norm_weight m_final_layer_norm_weight;
            self_attn_weight m_attn_weight;
            layer_norm_weight m_self_attn_layer_norm_weight;
        };

        struct decoder_weight
        {
            std::optional<basic::matrix<__bf16, row_major>> m_embed_positions_weight;
            std::optional<basic::matrix<__bf16, row_major>> m_embed_tokens_weight;
            std::optional<basic::matrix<__bf16, row_major>> m_lm_head_weight;
            layer_norm_weight m_layer_norm;
            std::vector<decoder_layer_weight> m_decoder_layer_weights;

            auto valid_decoder() noexcept -> bool;
        };

        struct hf_weights
        {
            encoder_weight m_encoder_weights;
            decoder_weight m_decoder_weights;
            auto is_valid() noexcept -> bool
            {
                return m_encoder_weights.valid_encoder() && m_decoder_weights.valid_decoder();
            }
        };

    } // namespace whisper
} // namespace model