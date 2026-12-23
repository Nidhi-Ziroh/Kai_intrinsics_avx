#pragma once

#include "components/attention/gqa/gqa_softmax_Flan_decoder.hpp"
#include "components/attention/gqa/gqa_softmax_no_causal_mask flan.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gated_gelu/ffn_gated_gelu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "models/Flan_T5/decoder_weights.hpp"
#include <cstdlib>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace Flan_T5 {
        class decoder
        {
            using value_type  = __bf16;
            using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        public:
            static auto construct(
                const configs::model_config& model_config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                std::shared_ptr<buffer::relative_bias_encoding_buffer>
                    relative_bias_encoding_buffer,
                model::Flan_T5_decoder::block_layer_weights& weights) noexcept -> decoder;
            auto forward(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_next_opt1(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto init_cross_attention(
                std::vector<tiled::row_row_major_numa_bf16>& input_x,
                configs::batch_config& batch) -> std::expected<void, status::error>;

            auto resize_for_next_token_generation() -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;

            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit decoder(
                configs::model_config model_config,
                component::rms_norm rms_self_attn,
                component::rms_norm rms_cross_attn,
                component::rms_norm rms_ffn,
                component::gqa_softmax_decoder attention,
                component::gqa_flan cross_attention,
                component::ffn_gated_gelu ffn_gated_gelu,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_model_config{ std::move(model_config) },
                  m_rms_self_attn{ std::move(rms_self_attn) },
                  m_rms_cross_attn{ std::move(rms_cross_attn) },
                  m_rms_ffn{ std::move(rms_ffn) },
                  m_attention{ std::move(attention) },
                  m_cross_attention{ std::move(cross_attention) },
                  m_ffn_gated_gelu{ std::move(ffn_gated_gelu) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            configs::model_config m_model_config;
            component::rms_norm m_rms_self_attn;
            component::rms_norm m_rms_cross_attn;
            component::rms_norm m_rms_ffn;
            component::gqa_softmax_decoder m_attention;
            component::gqa_flan m_cross_attention;
            component::ffn_gated_gelu m_ffn_gated_gelu;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };
    } // namespace Flan_T5
} // namespace model