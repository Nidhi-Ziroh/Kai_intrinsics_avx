#pragma once

#include "components/attention/gqa/gqa_softmax_Flan_encoder.hpp"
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
#include "encoder_weights.hpp"
#include "models/Flan_T5/hf_weights.hpp"
#include <expected>
#include <memory>
#include <optional>
#include <utility>

namespace model {
    namespace Flan_T5 {
        class encoder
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
                model::Flan_T5_encoder::block_layer_weights& weights) noexcept -> encoder;

            auto forward_parallel(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto resize_for_next_token_generation() -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;

            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit encoder(
                configs::model_config model_config,
                component::rms_norm initial_norm,
                component::rms_norm post_attn_norm,
                component::gqa_softmax_rpe attention,
                component::ffn_gated_gelu ffn_gated_gelu,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_model_config{ std::move(model_config) },
                  m_initial_norm{ std::move(initial_norm) },
                  m_post_attn_norm{ std::move(post_attn_norm) },
                  m_attention{ std::move(attention) },
                  m_ffn_gated_gelu{ std::move(ffn_gated_gelu) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            configs::model_config m_model_config;
            component::rms_norm m_initial_norm;
            component::rms_norm m_post_attn_norm;
            component::gqa_softmax_rpe m_attention;
            component::ffn_gated_gelu m_ffn_gated_gelu;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };
    } // namespace Flan_T5
} // namespace model