#pragma once

#include "components/attention/gqa/gqa_whisper_enc.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gelu/ffn_gelu.hpp"
#include "components/ffn/gelu/weights.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "hf_weights.hpp"
#include <expected>
#include <memory>
#include <utility>

//* gqa_buffer, layernorm_buffer is redundant, not getting used anywhere!!
namespace model {
    namespace whisper {
        class encoder
        {
        public:
            static auto construct(
                configs::model_config& model_config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::shared_ptr<buffer::layernorm_buffer> ln_buffer,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                encoder_layer_weight en_weight) -> std::expected<encoder, status::error>;

            auto forward(configs::batch_config& batch) -> std::expected<void, status::error>;
            auto reset() -> std::expected<void, status::error>;

            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit encoder(
                std::shared_ptr<buffer::io_buffer> io_buffer,
                component::layer_norm self_attn_layer_norm,
                component::gqa_softmax_whisper_enc attn,
                component::layer_norm final_layer_norm,
                component::ffn_gelu ffn_gelu_comp)
                : m_io_buffer_shared(std::move(io_buffer)),
                  m_self_attn_layer_norm(std::move(self_attn_layer_norm)),
                  m_attn(std::move(attn)),
                  m_final_layer_norm(std::move(final_layer_norm)),
                  m_ffn_gelu(std::move(ffn_gelu_comp))
            {
            }
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            component::layer_norm m_self_attn_layer_norm;
            component::gqa_softmax_whisper_enc m_attn;
            component::layer_norm m_final_layer_norm;
            component::ffn_gelu m_ffn_gelu;
        };
    } // namespace whisper
} // namespace model