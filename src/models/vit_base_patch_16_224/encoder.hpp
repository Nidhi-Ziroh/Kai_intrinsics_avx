#pragma once

#include "components/attention/gqa/gqa_softmax_no_causal_mask.hpp"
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
#include "core/matrices/matrix_utils.hpp"
#include "encoder_weights.hpp"

#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace vit_base {
        class encoder
        {
        public:
            static auto construct(
                const configs::model_config& model_config,
                const std::shared_ptr<buffer::layernorm_buffer>& layernorm_buffer,
                std::shared_ptr<buffer::gqa_buffer>& mha_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                model::vit_base::encoder_weights& wts) noexcept -> encoder;

            auto forward(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;

        private:
            explicit encoder(
                configs::model_config model_config,
                component::layer_norm ln_before,
                component::gqa_softmax_no_causal_mask gqa,
                component::ffn_gelu gelu,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                component::layer_norm ln_after) noexcept
                : m_config{ std::move(model_config) },
                  m_ln_before{ std::move(ln_before) },
                  m_gqa{ std::move(gqa) },
                  m_gelu{ std::move(gelu) },
                  m_io_buffer{ std::move(io_buffer) },
                  m_ln_after{ std::move(ln_after) }
            {
            }

            configs::model_config m_config;
            component::layer_norm m_ln_before;
            component::gqa_softmax_no_causal_mask m_gqa;
            component::ffn_gelu m_gelu;
            std::shared_ptr<buffer::io_buffer> m_io_buffer;
            component::layer_norm m_ln_after;
        };
    } // namespace vit_base
} // namespace model