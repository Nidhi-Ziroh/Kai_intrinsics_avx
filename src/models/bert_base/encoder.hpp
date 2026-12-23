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
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "encoder_weights.hpp"

#include <cstdlib>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace bert {

        class encoder
        {
            using value_type  = __bf16;
            using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        public:
            static auto construct(
                const configs::model_config& model_config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                const std::shared_ptr<buffer::layernorm_buffer>& ln_buffer,
                const std::shared_ptr<buffer::ffn_buffer>& ffn_buffer,
                const std::shared_ptr<buffer::gqa_buffer>& gqa_buffer,
                model::bert::encoder_weights& weights) noexcept -> encoder;

            auto forward(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_parallel(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;

            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit encoder(
                configs::model_config model_config,
                component::gqa_softmax_no_causal_mask attention,
                component::layer_norm layernorm,
                component::ffn_gelu ffn,
                component::layer_norm post_layernorm,
                std::shared_ptr<buffer::io_buffer> io_buffer) noexcept
                : m_config{ std::move(model_config) },
                  m_attention{ std::move(attention) },
                  m_layernorm{ std::move(layernorm) },
                  m_ffn{ std::move(ffn) },
                  m_post_layernorm{ std::move(post_layernorm) },
                  m_io_buffer_shared{ std::move(io_buffer) }
            {
            }

            configs::model_config m_config;

            component::gqa_softmax_no_causal_mask m_attention;
            component::layer_norm m_layernorm;
            component::ffn_gelu m_ffn;
            component::layer_norm m_post_layernorm;

            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };

    } // namespace bert
} // namespace model