#pragma once

#include "components/attention/gqa_qwen3/gqa_softmax_act.hpp"
#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/attention/gqa_qwen3/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/swiglu/ffn_swiglu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/bitmask.hpp"
#include "models/qwen3/decoder_weights.hpp"

#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace model {
    namespace qwen3 {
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
                model::qwen3::decoder_weights& weights) noexcept -> decoder;

            /** Prefill over a padded, multi-prompt token buffer. */
            auto
            forward_batch(const utils::bitmask& padding_mask, configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_next(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_next_opt1(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            /** One fused decode step for every request in @p batch. */
            auto forward_next_batch(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto resize_for_next_token_generation(std::size_t rows = 1)
                -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;
            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit decoder(
                configs::model_config model_config,
                component::rms_norm initial_norm,
                component::rms_norm post_attn_norm,
                qk_norm::component::gqa_softmax attention,
                component::ffn_swiglu ffn_swiglu,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_model_config{ std::move(model_config) },
                  m_initial_norm{ std::move(initial_norm) },
                  m_post_attn_norm{ std::move(post_attn_norm) },
                  m_attention{ std::move(attention) },
                  m_ffn_swiglu{ std::move(ffn_swiglu) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            configs::model_config m_model_config;
            component::rms_norm m_initial_norm;
            component::rms_norm m_post_attn_norm;
            qk_norm::component::gqa_softmax m_attention;
            component::ffn_swiglu m_ffn_swiglu;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };
    } // namespace qwen3
} // namespace model