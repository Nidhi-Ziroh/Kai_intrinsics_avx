#pragma once

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa_gemma3/gqa_softmax_qknorm.hpp"
#include "components/attention/gqa_gemma3/gqa_softmax_slw_qknorm.hpp"
#include "components/attention/gqa_gemma3/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gated_gelu/ffn_gated_gelu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace model {
    namespace gemma3_1b_it {

        class decoder
        {
            using value_type  = __bf16;
            using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

            using attention_variant =
                std::variant<component::gqa_softmax_slw_qknorm, component::gqa_softmax_qknorm>;

        public:
            static auto construct(
                const configs::model_config& model_config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                model::gemma3_1b_it::decoder_weights& weights,
                std::size_t layer_type) noexcept -> decoder;

            auto forward_parallel(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_next(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_next_opt1(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto resize_for_next_token_generation() -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;

            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit decoder(
                configs::model_config model_config,
                component::rms_norm initial_norm,
                component::rms_norm post_attn_norm,
                component::rms_norm pre_ffn_norm,
                component::rms_norm post_ffn_norm,
                attention_variant attention,
                component::ffn_gated_gelu ffn,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_model_config{ std::move(model_config) },
                  m_initial_norm{ std::move(initial_norm) },
                  m_post_attn_norm{ std::move(post_attn_norm) },
                  m_pre_ffn_norm{ std::move(pre_ffn_norm) },
                  m_post_ffn_norm{ std::move(post_ffn_norm) },
                  m_attention{ std::move(attention) },
                  m_ffn{ std::move(ffn) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            configs::model_config m_model_config;
            component::rms_norm m_initial_norm;
            component::rms_norm m_post_attn_norm;
            component::rms_norm m_pre_ffn_norm;
            component::rms_norm m_post_ffn_norm;
            attention_variant m_attention;
            component::ffn_gated_gelu m_ffn;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };

    } // namespace gemma3_1b_it
} // namespace model