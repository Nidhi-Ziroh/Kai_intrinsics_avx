#pragma once

#include "components/attention/gqa/gqa_softcap_act.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gated_gelu/ffn_gated_gelu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "models/gemma2_2b_it/decoder_weights.hpp"

#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace gemma2_2b_it {
        class decoder
        {
            using value_type = __bf16;

        public:
            static auto construct(
                const configs::model_config& model_config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                model::gemma2_2b_it::decoder_weights& wts) noexcept -> decoder;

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
                component::rms_norm input_rms,
                component::rms_norm post_attn_rms,
                component::rms_norm pre_ffn_rms,
                component::rms_norm post_ffn_rms,
                component::gqa_softcap attention,
                component::ffn_gated_gelu ffn,
                std::shared_ptr<buffer::io_buffer> io_buffer)
                : m_config(std::move(model_config)),
                  m_input_rms(std::move(input_rms)),
                  m_post_attn_rms(std::move(post_attn_rms)),
                  m_pre_ffn_rms(std::move(pre_ffn_rms)),
                  m_post_ffn_rms(std::move(post_ffn_rms)),
                  m_attention(std::move(attention)),
                  m_ffn(std::move(ffn)),
                  m_io(std::move(io_buffer))
            {
            }

            configs::model_config m_config;

            component::rms_norm m_input_rms;
            component::rms_norm m_post_attn_rms;
            component::rms_norm m_pre_ffn_rms;
            component::rms_norm m_post_ffn_rms;

            component::gqa_softcap m_attention;
            component::ffn_gated_gelu m_ffn;

            std::shared_ptr<buffer::io_buffer> m_io;
        };
    } // namespace gemma2_2b_it
} // namespace model