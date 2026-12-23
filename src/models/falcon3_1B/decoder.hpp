#pragma once

#include "components/attention/gqa/gqa_softmax_act.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/swiglu/ffn_swiglu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"

#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace falcon3 {
        class decoder
        {
        public:
            static auto construct(
                const configs::model_config& model_config,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                model::falcon3::decoder_weights& wts) noexcept -> decoder;

            auto forward_parallel(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto forward_next(configs::batch_config& batch) noexcept
                -> std::expected<void, status::error>;

            auto resize_for_next_token_generation() -> std::expected<void, status::error>;

            auto reset() -> std::expected<void, status::error>;

            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit decoder(
                configs::model_config model_config,
                component::rms_norm rms_norm,
                component::gqa_softmax gqa,
                component::ffn_swiglu swiglu,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared,
                component::rms_norm post_atten_rms_norm) noexcept
                : m_config{ std::move(model_config) },
                  m_rms_norm{ std::move(rms_norm) },
                  m_gqa{ std::move(gqa) },
                  m_swiglu{ std::move(swiglu) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) },
                  m_post_atten_rms_norm{ std::move(post_atten_rms_norm) }
            {
            }
            configs::model_config m_config;
            component::rms_norm m_rms_norm;
            component::gqa_softmax m_gqa;
            component::ffn_swiglu m_swiglu;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            component::rms_norm m_post_atten_rms_norm;
        };
    } // namespace falcon3
} // namespace model