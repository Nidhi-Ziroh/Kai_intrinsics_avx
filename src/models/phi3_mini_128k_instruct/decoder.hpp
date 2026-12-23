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
    namespace phi3_mini_128k_instruct {
        class decoder
        {
        public:
            static auto construct(
                const configs::model_config& model_config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_storage,
                phi3_mini_128k_instruct::block_layer_weights& wts)
                -> std::expected<decoder, status::error>;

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
                component::rms_norm rms,
                component::gqa_softmax mha,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                component::rms_norm post_atten_rms_norm,
                component::ffn_swiglu ffn) noexcept
                : m_rms_norm{ std::move(rms) },
                  m_io_buffer(std::move(io_buffer)),
                  m_mha{ std::move(mha) },
                  m_post_atten_rms_norm{ std::move(post_atten_rms_norm) },
                  m_ffn{ std::move(ffn) }
            {
            }

            component::rms_norm m_rms_norm;
            std::shared_ptr<buffer::io_buffer> m_io_buffer;
            component::gqa_softmax m_mha;
            component::rms_norm m_post_atten_rms_norm;
            component::ffn_swiglu m_ffn;
        };
    } // namespace phi3_mini_128k_instruct
} // namespace model