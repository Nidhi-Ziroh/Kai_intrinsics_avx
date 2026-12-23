#include "decoder.hpp"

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
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weight.hpp"
#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace smollm {
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            const std::shared_ptr<buffer::ffn_buffer>& ffn_buffer,
            layer& wts) noexcept -> std::expected<decoder, status::error>
        {
            auto rms      = component::rms_norm::construct(model_config, wts.input_ln);
            auto post_rms = component::rms_norm::construct(model_config, wts.post_attn_ln);

            auto w1      = std::move(wts.mlp.gate_proj.value());
            auto w2      = std::move(wts.mlp.up_proj.value());
            auto w3      = std::move(wts.mlp.down_proj.value());
            auto ffn_str = weights::ffn_weights::construct(w1, w2, w3);
            auto ffn_ptr = std::make_unique<weights::ffn_weights>(std::move(*ffn_str));

            auto swig = component::ffn_swiglu::construct(model_config, ffn_buffer, ffn_ptr);

            configs::rope_config cfg;
            cfg.rope_type = ropetype::default_type;
            cfg.base      = 10000.0F;

            auto gqa_weights = weights::gqa_weights::construct(
                model_config,
                wts.self_attn.q.value(),
                wts.self_attn.k.value(),
                wts.self_attn.v.value(),
                wts.self_attn.o.value());
            if (!gqa_weights) { return gqa_weights.error().propagate(); }
            auto gqa_weights_ptr =
                std::make_unique<weights::gqa_weights>(std::move(*gqa_weights));
            auto kv_cache = component::kv_cache::construct(model_config);
            auto kv_ptr   = std::make_unique<component::kv_cache>(std::move(*kv_cache));
            auto gqa      = component::gqa_softmax::construct(
                model_config,
                cfg,
                std::move(gqa_buffer),
                gqa_weights_ptr,
                kv_ptr);

            return decoder{ std::move(rms),
                            std::move(gqa),
                            std::move(post_rms),
                            std::move(swig),
                            std::move(io_buffer) };
        }

        auto decoder::forward_parallel(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);
            auto gqa_result_state = m_gqa.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);
            if (!gqa_result_state) { return gqa_result_state.error().propagate(); }
            accumulate(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);
            post_rms_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);
            auto ffn_result_state = ffn_swiglu.forward_batch_deprecated(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);
            accumulate(m_io_buffer_shared->buffer1[0], m_io_buffer_shared->buffer2[0]);

            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);
            auto gqa_result_state = m_gqa.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);
            accumulate(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);
            post_rms_norm.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0]);
            auto ffn_result_state = ffn_swiglu.forward_next(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1);
            accumulate(m_io_buffer_shared->buffer1[0], m_io_buffer_shared->buffer2[0]);

            return {};
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_gqa.resize_for_next_token_generation(),
                    ffn_swiglu.resize_for_next_token_generation()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_gqa.reset(), ffn_swiglu.reset()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset_kv_cache() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_gqa.reset_kv_cache()))
            {
                return first_error->propagate();
            }
            return {};
        }
    } // namespace smollm
} // namespace model
