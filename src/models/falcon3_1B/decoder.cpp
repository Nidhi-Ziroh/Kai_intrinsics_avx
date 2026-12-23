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
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            model::falcon3::decoder_weights& wts) noexcept -> decoder
        {
            // rms norm
            auto rms = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.input_rmsnorm));

            // gqa with softmax and activation
            configs::rope_config rope;
            rope.rope_type = ropetype::default_type;
            rope.base      = model_config.rope_theta();

            auto q      = std::move(wts.layer_wts.attn.q);
            auto k      = std::move(wts.layer_wts.attn.k);
            auto v      = std::move(wts.layer_wts.attn.v);
            auto o      = std::move(wts.layer_wts.attn.o);
            auto q_bias = *basic::matrix<__bf16, row_major>::construct(q.rows(), q.cols());
            auto k_bias = *basic::matrix<__bf16, row_major>::construct(k.rows(), k.cols());
            auto v_bias = *basic::matrix<__bf16, row_major>::construct(v.rows(), v.cols());

            auto gqa_weights = weights::gqa_weights::construct(
                model_config,
                q,
                k,
                v,
                q_bias,
                k_bias,
                v_bias,
                o);

            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            auto gqa_weights_ptr =
                std::make_unique<weights::gqa_weights>(std::move(*gqa_weights));
            auto gqa = component::gqa_softmax::construct(
                model_config,
                rope,
                std::move(gqa_buffer),
                gqa_weights_ptr,
                kv_cache_ptr);

            auto post_rms =
                component::rms_norm::construct(model_config, wts.layer_wts.post_attn_rmsnorm);

            // ffn
            auto w1 = std::move(wts.layer_wts.mlp.gate);
            auto w2 = std::move(wts.layer_wts.mlp.up);
            auto w3 = std::move(wts.layer_wts.mlp.down);

            auto ffn_wts     = weights::ffn_weights::construct(w1, w2, w3);
            auto ffn_wts_ptr = std::make_unique<weights::ffn_weights>(std::move(*ffn_wts));
            auto ffn_block   = component::ffn_swiglu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_wts_ptr);

            return decoder{ model_config.clone(), std::move(rms),       std::move(gqa),
                            std::move(ffn_block), std::move(io_buffer), std::move(post_rms) };
        }

        auto decoder::forward_parallel(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            auto gqa_result = m_gqa.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_post_atten_rms_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);

            auto ffn_result = m_swiglu.forward_batch_deprecated(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto gqa_result = m_gqa.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_post_atten_rms_norm.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0]);

            auto ffn_result =
                m_swiglu.forward_next(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer1);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_gqa.resize_for_next_token_generation(),
                    m_swiglu.resize_for_next_token_generation()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_gqa.reset(), m_swiglu.reset()))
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
    } // namespace falcon3
} // namespace model
