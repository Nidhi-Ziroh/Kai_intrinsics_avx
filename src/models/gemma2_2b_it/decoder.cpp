#include "decoder.hpp"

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
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            model::gemma2_2b_it::decoder_weights& wts) noexcept -> decoder
        {
            auto input_rms = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.input_rmsnorm));
            auto post_attn_rms = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.post_attn_rmsnorm));
            auto pre_ffn_rms = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.pre_ffn_rmsnorm));
            auto post_ffn_rms = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.post_ffn_rmsnorm));

            auto wq     = std::move(wts.layer_wts.attn.q);
            auto wk     = std::move(wts.layer_wts.attn.k);
            auto wv     = std::move(wts.layer_wts.attn.v);
            auto wo     = std::move(wts.layer_wts.attn.o);
            auto q_bias = *basic::matrix<__bf16, row_major>::construct(wq.rows(), wq.cols());
            auto k_bias = *basic::matrix<__bf16, row_major>::construct(wk.rows(), wk.cols());
            auto v_bias = *basic::matrix<__bf16, row_major>::construct(wv.rows(), wv.cols());

            auto gqa_weights = weights::gqa_weights::construct(
                model_config,
                wq,
                wk,
                wv,
                q_bias,
                k_bias,
                v_bias,
                wo);
            auto gqa_weights_ptr =
                std::make_unique<weights::gqa_weights>(std::move(*gqa_weights));

            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            configs::rope_config rope;
            rope.rope_type = ropetype::default_type;
            rope.base      = 10000.0F;

            auto gqa_block = component::gqa_softcap::construct(
                model_config,
                rope,
                std::move(gqa_buffer),
                gqa_weights_ptr,
                kv_cache_ptr);

            auto w1 = std::move(wts.layer_wts.mlp.gate);
            auto w2 = std::move(wts.layer_wts.mlp.up);
            auto w3 = std::move(wts.layer_wts.mlp.down);

            auto ffn_weights = weights::ffn_weights::construct(w1, w2, w3);
            auto ffn_weights_ptr =
                std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));

            auto ffn_block = component::ffn_gated_gelu ::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_weights_ptr);

            return decoder(
                model_config.clone(),
                std::move(input_rms),
                std::move(post_attn_rms),
                std::move(pre_ffn_rms),
                std::move(post_ffn_rms),
                std::move(gqa_block),
                std::move(ffn_block),
                std::move(io_buffer));
        }

        auto decoder::forward_parallel(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_input_rms.forward_parallel(m_io->buffer2, m_io->buffer1, batch);

            auto attn_state = m_attention.forward_parallel(m_io->buffer2, m_io->buffer2, batch);

            m_post_attn_rms.forward_parallel(m_io->buffer2, m_io->buffer2, batch);

            accumulate(m_io->buffer2, m_io->buffer1);

            m_pre_ffn_rms.forward_parallel(m_io->buffer1, m_io->buffer2, batch);

            auto ffn_state = m_ffn.forward_parallel(m_io->buffer1, m_io->buffer1, batch);

            m_post_ffn_rms.forward_parallel(m_io->buffer1, m_io->buffer1, batch);

            accumulate(m_io->buffer1, m_io->buffer2);

            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>

        {
            m_input_rms.forward_next_parallel(m_io->buffer2[0], m_io->buffer1[0]);

            auto attn_state =
                m_attention.forward_next_parallel(m_io->buffer2, m_io->buffer2, batch);

            m_post_attn_rms.forward_next_parallel(m_io->buffer2[0], m_io->buffer2[0]);

            accumulate(m_io->buffer2, m_io->buffer1);

            m_pre_ffn_rms.forward_next_parallel(m_io->buffer1[0], m_io->buffer2[0]);

            auto ffn_state = m_ffn.forward_next_parallel(m_io->buffer1, m_io->buffer1);

            m_post_ffn_rms.forward_next_parallel(m_io->buffer1[0], m_io->buffer1[0]);

            accumulate(m_io->buffer1, m_io->buffer2);

            return {};
        }
        auto decoder::forward_next_opt1(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>

        {
            m_input_rms.forward_next_parallel(m_io->buffer2[0], m_io->buffer1[0]);

            auto attn_state =
                m_attention.forward_next_parallel(m_io->buffer2, m_io->buffer2, batch);

            m_post_attn_rms.forward_next_parallel(m_io->buffer2[0], m_io->buffer2[0]);

            accumulate(m_io->buffer2, m_io->buffer1);

            m_pre_ffn_rms.forward_next_parallel(m_io->buffer1[0], m_io->buffer2[0]);

            auto ffn_state =
                m_ffn.forward_next_parallel_optimized(m_io->buffer1, m_io->buffer1);

            m_post_ffn_rms.forward_next_parallel(m_io->buffer1[0], m_io->buffer1[0]);

            accumulate(m_io->buffer1, m_io->buffer2);

            return {};
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_attention.resize_for_next_token_generation(),
                    m_ffn.resize_for_next_token_generation()))
            {
                return first_error->propagate();
            }
            return {};
        }
        auto decoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_attention.reset(), m_ffn.reset()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset_kv_cache() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_attention.reset_kv_cache()))
            {
                return first_error->propagate();
            }
            return {};
        }
    } // namespace gemma2_2b_it
} // namespace model
