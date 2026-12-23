#include "decoder.hpp"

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

        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            model::gemma3_1b_it::decoder_weights& weights,
            std::size_t layer_type) noexcept -> decoder
        {
            auto rms_block = component::rms_norm::construct(
                model_config,
                std::move(weights.layer_wts.input_rmsnorm));

            configs::rope_config rope;
            rope.rope_type = ropetype::default_type;

            if (layer_type == 0) { rope.base = 1000000.0F; }
            else
            {
                rope.base = 10000.0F;
            }

            auto wq = std::move(weights.layer_wts.attn.q);
            auto wk = std::move(weights.layer_wts.attn.k);
            auto wv = std::move(weights.layer_wts.attn.v);
            auto wo = std::move(weights.layer_wts.attn.o);
            auto qn = std::move(weights.layer_wts.attn.q_norm);
            auto kn = std::move(weights.layer_wts.attn.k_norm);

            auto gqa_weights =
                weights::gqa_weights_qknorm::construct(model_config, wq, wk, wv, qn, kn, wo);

            auto gqa_weights_ptr =
                std::make_unique<weights::gqa_weights_qknorm>(std::move(*gqa_weights));
            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            auto gqa_block =
                (layer_type % 2 == 0)
                    ? attention_variant{ component::gqa_softmax_qknorm::construct(
                          model_config,
                          rope,
                          std::move(gqa_buffer),
                          gqa_weights_ptr,
                          kv_cache_ptr) }
                    : attention_variant{ component::gqa_softmax_slw_qknorm::construct(
                          model_config,
                          rope,
                          std::move(gqa_buffer),
                          gqa_weights_ptr,
                          kv_cache_ptr,
                          model_config.window_size()) };

            auto w1 = std::move(weights.layer_wts.mlp.gate);
            auto w2 = std::move(weights.layer_wts.mlp.up);
            auto w3 = std::move(weights.layer_wts.mlp.down);

            auto pre_ffn_block = component::rms_norm::construct(
                model_config,
                std::move(weights.layer_wts.pre_ffn_rmsnorm));

            auto ffn_weights = weights::ffn_weights::construct(w1, w2, w3);
            auto ffn_weights_ptr =
                std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));

            auto ffn_block = component::ffn_gated_gelu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_weights_ptr);

            auto post_ffn_block = component::rms_norm::construct(
                model_config,
                std::move(weights.layer_wts.post_ffn_rmsnorm));

            auto post_rms_block = component::rms_norm::construct(
                model_config,
                std::move(weights.layer_wts.post_attn_rmsnorm));

            return decoder(
                model_config.clone(),
                std::move(rms_block),
                std::move(post_rms_block),
                std::move(pre_ffn_block),
                std::move(post_ffn_block),
                std::move(gqa_block),
                std::move(ffn_block),
                std::move(io_buffer));
        }

        auto decoder::forward_parallel(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            auto attn = std::visit(
                [&](auto& a)
                {
                    return a.forward_parallel(
                        m_io_buffer_shared->buffer2,
                        m_io_buffer_shared->buffer2,
                        batch);
                },
                m_attention);
            if (!attn) { return std::unexpected(attn.error()); }

            m_post_attn_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            m_pre_ffn_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            auto ffn = m_ffn.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);
            if (!ffn) { return std::unexpected(ffn.error()); }

            m_post_ffn_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);
            auto attn = std::visit(
                [&](auto& a)
                {
                    return a.forward_next_parallel(
                        m_io_buffer_shared->buffer2,
                        m_io_buffer_shared->buffer2,
                        batch);
                },
                m_attention);
            if (!attn) { return std::unexpected(attn.error()); }

            m_post_attn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer2[0]);

            kernel::accumulate(
                m_io_buffer_shared->buffer1[0].data(),
                m_io_buffer_shared->buffer2[0].data());

            m_pre_ffn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto ffn = m_ffn.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2);

            if (!ffn) { return std::unexpected(ffn.error()); }
            m_post_ffn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer2[0]);

            kernel::accumulate(
                m_io_buffer_shared->buffer1[0].data(),
                m_io_buffer_shared->buffer2[0].data());

            return {};
        }

        auto decoder::forward_next_opt1(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);
            auto attn = std::visit(
                [&](auto& a)
                {
                    return a.forward_next_parallel(
                        m_io_buffer_shared->buffer2,
                        m_io_buffer_shared->buffer2,
                        batch);
                },
                m_attention);
            if (!attn) { return std::unexpected(attn.error()); }

            m_post_attn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer2[0]);

            kernel::accumulate(
                m_io_buffer_shared->buffer1[0].data(),
                m_io_buffer_shared->buffer2[0].data());

            m_pre_ffn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto ffn = m_ffn.forward_next_parallel_optimized(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2);

            if (!ffn) { return std::unexpected(ffn.error()); }
            m_post_ffn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer2[0]);

            kernel::accumulate(
                m_io_buffer_shared->buffer1[0].data(),
                m_io_buffer_shared->buffer2[0].data());

            return {};
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            return std::visit(
                [&](auto& attn) -> std::expected<void, status::error>
                {
                    auto r = attn.resize_for_next_token_generation();
                    if (!r) { return std::unexpected(r.error()); }

                    auto f = m_ffn.resize_for_next_token_generation();
                    if (!f) { return std::unexpected(f.error()); }

                    return {};
                },
                m_attention);
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            return std::visit(
                [&](auto& attn) -> std::expected<void, status::error>
                {
                    auto r = attn.reset();
                    if (!r) { return std::unexpected(r.error()); }

                    auto f = m_ffn.reset();
                    if (!f) { return std::unexpected(f.error()); }

                    return {};
                },
                m_attention);
        }

        auto decoder::reset_kv_cache() -> std::expected<void, status::error>
        {
            return std::visit(
                [&](auto& attn) -> std::expected<void, status::error>
                {
                    auto r = attn.reset_kv_cache();
                    if (!r) { return std::unexpected(r.error()); }
                    return {};
                },
                m_attention);
        }

    } // namespace gemma3_1b_it
} // namespace model
