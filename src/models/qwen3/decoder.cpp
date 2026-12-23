#include "decoder.hpp"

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
#include "core/kernel/elementwise.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/bitmask.hpp"
#include "models/qwen3/decoder_weights.hpp"
#include "omp.h"
#include "optimizer/model_planner.hpp"
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace model {
    namespace qwen3 {
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            model::qwen3::decoder_weights& weights) noexcept -> decoder
        {
            auto rms_block = component::rms_norm::construct(
                model_config,
                std::move(weights.layer_wts.input_rmsnorm));

            /*GQA weight initialization*/
            auto wq_combined     = std::move(weights.layer_wts.attn.q);
            auto wk_combined     = std::move(weights.layer_wts.attn.k);
            auto wv_combined     = std::move(weights.layer_wts.attn.v);
            auto wo              = std::move(weights.layer_wts.attn.o);
            auto q_norm_combined = std::move(weights.layer_wts.attn.q_norm);
            auto k_norm_combined = std::move(weights.layer_wts.attn.k_norm);

            auto gqa_weights = qk_norm::weights::gqa_weights::construct(
                model_config,
                wq_combined,
                wk_combined,
                wv_combined,
                std::move(q_norm_combined),
                std::move(k_norm_combined),
                wo);
            auto gqa_weights_ptr =
                std::make_unique<qk_norm::weights::gqa_weights>(std::move(*gqa_weights));

            auto kv_cache = qk_norm::component::kv_cache::construct(model_config);
            auto kv_cache_ptr =
                std::make_unique<qk_norm::component::kv_cache>(std::move(*kv_cache));

            configs::rope_config rope;
            rope.rope_type = ropetype::default_type;
            rope.base      = model_config.rope_theta();
            auto gqa_block = qk_norm::component::gqa_softmax::construct(
                model_config,
                rope,
                std::move(gqa_buffer),
                gqa_weights_ptr,
                kv_cache_ptr);

            // Construct FFN Block
            auto w1 = std::move(weights.layer_wts.mlp.gate);
            auto w2 = std::move(weights.layer_wts.mlp.up);
            auto w3 = std::move(weights.layer_wts.mlp.down);

            auto ffn_weights     = weights::ffn_weights::construct(w1, w2, w3);
            auto ffn_weights_ptr = std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));
            auto ffn_block       = component::ffn_swiglu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_weights_ptr);

            auto post_rms_block = component::rms_norm::construct(
                model_config,
                std::move(weights.layer_wts.post_attn_rmsnorm));

            return decoder(
                model_config.clone(),
                std::move(rms_block),
                std::move(post_rms_block),
                std::move(gqa_block),
                std::move(ffn_block),
                std::move(io_buffer));
        }

        auto decoder::forward_batch(
            const utils::bitmask& padding_mask,
            configs::batch_config& batch) noexcept -> std::expected<void, status::error>
        {
            m_initial_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                padding_mask);

            auto gqa_result_state = m_attention.forward_parallel_batch(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                padding_mask,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_post_attn_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                padding_mask);

            auto ffn_result_state = m_ffn_swiglu.forward_batch_optimized(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                padding_mask);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);
            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);
            auto gqa_result_state = m_attention.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);
            kernel::accumulate(
                m_io_buffer_shared->buffer2[0].tile(0, 0).ith_row(0),
                m_io_buffer_shared->buffer1[0].tile(0, 0).ith_row(0));

            m_post_attn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0]);

            auto ffn_result_state = m_ffn_swiglu.forward_next_optimized(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1);

            kernel::accumulate(
                m_io_buffer_shared->buffer1[0].tile(0, 0).ith_row(0),
                m_io_buffer_shared->buffer2[0].tile(0, 0).ith_row(0));

            return {};
        }

        // KAI_OPT used to pick a plain-bf16 FFN here, but which FFN kernels run is
        // decided by KAI_OPT_L1 at weight-construction time (ffn_weights::construct
        // builds int8-only weights under it), so both routes are the same pass.
        auto decoder::forward_next_opt1(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            return forward_next(batch);
        }

        auto decoder::forward_next_batch(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_next_batch(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            auto gqa_result_state = m_attention.forward_next_parallel_batch(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid = static_cast<std::size_t>(omp_get_thread_num());
                if (tid < batch.total_requests())
                {
                    kernel::accumulate(
                        m_io_buffer_shared->buffer2[0].tile(0, 0).ith_row(tid),
                        m_io_buffer_shared->buffer1[0].tile(0, 0).ith_row(tid));
                }
            }

            m_post_attn_norm.forward_next_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);

            auto ffn_result_state = m_ffn_swiglu.forward_next_batch_optimized_single_region(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch.total_requests());

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid = static_cast<std::size_t>(omp_get_thread_num());
                if (tid < batch.total_requests())
                {
                    kernel::accumulate(
                        m_io_buffer_shared->buffer1[0].tile(0, 0).ith_row(tid),
                        m_io_buffer_shared->buffer2[0].tile(0, 0).ith_row(tid));
                }
            }

            return {};
        }

        auto decoder::resize_for_next_token_generation(std::size_t rows)
            -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_attention.resize_for_next_token_generation(rows),
                    m_ffn_swiglu.resize_for_next_token_generation(rows)))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_attention.reset(), m_ffn_swiglu.reset()))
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
    } // namespace qwen3
} // namespace model