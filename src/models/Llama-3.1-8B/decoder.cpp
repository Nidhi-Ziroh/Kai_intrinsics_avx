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
#include "core/kernel/elementwise.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/bitmask.hpp"
#include "decoder_weights.hpp"
#include "omp.h"
#include <cstddef>
#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace llama {
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            model::llama::decoder_weights& wts) noexcept -> decoder
        {
            auto rms_block = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.input_rmsnorm));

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
            rope.rope_type = ropetype::llama3;
            rope.base      = model_config.rope_theta();
            auto gqa_block = component::gqa_softmax::construct(
                model_config,
                rope,
                std::move(gqa_buffer),
                gqa_weights_ptr,
                kv_cache_ptr);

            auto post_rms_block = component::rms_norm::construct(
                model_config,
                std::move(wts.layer_wts.post_attn_rmsnorm));

            auto w1 = std::move(wts.layer_wts.mlp.gate);
            auto w2 = std::move(wts.layer_wts.mlp.up);
            auto w3 = std::move(wts.layer_wts.mlp.down);

            auto ffn_weights = weights::ffn_weights::construct(w1, w2, w3);

            auto ffn_weights_ptr =
                std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));

            auto ffn_block = component::ffn_swiglu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_weights_ptr);
            return decoder(
                model_config.clone(),
                std::move(rms_block),
                std::move(post_rms_block),
                std::move(gqa_block),
                std::move(ffn_block),
                std::move(io_buffer));
        }

        auto decoder::forward_deprecated(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);
            auto gqa_result_state = m_attention.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_post_attn_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);

            auto ffn_result_state = m_ffn_swiglu.forward_parallel_optimized(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);
            return {};
        }

        auto decoder::forward_next_deprecated(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {

            m_initial_norm.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto gqa_result_state = m_attention.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);
            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_post_attn_norm.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0]);

            auto ffn_result_state = m_ffn_swiglu.forward_next(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto
        decoder::forward_batch(const utils::bitmask& padding_mask, configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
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

            auto gqa_result_state = m_attention.forward_next_parallel_batch(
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

#pragma omp parallel num_threads(96)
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
#pragma omp parallel num_threads(96)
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
            if (auto first_error =
                    status::check_error(m_attention.reset(), m_ffn_swiglu.reset()))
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
    } // namespace llama
} // namespace model
