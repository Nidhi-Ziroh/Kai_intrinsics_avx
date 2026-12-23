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
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/bitmask.hpp"
#include "decoder_weights.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <omp.h>
#include <utility>

namespace model {
    namespace phi4_mini_instruct {
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_storage,
            phi4_mini_instruct::block_layer_weights& wts)
            -> std::expected<decoder, status::error>
        {
            auto rms = component::rms_norm::construct(model_config, wts.input_layernorm);

            auto wq     = std::move(wts.attention_wts.q_wts);
            auto wk     = std::move(wts.attention_wts.k_wts);
            auto wv     = std::move(wts.attention_wts.v_wts);
            auto wo     = std::move(wts.attention_wts.wo);
            auto q_bias = *basic::matrix<__bf16, row_major>::construct(wq.rows(), wq.cols());
            auto k_bias = *basic::matrix<__bf16, row_major>::construct(wk.rows(), wk.cols());
            auto v_bias = *basic::matrix<__bf16, row_major>::construct(wv.rows(), wv.cols());

            auto gqa_storage = weights::gqa_weights::construct(
                model_config,
                wq,
                wk,
                wv,
                q_bias,
                k_bias,
                v_bias,
                wo);

            if (!gqa_storage) { return gqa_storage.error().propagate(); }
            auto gqa_unique_storage =
                std::make_unique<weights::gqa_weights>(std::move(gqa_storage.value()));

            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            configs::rope_config phi4_rope_config;
            phi4_rope_config.base                             = 10000;
            phi4_rope_config.original_max_position_embeddings = 4096;
            phi4_rope_config.max_position_embeddings          = 131072;
            phi4_rope_config.rope_type                        = ropetype::p_init_phi4_longrope;
            phi4_rope_config.long_factor                      = {
                1,           1.118320672, 1.250641126, 1.398617824, 1.564103225, 1.74916897,
                1.956131817, 2.187582649, 2.446418898, 2.735880826, 3.059592084, 3.421605075,
                3.826451687, 4.279200023, 4.785517845, 5.351743533, 5.984965424, 6.693110555,
                7.485043894, 8.370679318, 9.36110372,  10.4687158,  11.70738129, 13.09260651,
                14.64173252, 16.37415215, 18.31155283, 20.47818807, 22.90118105, 25.61086418,
                28.64115884, 32.03,       32.1,        32.13,       32.23,       32.6,
                32.61,       32.64,       32.66,       32.7,        32.71,       32.93,
                32.97,       33.28,       33.49,       33.5,        44.16,       47.77
            };
            phi4_rope_config.short_factor = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                              1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                              1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                              1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                              1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

            auto gqa = component::gqa_softmax::construct(
                model_config,
                phi4_rope_config,
                std::move(gqa_buffer),
                gqa_unique_storage,
                kv_cache_ptr);

            auto post_rms =
                component::rms_norm::construct(model_config, wts.post_attention_layernorm);

            auto ffn_weight = weights::ffn_weights::construct(
                wts.linear_wts.w1,
                wts.linear_wts.w2,
                wts.linear_wts.w3);
            auto ffn_weight_ptr =
                std::make_unique<weights::ffn_weights>(std::move(*ffn_weight));
            auto ffn = component::ffn_swiglu::construct(
                model_config,
                std::move(ffn_storage),
                ffn_weight_ptr);

            return decoder{ model_config.clone(), std::move(rms), std::move(post_rms),
                            std::move(gqa),       std::move(ffn), std::move(io_buffer) };
        }

        auto decoder::forward_parallel(configs::batch_config& batch) noexcept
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

        auto decoder::forward_parallel_batch(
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

        auto decoder::forward_next_optimised(configs::batch_config& batch) noexcept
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
    } // namespace phi4_mini_instruct
} // namespace model
