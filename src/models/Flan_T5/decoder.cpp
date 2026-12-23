#include "decoder.hpp"

#include "components/attention/gqa/gqa_softmax_Flan_decoder.hpp"
#include "components/attention/gqa/gqa_softmax_no_causal_mask flan.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gated_gelu/ffn_gated_gelu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "models/Flan_T5/decoder_weights.hpp"
#include <cstdlib>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace Flan_T5 {
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            std::shared_ptr<buffer::relative_bias_encoding_buffer>
                relative_bias_encoding_buffer,
            model::Flan_T5_decoder::block_layer_weights& weights) noexcept -> decoder
        {

            auto rms_self_attn =
                component::rms_norm::construct(model_config, std::move(weights.self_attn_norm));

            auto rms_cross_attn = component::rms_norm::construct(
                model_config,
                std::move(weights.cross_attn_norm));

            auto rms_ffn =
                component::rms_norm::construct(model_config, std::move(weights.dense_norm));

            auto& attn_wt = weights.self_attn;
            auto k_bias   = *basic::matrix<__bf16, row_major>::construct(1, attn_wt.k.cols());

            auto wq     = std::move(weights.self_attn.q);
            auto wk     = std::move(weights.self_attn.k);
            auto wv     = std::move(weights.self_attn.v);
            auto wo     = std::move(weights.self_attn.o);
            auto q_bias = *basic::matrix<__bf16, row_major>::construct(wq.rows(), wq.cols());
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

            auto gqa_block = component::gqa_softmax_decoder::construct(
                model_config,
                std::move(gqa_buffer),
                std::move(relative_bias_encoding_buffer),
                gqa_weights_ptr,
                kv_cache_ptr);

            auto wq_cross = std::move(weights.cross_attn.q);
            auto wk_cross = std::move(weights.cross_attn.k);
            auto wv_cross = std::move(weights.cross_attn.v);
            auto wo_cross = std::move(weights.cross_attn.o);
            auto q_cross_bias =
                *basic::matrix<__bf16, row_major>::construct(wq_cross.rows(), wq_cross.cols());
            auto k_cross_bias =
                *basic::matrix<__bf16, row_major>::construct(1, wk_cross.cols());
            auto v_cross_bias =
                *basic::matrix<__bf16, row_major>::construct(wv_cross.rows(), wv_cross.cols());

            auto gqa_cross_weights = weights::gqa_weights::construct(
                model_config,
                wq_cross,
                wk_cross,
                wv_cross,
                q_cross_bias,
                k_cross_bias,
                v_cross_bias,
                wo_cross);
            auto gqa_cross_weights_ptr =
                std::make_unique<weights::gqa_weights>(std::move(*gqa_cross_weights));

            auto kv_cache_cross = component::kv_cache::construct(model_config);
            auto kv_cache_ptr_cross =
                std::make_unique<component::kv_cache>(std::move(*kv_cache_cross));

            auto gqa_buffer_cross = buffer::gqa_buffer::construct(model_config);
            auto gqa_buffer_cross_shared =
                std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer_cross));

            auto gqa_cross_block = component::gqa_flan::construct(
                model_config,
                std::move(gqa_buffer_cross_shared),
                gqa_cross_weights_ptr,
                kv_cache_ptr_cross);

            auto w1 = std::move(weights.dense.wi_0);
            auto w2 = std::move(weights.dense.wi_1);
            auto w3 = std::move(weights.dense.wo);

            auto ffn_weights = weights::ffn_weights::construct(w1, w2, w3);
            auto ffn_weights_ptr =
                std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));

            auto ffn_block = component::ffn_gated_gelu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_weights_ptr);

            return decoder(
                model_config.clone(),
                std::move(rms_self_attn),
                std::move(rms_cross_attn),
                std::move(rms_ffn),
                std::move(gqa_block),
                std::move(gqa_cross_block),
                std::move(ffn_block),
                std::move(io_buffer));
        }

        auto decoder::forward(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {

            m_rms_self_attn.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            m_attention.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_rms_cross_attn.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0]);

            m_cross_attention.forward_next_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            m_rms_ffn.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            m_ffn_gated_gelu.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto decoder::forward_next_opt1(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {

            m_rms_self_attn.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            m_attention.forward_next_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_rms_cross_attn.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0]);

            m_cross_attention.forward_next_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            m_rms_ffn.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            m_ffn_gated_gelu.forward_next_parallel_optimized(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto decoder::init_cross_attention(
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) -> std::expected<void, status::error>
        {
            return m_cross_attention.initialize_cross_attention(input_x, batch);
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_attention.resize_for_next_token_generation(),
                    m_ffn_gated_gelu.resize_for_next_token_generation()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error =
                    status::check_error(m_attention.reset(), m_ffn_gated_gelu.reset()))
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
    } // namespace Flan_T5
} // namespace model
