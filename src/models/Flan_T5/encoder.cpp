#include "encoder.hpp"

#include "components/attention/gqa/gqa_softmax_Flan_encoder.hpp"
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
#include "encoder_weights.hpp"
#include "models/Flan_T5/hf_weights.hpp"
#include <expected>
#include <memory>
#include <optional>
#include <utility>

namespace model {
    namespace Flan_T5 {
        auto encoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            std::shared_ptr<buffer::relative_bias_encoding_buffer>
                relative_bias_encoding_buffer,
            model::Flan_T5_encoder::block_layer_weights& weights) noexcept -> encoder
        {
            model::Flan_T5::hf_weights hf{};
            auto rms_block =
                component::rms_norm::construct(model_config, std::move(weights.self_attn_norm));

            /*GQA weight initialization*/
            auto wq     = std::move(weights.self_attn.q);
            auto wk     = std::move(weights.self_attn.k);
            auto wv     = std::move(weights.self_attn.v);
            auto wo     = std::move(weights.self_attn.o);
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

            auto gqa_block = component::gqa_softmax_rpe::construct(
                model_config,
                std::move(gqa_buffer),
                std::move(relative_bias_encoding_buffer),
                gqa_weights_ptr,
                kv_cache_ptr);

            //  Construct FFN Block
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

            auto post_rms_block =
                component::rms_norm::construct(model_config, std::move(weights.dense_norm));

            return encoder(
                model_config.clone(),
                std::move(rms_block),
                std::move(post_rms_block),
                std::move(gqa_block),
                std::move(ffn_block),
                std::move(io_buffer));
        }

        auto encoder::forward_parallel(configs::batch_config& batch) noexcept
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

            auto ffn_result_state = m_ffn_gated_gelu.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);
            return {};
        }

        auto encoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_attention.resize_for_next_token_generation(),
                    m_ffn_gated_gelu.resize_for_next_token_generation()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto encoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error =
                    status::check_error(m_attention.reset(), m_ffn_gated_gelu.reset()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto encoder::reset_kv_cache() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_attention.reset_kv_cache()))
            {
                return first_error->propagate();
            }
            return {};
        }
    } // namespace Flan_T5
} // namespace model
