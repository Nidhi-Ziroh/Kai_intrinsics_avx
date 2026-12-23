#include "encoder.hpp"

#include "components/attention/gqa/gqa_whisper_enc.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gelu/ffn_gelu.hpp"
#include "components/ffn/gelu/weights.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "hf_weights.hpp"
#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace whisper {
        auto encoder::construct(
            configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::layernorm_buffer> ln_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            encoder_layer_weight en_weight) -> std::expected<encoder, status::error>
        {
            auto self_attn_layer_norm = component::layer_norm::construct(
                model_config,
                ln_buffer,
                std::move(en_weight.m_self_attn_layer_norm_weight.m_weight),
                std::move(en_weight.m_self_attn_layer_norm_weight.m_bias));

            // Passed k_bias as 0 in gqa_weights
            auto& attn_wt = en_weight.m_attn_weight;
            auto k_bias   = *basic::matrix<__bf16, row_major>::construct(
                1,
                attn_wt.m_k_proj_weight->cols());
            auto mha_storage = weights::gqa_weights::construct_with_o_bias(
                model_config,
                attn_wt.m_q_proj_weight.value(),
                attn_wt.m_k_proj_weight.value(),
                attn_wt.m_v_proj_weight.value(),
                attn_wt.m_q_proj_bias.value(),
                k_bias,
                attn_wt.m_v_proj_bias.value(),
                attn_wt.m_out_proj_weight.value(),
                attn_wt.m_out_proj_bias.value());

            if (!mha_storage) { return mha_storage.error().propagate(); }
            auto mha_unique_storage =
                std::make_unique<weights::gqa_weights>(std::move(mha_storage.value()));

            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            auto self_attn = component::gqa_softmax_whisper_enc::construct(
                model_config,
                std::move(gqa_buffer),
                mha_unique_storage,
                kv_cache_ptr);

            auto final_layer_norm = component::layer_norm::construct(
                model_config,
                std::move(ln_buffer),
                std::move(en_weight.m_final_layer_norm_weight.m_weight),
                std::move(en_weight.m_final_layer_norm_weight.m_bias));

            auto ffn_weights = weights::ffn_gelu_weights::construct(
                en_weight.m_ffn_weight[0].m_weight.value(),
                en_weight.m_ffn_weight[1].m_weight.value(),
                en_weight.m_ffn_weight[0].m_bias.value(),
                en_weight.m_ffn_weight[1].m_bias.value());
            auto ffn_weights_ptr =
                std::make_unique<weights::ffn_gelu_weights>(std::move(*ffn_weights));
            auto ffn_block = component::ffn_gelu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_weights_ptr);

            return encoder(
                std::move(io_buffer),
                std::move(self_attn_layer_norm),
                std::move(self_attn),
                std::move(final_layer_norm),
                std::move(ffn_block));
        }

        auto encoder::forward(configs::batch_config& batch) -> std::expected<void, status::error>
        {
            m_self_attn_layer_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            m_attn.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer2,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_final_layer_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);

            m_ffn_gelu.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer2);

            return {};
        }

        auto encoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_attn.reset(),
                    m_ffn_gelu.reset()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto encoder::reset_kv_cache() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_attn.reset_kv_cache()))
            {
                return first_error->propagate();
            }
            return {};
        }
    } // namespace whisper
} // namespace model
