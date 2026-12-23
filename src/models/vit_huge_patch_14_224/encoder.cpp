#include "encoder.hpp"

#include "components/attention/gqa/gqa_softmax_no_causal_mask.hpp"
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
#include "core/matrices/matrix_utils.hpp"
#include "encoder_weights.hpp"
#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace vit_huge {
        auto encoder::construct(
            const configs::model_config& model_config,
            const std::shared_ptr<buffer::layernorm_buffer>& layernorm_buffer,
            std::shared_ptr<buffer::gqa_buffer>& mha_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            model::vit_huge::encoder_weights& wts) noexcept -> encoder
        {
            auto ln_before = component::layer_norm::construct(
                model_config,
                layernorm_buffer,
                std::move(wts.layer_wts.ln_before_weight),
                std::move(wts.layer_wts.ln_before_bias));

            auto& attn = wts.layer_wts.attn;

            auto mha_wts = weights::gqa_weights::construct_vit_huge_weights(
                model_config,
                attn.q,
                attn.k,
                attn.v,
                attn.q_bias,
                attn.k_bias,
                attn.v_bias,
                attn.o,
                attn.o_bias);

            auto mha_wts_ptr = std::make_unique<weights::gqa_weights>(std::move(*mha_wts));

            auto kv_cache = component::kv_cache::construct(model_config);

            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            auto mha = component::gqa_softmax_no_causal_mask::construct(
                model_config,
                mha_buffer,
                mha_wts_ptr,
                kv_cache_ptr);

            auto ln_after = component::layer_norm::construct(
                model_config,
                layernorm_buffer,
                std::move(wts.layer_wts.ln_after_weight),
                std::move(wts.layer_wts.ln_after_bias));

            auto& mlp = wts.layer_wts.mlp;

            auto ffn_wts = weights::ffn_gelu_weights::construct(
                mlp.up_proj,
                mlp.down_proj,
                mlp.up_bias,
                mlp.down_bias);

            auto ffn_wts_ptr = std::make_unique<weights::ffn_gelu_weights>(std::move(*ffn_wts));

            auto ffn_block = component::ffn_gelu::construct(
                model_config,
                std::move(ffn_buffer),
                ffn_wts_ptr);

            return encoder{ model_config.clone(), std::move(ln_before), std::move(mha),
                            std::move(ffn_block), std::move(io_buffer), std::move(ln_after) };
        }

        auto encoder::forward(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_ln_before.forward_parallel(m_io_buffer->buffer2, m_io_buffer->buffer1, batch);

            auto attn_result =
                m_gqa.forward_parallel(m_io_buffer->buffer2, m_io_buffer->buffer2, batch);

            accumulate(m_io_buffer->buffer2, m_io_buffer->buffer1);

            m_ln_after.forward_parallel(m_io_buffer->buffer1, m_io_buffer->buffer2, batch);

            auto mlp_result =
                m_gelu.forward_parallel(m_io_buffer->buffer1, m_io_buffer->buffer1, batch);

            accumulate(m_io_buffer->buffer1, m_io_buffer->buffer2);

            return {};
        }

        auto encoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_gqa.reset(), m_gelu.reset()))
            {
                return first_error->propagate();
            }
            return {};
        }
    } // namespace vit_huge
} // namespace model
