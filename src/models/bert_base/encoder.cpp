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
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "encoder_weights.hpp"

#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace bert {

        auto encoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            const std::shared_ptr<buffer::layernorm_buffer>& ln_buffer,
            const std::shared_ptr<buffer::ffn_buffer>& ffn_buffer,
            const std::shared_ptr<buffer::gqa_buffer>& gqa_buffer,
            model::bert::encoder_weights& weights) noexcept -> encoder
        {

            auto& layer = weights.layer_wts;

            auto attn_weights = weights::gqa_weights::construct_with_o_bias(
                model_config,
                layer.attn.q,
                layer.attn.k,
                layer.attn.v,
                layer.attn.bias_q,
                layer.attn.bias_k,
                layer.attn.bias_v,
                layer.attn.o,
                layer.attn.bias_o);

            auto attn_weights_ptr =
                std::make_unique<weights::gqa_weights>(std::move(*attn_weights));

            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));
            auto attention    = component::gqa_softmax_no_causal_mask::construct(
                model_config,
                gqa_buffer,
                attn_weights_ptr,
                kv_cache_ptr);

            auto ln = component::layer_norm::construct(
                model_config,
                ln_buffer,
                std::move(layer.input_ln),
                std::move(layer.input_ln_bias));

            auto ffn_weights_res = weights::ffn_gelu_weights::construct(
                layer.mlp.intermediate,
                layer.mlp.output,
                layer.mlp.bias_intermediate,
                layer.mlp.bias_output);

            auto ffn_weights =
                std::make_unique<weights::ffn_gelu_weights>(std::move(*ffn_weights_res));

            auto ffn = component::ffn_gelu::construct(model_config, ffn_buffer, ffn_weights);

            auto post_ln = component::layer_norm::construct(
                model_config,
                ln_buffer,
                std::move(layer.post_ln),
                std::move(layer.post_ln_bias));

            return encoder(
                model_config.clone(),
                std::move(attention),
                std::move(ln),
                std::move(ffn),
                std::move(post_ln),
                std::move(io_buffer));
        }

        auto encoder::forward(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            auto attn_state = m_attention.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            if (!attn_state.has_value()) { return std::unexpected(attn_state.error()); }

            accumulate(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);

            m_layernorm.forward(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer2[0],
                batch.prompt_at(0).input_size());

            auto ffn_state = m_ffn.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer1[0], m_io_buffer_shared->buffer2[0]);

            m_post_layernorm.forward(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer1[0],
                batch.prompt_at(0).input_size());

            return {};
        }

        auto encoder::forward_parallel(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            auto attn_state = m_attention.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_layernorm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);

            auto ffn_state = m_ffn.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            accumulate(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer1);

            m_post_layernorm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer2,
                batch);

            return {};
        }

        auto encoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_attention.reset(), m_ffn.reset()))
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

    } // namespace bert
} // namespace model
