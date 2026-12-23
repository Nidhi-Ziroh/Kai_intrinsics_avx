#pragma once

#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/attention/gqa_gemma4/gqa_gemma4.hpp"
#include "components/attention/gqa_gemma4/weights.hpp"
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
#include <vector>

namespace model {
    namespace gemma4_e4b_it {

        /**
         * One Gemma 4 decoder layer:
         *   x += post_attn_norm(attn(input_norm(x)))
         *   x += post_ffn_norm(ffn(pre_ffn_norm(x)))
         *   x += post_ple_norm(ple_proj(gelu_tanh(ple_gate(x)) * ple_i))    <- new
         *   x *= layer_scalar                                                <- new
         */
        class decoder
        {
            using value_type = __bf16;

        public:
            /**
             * @param layer_config  model config for THIS layer (dk 256 sliding / 512 full)
             * @param layer_index   0..41; selects window, RoPE base and the PLE slice
             * @param shared_kv     nullptr: own a KV cache. Otherwise: read that cache and
             *                      skip the K/V projection (layers 24..41).
             */
            static auto construct(
                const configs::model_config& layer_config,
                std::size_t layer_index,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
                std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
                model::gemma4_e4b_it::decoder_weights& weights,
                std::shared_ptr<qk_norm::component::kv_cache> shared_kv) noexcept -> decoder;

            // ple_inputs: flat [S, 42*256] from compute_ple_inputs (prefill)
            auto forward_parallel(configs::batch_config& batch, const std::vector<__bf16>& ple_inputs) noexcept
                -> std::expected<void, status::error>;

            // ple_inputs: flat [1, 42*256] for the token being decoded
            auto forward_next(configs::batch_config& batch, const std::vector<__bf16>& ple_inputs) noexcept
                -> std::expected<void, status::error>;

            auto forward_next_opt1(configs::batch_config& batch, const std::vector<__bf16>& ple_inputs) noexcept
                -> std::expected<void, status::error>;

            auto resize_for_next_token_generation() -> std::expected<void, status::error>;
            auto reset() -> std::expected<void, status::error>;
            auto reset_kv_cache() -> std::expected<void, status::error>;

            auto kv_cache() const noexcept -> std::shared_ptr<qk_norm::component::kv_cache>
            {
                return m_attention.kv_cache();
            }

        private:
            explicit decoder(
                configs::model_config model_config,
                std::size_t layer_index,
                component::rms_norm initial_norm,
                component::rms_norm post_attn_norm,
                component::rms_norm pre_ffn_norm,
                component::rms_norm post_ffn_norm,
                component::gqa_gemma4 attention,
                component::ffn_gated_gelu ffn,
                model::gemma4_e4b_it::ple_weights ple,
                float layer_scalar,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_model_config{ std::move(model_config) },
                  m_layer_index{ layer_index },
                  m_initial_norm{ std::move(initial_norm) },
                  m_post_attn_norm{ std::move(post_attn_norm) },
                  m_pre_ffn_norm{ std::move(pre_ffn_norm) },
                  m_post_ffn_norm{ std::move(post_ffn_norm) },
                  m_attention{ std::move(attention) },
                  m_ffn{ std::move(ffn) },
                  m_ple{ std::move(ple) },
                  m_layer_scalar{ layer_scalar },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            // PLE block + layer_scalar on one row of the residual stream, in place.
            void ple_and_scale_row(
                tiled::row_row_major_numa_bf16& x,
                std::size_t row,
                const __bf16* ple_slice) const noexcept;

            void ple_and_scale_prefill(std::size_t num_tokens, const std::vector<__bf16>& ple_inputs) noexcept;

            configs::model_config m_model_config;
            std::size_t m_layer_index;
            component::rms_norm m_initial_norm;
            component::rms_norm m_post_attn_norm;
            component::rms_norm m_pre_ffn_norm;
            component::rms_norm m_post_ffn_norm;
            component::gqa_gemma4 m_attention;
            component::ffn_gated_gelu m_ffn;
            model::gemma4_e4b_it::ple_weights m_ple;
            float m_layer_scalar;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };

    } // namespace gemma4_e4b_it
} // namespace model