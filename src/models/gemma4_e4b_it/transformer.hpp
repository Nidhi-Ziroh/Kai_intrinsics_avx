#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/token_embedding.hpp"
#include "components/lm_head/lm_head.hpp"
#include "components/lm_head/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder.hpp"
#include "hf_weights.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <utility>
#include <vector>

namespace model {
    namespace gemma4_e4b_it {
        class transformer
        {
            using value_type = __bf16;

        public:
            /**
             * @param model_config  config for the SLIDING layers (dk 256). The full-layer
             *                      config (dk 512) is derived from it.
             * Requires the active partition to be model_gemma4_e4b_it (KAI_MODEL=google/gemma-4-E4B-it).
             */
            static auto construct(configs::model_config& model_config, gemma4_e4b_it::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            auto forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;
            auto forward_next(std::size_t token_id, configs::batch_config& batch) noexcept -> std::size_t;
            auto resize_for_next_token() -> void;
            auto is_eos(std::size_t token_id) -> bool;
            void reset();
            auto eos_token() const -> std::size_t;

        private:
            transformer(
                configs::model_config config,
                std::vector<gemma4_e4b_it::decoder> decoders,
                component::token_embed embedding,
                component::rms_norm final_norm,
                component::lm_head lm_head,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared,
                basic::matrix<__bf16, row_major> ple_embedding,
                basic::matrix<__bf16, row_major> ple_model_projection,
                std::vector<__bf16> ple_projection_norm)
                : m_config(std::move(config)),
                  m_embedding{ std::move(embedding) },
                  m_decoders{ std::move(decoders) },
                  m_final_norm{ std::move(final_norm) },
                  m_lm_head{ std::move(lm_head) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) },
                  m_ple_embedding{ std::move(ple_embedding) },
                  m_ple_model_projection{ std::move(ple_model_projection) },
                  m_ple_projection_norm{ std::move(ple_projection_norm) }
            {
            }

            // Main embedding for the current rows (already x50.5), gathered from buffer1.
            auto gather_rows(std::size_t num_tokens) const -> std::vector<__bf16>;
            auto ple_inputs_for(const std::vector<std::size_t>& tokens, std::size_t num_tokens) const
                -> std::vector<__bf16>;
            void scale_embedding();

            configs::model_config m_config;
            component::token_embed m_embedding;
            std::vector<gemma4_e4b_it::decoder> m_decoders;
            component::rms_norm m_final_norm;
            component::lm_head m_lm_head;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;

            basic::matrix<__bf16, row_major> m_ple_embedding;        // [262144, 10752]
            basic::matrix<__bf16, row_major> m_ple_model_projection; // [2560, 10752]
            std::vector<__bf16> m_ple_projection_norm;               // [256]

            std::size_t m_optimization{ 1 };
        };
    } // namespace gemma4_e4b_it
} // namespace model