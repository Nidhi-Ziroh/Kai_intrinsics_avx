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
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "decoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/utils.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <iterator>
#include <memory>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace qwen {
        class transformer_r_penalty
        {
            using value_type = __bf16;

        public:
            static auto
            construct(configs::model_config& model_config, model::qwen::hf_weights hf_wts)
                -> std::expected<transformer_r_penalty, status::error>;

            auto forward(const std::vector<size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto forward_next(const size_t token_id, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto resize_for_next_token() -> void;

            /**
             * @brief checks if the end of end of token is reached
             */
            auto is_eos(const std::size_t token_id) -> bool
            {
                return m_config.eos_ids().contains(token_id);
            }

            /**
             * @brief Resets decoder for next batch
             */
            void reset();

            auto get_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

            auto eos_token() const -> std::size_t { return *m_config.eos_ids().begin(); }

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
                -> std::size_t;

        private:
            transformer_r_penalty(
                configs::model_config config,
                std::vector<qwen::decoder> decoders,
                component::token_embed embedding,
                component::rms_norm final_norm,
                component::lm_head lm_head,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_config(std::move(config)),
                  m_embedding{ std::move(embedding) },
                  m_decoders{ std::move(decoders) },
                  m_final_norm{ std::move(final_norm) },
                  m_lm_head{ std::move(lm_head) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            configs::model_config m_config;
            component::token_embed m_embedding;
            std::vector<decoder> m_decoders;
            component::rms_norm m_final_norm;
            component::lm_head m_lm_head;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            std::vector<std::size_t> m_generated_tokens;
            float m_repeatition_penalty;
            std::size_t m_optimization;
        };
    } // namespace qwen
} // namespace model