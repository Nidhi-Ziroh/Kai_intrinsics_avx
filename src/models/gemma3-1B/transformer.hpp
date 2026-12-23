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
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "decoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <cmath>
#include <cstddef>
#include <expected>
#include <iterator>
#include <memory>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace gemma3_1b_it {
        class transformer
        {
            using value_type = __bf16;

        public:
            static auto
            construct(configs::model_config& model_config, gemma3_1b_it::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            auto
            forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;
            auto forward_next(const size_t token_id, configs::batch_config& batch) noexcept
                -> std::size_t;
            auto resize_for_next_token() -> void;

            /**
             * @brief checks if the end of end of token is reached
             */
            auto is_eos(const std::size_t token_id) -> bool;

            /**
             * @brief Resets decoder for next batch
             */
            void reset();

            auto get_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

            auto eos_token() const -> std::size_t;

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
                -> std::size_t;

        private:
            transformer(
                configs::model_config config,
                std::vector<gemma3_1b_it::decoder> decoders,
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
            std::vector<gemma3_1b_it::decoder> m_decoders;
            component::rms_norm m_final_norm;
            component::lm_head m_lm_head;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            std::size_t m_optimization;
        };
    } // namespace gemma3_1b_it
} // namespace model
