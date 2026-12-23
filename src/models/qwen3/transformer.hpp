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
#include "core/utils/bitmask.hpp"
#include "core/utils/logger.hpp"
#include "decoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace model {
    namespace qwen3 {
        class transformer
        {
            using value_type = __bf16;

        public:
            struct prompt_token_result
            {
                std::size_t prompt_id;
                std::size_t token;
            };

            static auto
            construct(configs::model_config& model_config, model::qwen3::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            /** Single-prompt prefill. forward_batch covers this case too and is
             *  what the runtime drives; this stays for non-batched callers. */
            auto
            forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto forward_next(const std::size_t token_id, configs::batch_config& batch) noexcept
                -> std::size_t;

            /**
             * @brief Batched prefill over one padded token buffer.
             *
             * @p padded_tokens holds every request's prompt concatenated and
             * padded; @p padding_mask marks the real tokens. Returns one
             * (prompt_id, token) pair per request. Splits into chunks when the
             * packed length exceeds KAI_MAX_BATCHED_TOKENS.
             */
            auto forward_batch(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>;

            auto forward_batch_chunked(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch,
                std::size_t max_batched_tokens) noexcept -> std::vector<prompt_token_result>;

            auto forward_batch_group(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch,
                std::size_t first_prompt,
                std::size_t last_prompt,
                std::size_t base,
                std::size_t len) noexcept -> std::vector<prompt_token_result>;

            auto forward_prompt_split(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                const configs::prompt_metadata& prompt,
                std::size_t base,
                std::size_t plen,
                std::size_t max_batched_tokens) noexcept -> prompt_token_result;

            /** One fused decode step per request; a batch of one falls back to
             *  the GEMV decode pass. */
            auto forward_next_batch(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>;

            auto resize_for_next_token(std::size_t rows = 1) -> void;

            /** @brief checks if the end of token is reached */
            auto is_eos(const std::size_t token_id) -> bool;

            /** @brief Resets decoders for the next batch */
            void reset();

            auto get_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

            auto get_logits(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

            auto get_logits_chunked(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch,
                std::size_t max_batched_tokens) noexcept -> basic::matrix<float, row_major>;

            auto get_logits_group(
                const std::vector<std::size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch,
                std::size_t first_prompt,
                std::size_t last_prompt,
                std::size_t base,
                std::size_t len) noexcept -> basic::matrix<float, row_major>;

            auto get_next_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch,
                std::vector<float>& out) noexcept -> std::pair<std::size_t, std::size_t>;

            auto eos_token() const -> std::size_t { return *m_config.eos_ids().begin(); }

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
                -> std::size_t;

        private:
            /** Repetition-penalty history for every request in @p batch, in
             *  request order. */
            auto penalty_histories(configs::batch_config& batch)
                -> std::vector<std::span<const std::size_t>>;

            /** Runs one decode step for the request at @p index and returns its
             *  next token. Shared by forward_next and forward_next_batch. */
            auto decode_one(std::size_t token_id, configs::batch_config& batch, std::size_t index)
                -> std::size_t;

            transformer(
                configs::model_config config,
                std::vector<qwen3::decoder> decoders,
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
            std::size_t m_optimization{};
            float m_repeatition_penalty{ 1.0F };
            std::unordered_map<std::size_t, std::vector<std::size_t>> m_generated_tokens;
        };
    } // namespace qwen3
} // namespace model