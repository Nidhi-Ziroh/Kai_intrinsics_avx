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
#include "optimizer/utils.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <iterator>
#include <memory>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace llama {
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
            construct(configs::model_config& model_config, model::llama::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            auto forward(const std::vector<size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto forward_next(const size_t token_id, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto forward_batch(
                const std::vector<size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>;

            // Chunked prefill for a batch whose padded stream exceeds
            // max_batched_tokens. The prompts of `batch` occupy contiguous,
            // ascending slices of `padded_tokens` (start_index..end_index); walk
            // them in order, greedily packing whole prompts into sub-batches of at
            // most max_batched_tokens padded rows. Each sub-batch runs one full
            // forward pass (forward_batch_group). A lone prompt larger than the
            // limit can't be packed and is instead split across chunks with
            // prefill_offset (forward_prompt_split). Output is identical to a single
            // pass, but peak attention work is bounded to one sub-batch/chunk.
            auto forward_batch_chunked(
                const std::vector<size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch,
                std::size_t max_batched_tokens) noexcept -> std::vector<prompt_token_result>;

            auto forward_batch_group(
                const std::vector<size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                configs::batch_config& batch,
                std::size_t first_prompt,
                std::size_t last_prompt,
                std::size_t base,
                std::size_t len) noexcept -> std::vector<prompt_token_result>;

            auto forward_prompt_split(
                const std::vector<size_t>& padded_tokens,
                const utils::bitmask& padding_mask,
                const configs::prompt_metadata& prompt,
                std::size_t base,
                std::size_t plen,
                std::size_t max_batched_tokens) noexcept -> prompt_token_result;

            auto forward_next_batch(
                const std::vector<size_t>& tokens,
                configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>;

            auto resize_for_next_token(std::size_t rows = 1)
            {
                if (auto first_error = status::check_and_parse_error(
                        m_io_buffer_shared->resize_for_next_token_generation(rows),
                        m_decoders[0].resize_for_next_token_generation(rows)))
                {
                }
            }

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

            auto eos_token() const -> std::size_t { return *m_config.eos_ids().begin(); }

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
                -> std::size_t;

        private:
            transformer(
                configs::model_config config,
                std::shared_ptr<buffer::io_buffer> io_buffer,
                std::vector<llama::decoder> decoders,
                component::rms_norm final_norm,
                component::token_embed embedding_comp,
                component::lm_head lm_head) noexcept
                : m_config(std::move(config)),
                  m_io_buffer_shared(std::move(io_buffer)),
                  m_embedding{ std::move(embedding_comp) },
                  m_decoders{ std::move(decoders) },
                  m_final_norm(std::move(final_norm)),
                  m_lm_head{ std::move(lm_head) }
            {
            }

            configs::model_config m_config;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            component::token_embed m_embedding;
            std::vector<llama::decoder> m_decoders;
            component::rms_norm m_final_norm;
            component::lm_head m_lm_head;
            bool m_inference_in_progress{};
            std::size_t m_optimization{};
        };
    } // namespace llama
} // namespace model
