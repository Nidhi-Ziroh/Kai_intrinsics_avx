#include "transformer.hpp"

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
#include "core/utils/utils.hpp"
#include "decoder.hpp"
#include "decoder_weights.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace phi4_mini_instruct {
        auto transformer::construct(
            configs::model_config& model_config,
            phi4_mini_instruct::decoder_weights decoder_wts)
            -> std::expected<transformer, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (!io_buffer) { return io_buffer.error().propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto embedding_matrix = std::move(decoder_wts.embedding_weights);
            auto embedding_tiled  = tiled::row_row_major_numa_bf16::construct_from(
                embedding_matrix,
                embedding_matrix.rows(),
                embedding_matrix.cols());
            auto embedding_comp = component::token_embed::construct(
                std::move(*embedding_tiled));

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (!gqa_buffer) { return gqa_buffer.error().propagate(); }
            auto gqa_buffer_shared =
                std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_storage = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_storage)) { return err->propagate(); }
            auto ffn_storage_shared =
                std::make_shared<buffer::ffn_buffer>(std::move(*ffn_storage));

            std::vector<model::phi4_mini_instruct::decoder> decoders;
            decoders.reserve(model_config.num_blocks());

            {
                std::vector<std::vector<phi4_mini_instruct::decoder>> decoder_layers(
                    model_config.num_blocks());
#pragma omp parallel for schedule(static)
                for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
                {
                    decoder_layers.at(i).emplace_back(*decoder::construct(
                        model_config,
                        io_buffer_shared,
                        gqa_buffer_shared,
                        ffn_storage_shared,
                        decoder_wts.layer_wts.at(i).value()));
                }

                for (auto& layer : decoder_layers)
                {
                    decoders.insert(
                        decoders.end(),
                        std::make_move_iterator(layer.begin()),
                        std::make_move_iterator(layer.end()));
                }
            }

            auto final_norm =
                component::rms_norm::construct(model_config, decoder_wts.final_norm);
            auto final_norm_val = std::move(final_norm);

            auto lm_head_weight = weights::lm_head_weights::construct(decoder_wts.lm_head);
            auto lm_head_buffer = buffer::lm_head_buffer::construct(model_config);
            auto lm_head_phi4   = component::lm_head::construct(
                std::move(lm_head_weight.value()),
                std::move(lm_head_buffer.value()));
            if (!lm_head_phi4) { return lm_head_phi4.error().propagate(); }
            auto lm_head_comp = std::move(lm_head_phi4.value());

            auto t = transformer{ model_config.clone(),       io_buffer_shared,
                                  std::move(decoders),        std::move(final_norm_val),
                                  std::move(*embedding_comp), std::move(lm_head_comp) };

            auto opt = get_env_size("KAI_OPT", 0);
            if (status::has_error(opt)) { t.m_optimization = 1; }
            else
            {
                t.m_optimization = opt.value();
            }
            std::println("Optimization set to {}", t.m_optimization);

            return t;
        }

        /*auto transformer::forward(
            const std::vector<size_t>& tokens,
            configs::batch_config& batch) noexcept -> std::size_t
        {
            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);
            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_parallel(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            auto lm_result =
                m_lm_head.forward_parallel(m_io_buffer_shared->buffer1, tokens.size());
            return lm_result.value();
        }*/
        
        auto transformer::forward(
            const std::vector<size_t>& tokens,
            configs::batch_config& batch) noexcept -> std::size_t
        {
            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            utils::bitmask mask(tokens.size());
            for (std::size_t i = 0; i < tokens.size(); ++i) { mask.set(i); }

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_parallel_batch(mask, batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            auto lm_result =
                m_lm_head.forward_parallel(m_io_buffer_shared->buffer1, tokens.size());
            return lm_result.value();
        }

        auto transformer::forward_next(
            const size_t token_id,
            configs::batch_config& batch) noexcept -> std::size_t
        {
            auto embed_status = m_embedding.apply(token_id, m_io_buffer_shared->buffer1[0]);

            if (m_optimization == 1)
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next_optimised(batch);
                }
            }
            else
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next(batch);
                }
            }

            m_final_norm.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer1[0]);

            auto lm_result = m_lm_head.forward_next_parallel(m_io_buffer_shared->buffer1);

            return lm_result.value();
        }

        auto transformer::forward_batch(
            const std::vector<size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>
        {

            const std::size_t max_batched_tokens =
                *get_env_size("KAI_MAX_BATCHED_TOKENS", 2048);

            if (padded_tokens.size() > max_batched_tokens)
            {
                return forward_batch_chunked(
                    padded_tokens,
                    padding_mask,
                    batch,
                    max_batched_tokens);
            }
            auto embed_status =
                m_embedding.apply(padded_tokens, padding_mask, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_parallel_batch(padding_mask, batch);
            }

            m_final_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                padding_mask);

            auto lm_result = m_lm_head.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                padded_tokens.size(),
                batch);

            std::vector<prompt_token_result> results;
            results.reserve(batch.total_requests());
            for (std::size_t i = 0; i < batch.total_requests(); ++i)
            {
                auto& session              = batch.prompt_at(i);
                std::size_t response_token = lm_result[i];
                results.push_back({ session.prompt_id(), response_token });
            }
            return results;
        }

        auto transformer::forward_batch_chunked(
            const std::vector<size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch,
            std::size_t max_batched_tokens) noexcept -> std::vector<prompt_token_result>
        {
            const std::size_t num_prompts = batch.total_requests();

            std::vector<prompt_token_result> results;
            results.reserve(num_prompts);

            std::size_t p = 0;
            while (p < num_prompts)
            {
                const std::size_t group_first = p;
                // First prompt's offset is the base of this sub-batch's slice;
                // prompts are laid out contiguously so the group spans exactly
                // group_padded consecutive rows from here.
                const std::size_t base   = batch.prompt_at(p).start_index();
                std::size_t group_padded = 0;

                // Greedily pack whole prompts until the next would overflow the
                // chunk. The group_first guard forces at least one prompt in, so
                // a lone prompt larger than the limit still makes progress (and
                // is split below).
                while (p < num_prompts)
                {
                    auto& meta             = batch.prompt_at(p);
                    const std::size_t plen = meta.end_index() - meta.start_index() + 1;
                    if (p > group_first && group_padded + plen > max_batched_tokens) { break; }
                    group_padded += plen;
                    ++p;
                }

                if (group_padded > max_batched_tokens)
                {
                    // Only a lone prompt can exceed the limit (multi-prompt
                    // groups stop before overflowing); split it across chunks.
                    results.push_back(forward_prompt_split(
                        padded_tokens,
                        padding_mask,
                        batch.prompt_at(group_first),
                        base,
                        group_padded,
                        max_batched_tokens));
                }
                else
                {
                    auto group_results = forward_batch_group(
                        padded_tokens,
                        padding_mask,
                        batch,
                        group_first,
                        p,
                        base,
                        group_padded);
                    results.insert(results.end(), group_results.begin(), group_results.end());
                }
            }

            return results;
        }

        auto transformer::forward_batch_group(
            const std::vector<size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch,
            std::size_t first_prompt,
            std::size_t last_prompt,
            std::size_t base,
            std::size_t len) noexcept -> std::vector<prompt_token_result>
        {
            const std::vector<std::size_t> chunk_tokens(
                padded_tokens.begin() + static_cast<std::ptrdiff_t>(base),
                padded_tokens.begin() + static_cast<std::ptrdiff_t>(base + len));

            utils::bitmask chunk_mask(len);
            for (std::size_t i = 0; i < len; ++i)
            {
                if (padding_mask.test(base + i)) { chunk_mask.set(i); }
            }

            auto chunk_batch = configs::batch_config::construct();
            for (std::size_t i = first_prompt; i < last_prompt; ++i)
            {
                auto& meta = batch.prompt_at(i);
                // Position of this prompt within the sub-batch's stream; its
                // padded span is unchanged, only rebased to base.
                const std::size_t local_start = meta.start_index() - base;
                const std::size_t padded_size = meta.end_index() - meta.start_index() + 1;
                chunk_batch.add(
                    configs::prompt_metadata::construct(
                        meta.prompt_id(),
                        meta.input_size(),
                        meta.input_size() - 1,
                        local_start,
                        local_start + padded_size - 1,
                        meta.partition_id(), // global KV slot, not group position
                        meta.max_length()));
            }

            auto embed_status =
                m_embedding.apply(chunk_tokens, chunk_mask, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state =
                    decoder.forward_parallel_batch(chunk_mask, chunk_batch);
            }

            m_final_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                chunk_mask);

            auto lm_result =
                m_lm_head.forward_parallel_batch(m_io_buffer_shared->buffer1, len, chunk_batch);

            std::vector<prompt_token_result> results;
            results.reserve(chunk_batch.total_requests());
            for (std::size_t i = 0; i < chunk_batch.total_requests(); ++i)
            {
                results.push_back({ chunk_batch.prompt_at(i).prompt_id(), lm_result[i] });
            }
            return results;
        }

        auto transformer::forward_prompt_split(
            const std::vector<size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            const configs::prompt_metadata& prompt,
            std::size_t base,
            std::size_t plen,
            std::size_t max_batched_tokens) noexcept -> prompt_token_result
        {
            const std::size_t real_tokens = prompt.input_size();

            prompt_token_result result{ prompt.prompt_id(), 0 };

            for (std::size_t chunk_start = 0; chunk_start < plen;
                 chunk_start += max_batched_tokens)
            {
                const std::size_t chunk_end = std::min(chunk_start + max_batched_tokens, plen);
                const std::size_t chunk_padded = chunk_end - chunk_start;
                const bool is_last             = (chunk_end >= plen);

                // Real (non-pad) tokens of the prompt that fall in this chunk;
                // these are the query rows whose K/V join the cache this step.
                const std::size_t chunk_real =
                    (chunk_start < real_tokens) ? std::min(chunk_end, real_tokens) - chunk_start
                                                : 0;

                std::vector<std::size_t> chunk_tokens(
                    padded_tokens.begin() + static_cast<std::ptrdiff_t>(base + chunk_start),
                    padded_tokens.begin() + static_cast<std::ptrdiff_t>(base + chunk_end));

                utils::bitmask chunk_mask(chunk_padded);
                for (std::size_t i = 0; i < chunk_padded; ++i)
                {
                    if (padding_mask.test(base + chunk_start + i)) { chunk_mask.set(i); }
                }

                // One prompt, chunk-local indexing (start_index 0), but a global
                // KV slot (partition_id) and prefill_offset so the attention layer
                // appends this chunk's K/V and attends to [0, offset + input_size).
                // prefill_offset is prompt-local (chunk_start), independent of base.
                auto chunk_batch = configs::batch_config::construct();
                auto meta        = configs::prompt_metadata::construct(
                    prompt.prompt_id(),
                    chunk_real,
                    chunk_real > 0 ? chunk_real - 1 : 0,
                    0,
                    chunk_real > 0 ? chunk_real - 1 : 0,
                    prompt.partition_id(),
                    prompt.max_length());
                meta.set_prefill_offset(chunk_start);
                chunk_batch.add(meta);

                auto embed_status =
                    m_embedding.apply(chunk_tokens, chunk_mask, m_io_buffer_shared->buffer1);

                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state =
                        decoder.forward_parallel_batch(chunk_mask, chunk_batch);
                }

                if (is_last)
                {
                    m_final_norm.forward_parallel_batch(
                        m_io_buffer_shared->buffer1,
                        m_io_buffer_shared->buffer1,
                        chunk_mask);

                    auto lm_result = m_lm_head.forward_parallel_batch(
                        m_io_buffer_shared->buffer1,
                        chunk_padded,
                        chunk_batch);

                    result.token = lm_result[0];
                }
            }

            return result;
        }

        auto transformer::forward_next_batch(
            const std::vector<size_t>& tokens,
            configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>
        {
            std::vector<prompt_token_result> results;
            results.reserve(batch.total_requests());
            if (batch.total_requests() == 1)
            {
                auto next_token = forward_next(tokens[0], batch);
                auto& session   = batch.prompt_at(0);
                results.push_back({ session.prompt_id(), next_token });
                return results;
            }

            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1[0]);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_next_batch(batch);
            }

            m_final_norm.forward_next_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            auto lm_result =
                m_lm_head.forward_next_parallel_batch(m_io_buffer_shared->buffer1, batch);

            for (std::size_t i = 0; i < batch.total_requests(); ++i)
            {
                auto& session = batch.prompt_at(i);
                results.push_back({ session.prompt_id(), lm_result[i] });
                // results.push_back({ session.prompt_id(), 0 });
            }

            return results;
        }

        auto transformer::resize_for_next_token(std::size_t rows) -> void
        {
            if (auto first_error = status::check_and_parse_error(
                    m_io_buffer_shared->resize_for_next_token_generation(rows),
                    m_decoders[0].resize_for_next_token_generation(rows)))
            {
            }
        }

        void transformer::reset()
        {

            if (auto first_error =
                    status::check_error((*m_io_buffer_shared).reset(), m_decoders[0].reset()))
            {
                std::println("{}", first_error->message());
            }
            for (auto& decoder : m_decoders)
            {
                if (auto first_error = status::check_error(decoder.reset_kv_cache()))
                {
                    std::println("{}", first_error->message());
                }
            }

            std::println("Buffers reset!");
        }

        auto transformer::get_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {

            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_parallel(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            auto lm_head_logits =
                m_lm_head.get_logits(m_io_buffer_shared->buffer1, tokens.size());

            return lm_head_logits;
        }

        auto transformer::validate_input_size(const std::vector<std::size_t>& token_ids) const
            -> bool
        {
            auto buffer_sz = get_env_size("KAI_BUFFER_IN_SZ", 128);

            if (token_ids.size() > *buffer_sz)
            {
                LOG_ERROR("Prompt size {} exceeds limit {}", token_ids.size(), *buffer_sz);

                return false;
            }

            return true;
        }

        auto transformer::validate_kv_cache(
            std::size_t prompt_size,
            std::size_t requested_max_length) const -> std::size_t
        {
            auto kv_cache_sz = get_env_size("KAI_CACHE_KV_SZ", 2048);

            const auto total_tokens = prompt_size + requested_max_length;

            std::size_t effective_max_length = requested_max_length;

            if (total_tokens > *kv_cache_sz)
            {
                effective_max_length = *kv_cache_sz - prompt_size;

                LOG_WARN(
                    "Requested {} total tokens ({} prompt + {} generation), "
                    "limit is {}. Clamping generation to {}",
                    total_tokens,
                    prompt_size,
                    requested_max_length,
                    *kv_cache_sz,
                    effective_max_length);
            }

            return effective_max_length;
        }
        auto transformer::is_eos(const std::size_t token_id) -> bool
        {
            return m_config.eos_ids().contains(token_id);
        }
    } // namespace phi4_mini_instruct
} // namespace model
