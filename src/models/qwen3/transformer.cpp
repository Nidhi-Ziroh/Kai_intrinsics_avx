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
#include "decoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/utils.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <iterator>
#include <memory>
#include <print>
#include <span>
#include <utility>
#include <vector>

namespace model {
    namespace qwen3 {
        auto
        transformer::construct(configs::model_config& model_config, model::qwen3::hf_weights hf_wts)
            -> std::expected<transformer, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (auto err = status::check_error(io_buffer)) { return err->propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto embedding_matrix = std::move(hf_wts.token_embedding.value());
            auto embedding_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                embedding_matrix,
                embedding_matrix.rows(),
                embedding_matrix.cols());
            auto embedding_block = component::token_embed::construct(std::move(*embedding_tiled_));

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (auto err = status::check_error(gqa_buffer)) { return err->propagate(); }
            auto gqa_buffer_shared = std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_buffer_shared = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            std::vector<qwen3::decoder> decoders;
            decoders.reserve(model_config.num_blocks());

            { // Load all decoders parallely
                std::vector<std::vector<qwen3::decoder>> decoder_layers(model_config.num_blocks());

#pragma omp parallel for schedule(static)
                for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
                {
                    decoder_layers.at(i).emplace_back(
                        decoder::construct(
                            model_config,
                            io_buffer_shared,
                            gqa_buffer_shared,
                            ffn_buffer_shared,
                            hf_wts.decoders.at(i).value()));
                }

                for (auto& layer : decoder_layers)
                {
                    decoders.insert(
                        decoders.end(),
                        std::make_move_iterator(layer.begin()),
                        std::make_move_iterator(layer.end()));
                }
            }

            auto final_rms_block = component::rms_norm::construct(
                model_config,
                std::move(hf_wts.final_rmsnorm.value()));

            auto lm_buffer = buffer::lm_head_buffer::construct(model_config);
            if (auto err = status::check_error(lm_buffer)) { return err->propagate(); }
            auto lm_wts = weights::lm_head_weights::construct(hf_wts.lm_head.value());
            auto lmhead_block =
                component::lm_head::construct(std::move(lm_wts.value()), std::move(*lm_buffer));

            auto t = transformer(
                model_config.clone(),
                std::move(decoders),
                std::move(*embedding_block),
                std::move(final_rms_block),
                std::move(*lmhead_block),
                io_buffer_shared);

            // get_env_size reports an error for an unset variable rather than
            // returning default_value, so the default is applied here.
            t.m_optimization = get_env_size("KAI_OPT", 1).value_or(1);
            std::println("Optimization set to {}", t.m_optimization);

            t.m_repeatition_penalty =
                get_env_size_float("KAI_REPEATITION_PENALTY", 1.0F).value_or(1.0F);
            if (t.m_repeatition_penalty != 1.0F)
            {
                std::println("[INFO] Repetition penalty active: {}", t.m_repeatition_penalty);
            }

            return t;
        }

        namespace {
            // A lone prompt is just a batch of one with nothing padded out.
            auto full_mask(std::size_t len) -> utils::bitmask
            {
                utils::bitmask mask(len);
                for (std::size_t i = 0; i < len; ++i) { mask.set(i); }
                return mask;
            }

            auto single_prompt_batch(configs::batch_config& batch, std::size_t len)
                -> configs::batch_config
            {
                auto one   = configs::batch_config::construct();
                auto& meta = batch.prompt_at(0);
                one.add(
                    configs::prompt_metadata::construct(
                        meta.prompt_id(),
                        len,
                        len - 1,
                        0,
                        len - 1,
                        meta.partition_id(),
                        meta.max_length()));
                return one;
            }
        } // namespace

        auto transformer::forward(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> std::size_t
        {
            // Prefill only computes on the batched path (gqa_softmax::forward_parallel
            // is a no-op), so a single prompt goes through it as a batch of one.
            auto mask = full_mask(tokens.size());
            auto one  = single_prompt_batch(batch, tokens.size());
            auto out  = forward_batch(tokens, mask, one);
            return out.empty() ? 0 : out.front().token;
        }

        auto transformer::decode_one(
            std::size_t token_id,
            configs::batch_config& batch,
            std::size_t index) -> std::size_t
        {
            // The decode pass reads batch.prompt_at(0), so hand it a view that
            // holds just this request.
            auto one = configs::batch_config::construct();
            one.add(batch.prompt_at(index).clone());

            auto embed_status = m_embedding.apply(token_id, m_io_buffer_shared->buffer1[0]);

            if (m_optimization == 1)
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next_opt1(one);
                }
            }
            else
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next(one);
                }
            }

            m_final_norm.forward_next_parallel(
                m_io_buffer_shared->buffer1[0],
                m_io_buffer_shared->buffer1[0]);

            if (m_repeatition_penalty == 1.0F)
            {
                return m_lm_head.forward_next_parallel(m_io_buffer_shared->buffer1).value();
            }

            auto& history   = m_generated_tokens[batch.prompt_at(index).prompt_id()];
            auto next_token = m_lm_head
                                  .forward_next_parallel(
                                      m_io_buffer_shared->buffer1,
                                      m_repeatition_penalty,
                                      history)
                                  .value();
            history.push_back(next_token);
            return next_token;
        }

        auto
        transformer::forward_next(const std::size_t token_id, configs::batch_config& batch) noexcept
            -> std::size_t
        {
            return decode_one(token_id, batch, 0);
        }

        auto transformer::forward_batch(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>
        {
            m_generated_tokens.clear();
            if (m_repeatition_penalty != 1.0F)
            {
                // Seed each request's history with its real prompt tokens so the
                // first generated token is already penalized against the prompt,
                // matching the usual repetition-penalty definition.
                for (std::size_t i = 0; i < batch.total_requests(); ++i)
                {
                    auto& meta    = batch.prompt_at(i);
                    auto& history = m_generated_tokens[meta.prompt_id()];
                    history.reserve(meta.input_size() + meta.max_length());
                    for (std::size_t t = 0; t < meta.input_size(); ++t)
                    {
                        history.push_back(padded_tokens[meta.start_index() + t]);
                    }
                }
            }

            // Chunked prefill
            const std::size_t max_batched_tokens =
                get_env_size("KAI_MAX_BATCHED_TOKENS", 2048).value_or(2048);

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
                auto decoder_result_state = decoder.forward_batch(padding_mask, batch);
            }

            m_final_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                padding_mask);

            auto lm_result = m_repeatition_penalty == 1.0F ? m_lm_head.forward_parallel_batch(
                                                                 m_io_buffer_shared->buffer1,
                                                                 padded_tokens.size(),
                                                                 batch)
                                                           : m_lm_head.forward_parallel_batch(
                                                                 m_io_buffer_shared->buffer1,
                                                                 padded_tokens.size(),
                                                                 batch,
                                                                 m_repeatition_penalty,
                                                                 penalty_histories(batch));

            std::vector<prompt_token_result> results;
            results.reserve(batch.total_requests());
            for (std::size_t i = 0; i < batch.total_requests(); ++i)
            {
                auto& session              = batch.prompt_at(i);
                std::size_t response_token = lm_result[i];
                if (m_repeatition_penalty != 1.0F)
                {
                    m_generated_tokens[session.prompt_id()].push_back(response_token);
                }
                results.push_back({ session.prompt_id(), response_token });
            }
            return results;
        }

        auto transformer::forward_batch_chunked(
            const std::vector<std::size_t>& padded_tokens,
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

                const std::size_t base   = batch.prompt_at(p).start_index();
                std::size_t group_padded = 0;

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

        namespace {
            // Re-bases a slice of the packed batch onto its own 0..len window.
            auto slice_batch(
                configs::batch_config& batch,
                std::size_t first_prompt,
                std::size_t last_prompt,
                std::size_t base) -> configs::batch_config
            {
                auto chunk_batch = configs::batch_config::construct();
                for (std::size_t i = first_prompt; i < last_prompt; ++i)
                {
                    auto& meta = batch.prompt_at(i);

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
                return chunk_batch;
            }

            auto slice_mask(const utils::bitmask& padding_mask, std::size_t base, std::size_t len)
                -> utils::bitmask
            {
                utils::bitmask chunk_mask(len);
                for (std::size_t i = 0; i < len; ++i)
                {
                    if (padding_mask.test(base + i)) { chunk_mask.set(i); }
                }
                return chunk_mask;
            }
        } // namespace

        auto transformer::forward_batch_group(
            const std::vector<std::size_t>& padded_tokens,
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

            auto chunk_mask  = slice_mask(padding_mask, base, len);
            auto chunk_batch = slice_batch(batch, first_prompt, last_prompt, base);

            auto embed_status =
                m_embedding.apply(chunk_tokens, chunk_mask, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_batch(chunk_mask, chunk_batch);
            }

            m_final_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                chunk_mask);

            auto lm_result = m_repeatition_penalty == 1.0F ? m_lm_head.forward_parallel_batch(
                                                                 m_io_buffer_shared->buffer1,
                                                                 len,
                                                                 chunk_batch)
                                                           : m_lm_head.forward_parallel_batch(
                                                                 m_io_buffer_shared->buffer1,
                                                                 len,
                                                                 chunk_batch,
                                                                 m_repeatition_penalty,
                                                                 penalty_histories(chunk_batch));

            std::vector<prompt_token_result> results;
            results.reserve(chunk_batch.total_requests());
            for (std::size_t i = 0; i < chunk_batch.total_requests(); ++i)
            {
                const auto prompt_id = chunk_batch.prompt_at(i).prompt_id();
                if (m_repeatition_penalty != 1.0F)
                {
                    m_generated_tokens[prompt_id].push_back(lm_result[i]);
                }
                results.push_back({ prompt_id, lm_result[i] });
            }
            return results;
        }

        auto transformer::forward_prompt_split(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            const configs::prompt_metadata& prompt,
            std::size_t base,
            std::size_t plen,
            std::size_t max_batched_tokens) noexcept -> prompt_token_result
        {
            const std::size_t real_tokens = prompt.input_size();

            prompt_token_result result{ prompt.prompt_id(), 0 };

            for (std::size_t chunk_start = 0; chunk_start < plen; chunk_start += max_batched_tokens)
            {
                const std::size_t chunk_end    = std::min(chunk_start + max_batched_tokens, plen);
                const std::size_t chunk_padded = chunk_end - chunk_start;
                const bool is_last             = (chunk_end >= plen);

                // Real (non-pad) tokens of the prompt that fall in this chunk;
                // these are the query rows whose K/V join the cache this step.
                const std::size_t chunk_real = (chunk_start < real_tokens)
                                                   ? std::min(chunk_end, real_tokens) - chunk_start
                                                   : 0;

                std::vector<std::size_t> chunk_tokens(
                    padded_tokens.begin() + static_cast<std::ptrdiff_t>(base + chunk_start),
                    padded_tokens.begin() + static_cast<std::ptrdiff_t>(base + chunk_end));

                auto chunk_mask = slice_mask(padding_mask, base + chunk_start, chunk_padded);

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
                    auto decoder_result_state = decoder.forward_batch(chunk_mask, chunk_batch);
                }

                if (is_last)
                {
                    m_final_norm.forward_parallel_batch(
                        m_io_buffer_shared->buffer1,
                        m_io_buffer_shared->buffer1,
                        chunk_mask);

                    auto lm_result = m_repeatition_penalty == 1.0F
                                         ? m_lm_head.forward_parallel_batch(
                                               m_io_buffer_shared->buffer1,
                                               chunk_padded,
                                               chunk_batch)
                                         : m_lm_head.forward_parallel_batch(
                                               m_io_buffer_shared->buffer1,
                                               chunk_padded,
                                               chunk_batch,
                                               m_repeatition_penalty,
                                               penalty_histories(chunk_batch));

                    result.token = lm_result[0];
                    if (m_repeatition_penalty != 1.0F)
                    {
                        m_generated_tokens[prompt.prompt_id()].push_back(result.token);
                    }
                }
            }

            return result;
        }

        auto transformer::forward_next_batch(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> std::vector<prompt_token_result>
        {
            std::vector<prompt_token_result> results;
            results.reserve(batch.total_requests());
            if (batch.total_requests() == 1)
            {
                auto next_token = forward_next(tokens[0], batch);
                results.push_back({ batch.prompt_at(0).prompt_id(), next_token });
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
                m_repeatition_penalty == 1.0F
                    ? m_lm_head.forward_next_parallel_batch(m_io_buffer_shared->buffer1, batch)
                    : m_lm_head.forward_next_parallel_batch(
                          m_io_buffer_shared->buffer1,
                          batch,
                          m_repeatition_penalty,
                          penalty_histories(batch));

            for (std::size_t i = 0; i < batch.total_requests(); ++i)
            {
                auto& session = batch.prompt_at(i);
                if (m_repeatition_penalty != 1.0F)
                {
                    m_generated_tokens[session.prompt_id()].push_back(lm_result[i]);
                }
                results.push_back({ session.prompt_id(), lm_result[i] });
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

        auto transformer::is_eos(const std::size_t token_id) -> bool
        {
            return m_config.eos_ids().contains(token_id);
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
            m_generated_tokens.clear();

            std::println("Buffers reset!");
        }

        auto transformer::get_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            auto mask = full_mask(tokens.size());
            auto one  = single_prompt_batch(batch, tokens.size());
            return get_logits(tokens, mask, one);
        }

        auto transformer::get_logits(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            const std::size_t max_batched_tokens =
                get_env_size("KAI_MAX_BATCHED_TOKENS", 2048).value_or(2048);

            if (padded_tokens.size() > max_batched_tokens)
            {
                return get_logits_chunked(padded_tokens, padding_mask, batch, max_batched_tokens);
            }

            auto embed_status =
                m_embedding.apply(padded_tokens, padding_mask, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_batch(padding_mask, batch);
            }

            m_final_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                padding_mask);

            return m_lm_head.get_logits_batch(
                m_io_buffer_shared->buffer1,
                padded_tokens.size(),
                batch);
        }

        auto transformer::get_logits_group(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch,
            std::size_t first_prompt,
            std::size_t last_prompt,
            std::size_t base,
            std::size_t len) noexcept -> basic::matrix<float, row_major>
        {
            const std::vector<std::size_t> chunk_tokens(
                padded_tokens.begin() + static_cast<std::ptrdiff_t>(base),
                padded_tokens.begin() + static_cast<std::ptrdiff_t>(base + len));

            auto chunk_mask  = slice_mask(padding_mask, base, len);
            auto chunk_batch = slice_batch(batch, first_prompt, last_prompt, base);

            auto embed_status =
                m_embedding.apply(chunk_tokens, chunk_mask, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_batch(chunk_mask, chunk_batch);
            }

            m_final_norm.forward_parallel_batch(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                chunk_mask);

            return m_lm_head.get_logits_batch(m_io_buffer_shared->buffer1, len, chunk_batch);
        }

        auto transformer::get_logits_chunked(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch,
            std::size_t max_batched_tokens) noexcept -> basic::matrix<float, row_major>
        {
            const std::size_t num_prompts = batch.total_requests();

            std::vector<float> stitched;
            std::size_t total_rows = 0;
            std::size_t vocab      = 0;

            auto append_rows = [&](basic::matrix<float, row_major>& logits)
            {
                vocab = logits.cols();
                stitched.insert(
                    stitched.end(),
                    logits.data_handle(),
                    logits.data_handle() + (logits.rows() * logits.cols()));
                total_rows += logits.rows();
            };

            std::size_t p = 0;
            while (p < num_prompts)
            {
                const std::size_t group_first = p;
                const std::size_t base        = batch.prompt_at(p).start_index();
                std::size_t group_padded      = 0;

                while (p < num_prompts)
                {
                    auto& meta             = batch.prompt_at(p);
                    const std::size_t plen = meta.end_index() - meta.start_index() + 1;
                    if (p > group_first && group_padded + plen > max_batched_tokens) { break; }
                    group_padded += plen;
                    ++p;
                }

                auto group_logits = get_logits_group(
                    padded_tokens,
                    padding_mask,
                    batch,
                    group_first,
                    p,
                    base,
                    group_padded);
                append_rows(group_logits);
            }

            return std::move(
                *basic::matrix<float, row_major>::construct_from(stitched, total_rows, vocab));
        }

        auto transformer::get_next_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch,
            std::vector<float>& out) noexcept -> std::pair<std::size_t, std::size_t>
        {
            if (batch.total_requests() == 1)
            {
                // Single request: same pass as forward_next (GEMV decode
                // kernels), yielding one logits row.
                auto embed_status = m_embedding.apply(tokens[0], m_io_buffer_shared->buffer1[0]);

                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next(batch);
                }

                m_final_norm.forward_next_parallel(
                    m_io_buffer_shared->buffer1[0],
                    m_io_buffer_shared->buffer1[0]);

                return m_lm_head.get_next_logits(m_io_buffer_shared->buffer1, out);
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

            return m_lm_head.get_next_logits_batch(m_io_buffer_shared->buffer1, batch, out);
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

        auto transformer::penalty_histories(configs::batch_config& batch)
            -> std::vector<std::span<const std::size_t>>
        {
            std::vector<std::span<const std::size_t>> histories;
            histories.reserve(batch.total_requests());
            for (std::size_t i = 0; i < batch.total_requests(); ++i)
            {
                histories.emplace_back(m_generated_tokens[batch.prompt_at(i).prompt_id()]);
            }
            return histories;
        }
    } // namespace qwen3
} // namespace model