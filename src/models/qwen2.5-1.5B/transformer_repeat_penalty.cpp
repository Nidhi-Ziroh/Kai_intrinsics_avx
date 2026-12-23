#include "transformer_repeat_penalty.hpp"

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
        auto transformer_r_penalty::construct(
            configs::model_config& model_config,
            model::qwen::hf_weights hf_wts) -> std::expected<transformer_r_penalty, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (auto err = status::check_error(io_buffer)) { return err->propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto embedding_matrix = std::move(hf_wts.token_embedding.value());
            auto embedding_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                embedding_matrix,
                embedding_matrix.rows(),
                embedding_matrix.cols());
            auto embedding_block = component::token_embed::construct(
                std::move(*embedding_tiled_));

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (auto err = status::check_error(gqa_buffer)) { return err->propagate(); }
            auto gqa_buffer_shared =
                std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_buffer_shared =
                std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            std::vector<qwen::decoder> decoders;
            decoders.reserve(model_config.num_blocks());

            { // Load all decoders parallely
                std::vector<std::vector<qwen::decoder>> decoder_layers(
                    model_config.num_blocks());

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

            auto t = transformer_r_penalty(
                model_config.clone(),
                std::move(decoders),
                std::move(*embedding_block),
                std::move(final_rms_block),
                std::move(*lmhead_block),
                io_buffer_shared);

            t.m_generated_tokens.reserve(model_config.context_len());
            t.m_repeatition_penalty = *get_env_size_float("KAI_REPEATITION_PENALTY", 1.0);
            std::println("Repeatition penalty set to {}", t.m_repeatition_penalty);

            auto opt = get_env_size("KAI_OPT", 0);
            if (status::has_error(opt)) { t.m_optimization = 1; }
            else
            {
                t.m_optimization = opt.value();
            }
            std::println("Optimization set to {}", t.m_optimization);

            return t;
        }

        auto transformer_r_penalty::forward(
            const std::vector<size_t>& tokens,
            configs::batch_config& batch) noexcept -> std::size_t
        {
            for (std::size_t i = 0; i < tokens.size(); i++)
            {
                m_generated_tokens.push_back(tokens[i]);
            }

            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_deprecated(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            // logging::print_matrix(m_io_buffer_shared->buffer1, "final norm");

            auto lm_result = m_lm_head.forward_parallel(
                m_io_buffer_shared->buffer1,
                tokens.size(),
                m_repeatition_penalty,
                m_generated_tokens);

            m_generated_tokens.push_back(lm_result.value());

            return lm_result.value();
        }

        auto transformer_r_penalty::forward_next(
            const size_t token_id,
            configs::batch_config& batch) noexcept -> std::size_t
        {

            auto embed_status = m_embedding.apply(token_id, m_io_buffer_shared->buffer1[0]);

            if (m_optimization == 1)
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next(batch);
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

            // logging::print_matrix(m_io_buffer_shared->buffer1[0], "final norm next");
            auto lm_result = m_lm_head.forward_next_parallel(
                m_io_buffer_shared->buffer1,
                m_repeatition_penalty,
                m_generated_tokens);
            m_generated_tokens.push_back(lm_result.value());

            return lm_result.value();
        }

        auto transformer_r_penalty::resize_for_next_token() -> void
        {
            if (auto first_error = status::check_and_parse_error(
                    m_io_buffer_shared->resize_for_next_token_generation(),
                    m_decoders[0].resize_for_next_token_generation()))
            {
            }
        }

        void transformer_r_penalty::reset()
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
            m_generated_tokens.reserve(m_config.context_len());
            std::println("Buffers reset!");
        }

        auto transformer_r_penalty::get_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {

            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result_state = decoder.forward_deprecated(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            auto lm_head_logits =
                m_lm_head.get_logits(m_io_buffer_shared->buffer1, tokens.size());

            return lm_head_logits;
        }

        auto transformer_r_penalty::validate_input_size(
            const std::vector<std::size_t>& token_ids) const -> bool
        {
            auto buffer_sz = get_env_size("KAI_BUFFER_IN_SZ", 128);

            if (token_ids.size() > *buffer_sz)
            {
                LOG_ERROR("Prompt size {} exceeds limit {}", token_ids.size(), *buffer_sz);

                return false;
            }

            return true;
        }

        auto transformer_r_penalty::validate_kv_cache(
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
    } // namespace qwen
} // namespace model
