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
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "models/gemma2_2b_it/decoder.hpp"
#include "models/gemma2_2b_it/hf_weights.hpp"
#include "optimizer/utils.hpp"
#include <cmath>
#include <cstddef>
#include <expected>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace gemma2_2b_it {
        auto
        transformer::construct(configs::model_config& model_config, model::gemma2_2b_it::hf_weights hf_wts)
            -> std::expected<transformer, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (auto err = status::check_error(io_buffer)) { return err->propagate(); }
            auto io_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto embedding_matrix = std::move(hf_wts.token_embedding.value());
            auto embedding_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                embedding_matrix,
                embedding_matrix.rows(),
                embedding_matrix.cols());
            auto embedding_block = component::token_embed::construct(
                std::move(*embedding_tiled_));

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (auto err = status::check_error(gqa_buffer)) { return err->propagate(); }
            auto gqa_shared = std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_shared = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            std::vector<model::gemma2_2b_it::decoder> decoders;
            decoders.reserve(model_config.num_blocks());

            {
                std::vector<std::vector<model::gemma2_2b_it::decoder>> decoder_layers(
                    model_config.num_blocks());
#pragma omp parallel for
                for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
                {
                    decoder_layers.at(i).emplace_back(
                        model::gemma2_2b_it::decoder::construct(
                            model_config,
                            io_shared,
                            gqa_shared,
                            ffn_shared,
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
                std::move(hf_wts.final_norm.value()));

            auto lm_buffer = buffer::lm_head_buffer::construct(model_config);
            if (auto err = status::check_error(lm_buffer)) { return err->propagate(); }

            auto lm_wts = weights::lm_head_weights::construct(hf_wts.lm_head.value());

            auto lm_block = component::lm_head::construct(
                std::move(lm_wts.value()),
                std::move(*lm_buffer),
                std::nullopt);

            auto t = transformer(
                model_config.clone(),
                std::move(decoders),
                std::move(*embedding_block),
                std::move(final_rms_block),
                std::move(*lm_block),
                io_shared);

            auto opt = get_env_size("KAI_OPT", 0);
            if (status::has_error(opt)) { t.m_optimization = 1; }
            else
            {
                t.m_optimization = opt.value();
            }
            std::println("Optimization set to {}", t.m_optimization);

            return t;
        }
        auto transformer::forward_next(std::size_t token, configs::batch_config& batch) noexcept
            -> std::size_t
        {
            auto embed_state = m_embedding.apply(token, m_io->buffer1[0]);

            const float scale_val = std::sqrt(static_cast<float>(m_config.vector_dim()));

            scale_parallel(m_io->buffer1[0], scale_val);
            scale_parallel(m_io->buffer1[1], scale_val);

            if (m_optimization == 1)
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result_state = decoder.forward_next_opt1(batch);
                }
            }
            else
            {
                for (auto& dec : m_decoders) { auto state = dec.forward_next(batch); }
            }

            m_final_norm.forward_next_parallel(m_io->buffer1[0], m_io->buffer1[0]);

            auto lm_state = m_lm_head.forward_next_parallel(m_io->buffer1);

            return lm_state.value();
        }

        auto transformer::is_eos(const std::size_t token_id) -> bool
        {
            return m_config.eos_ids().contains(token_id);
        }

        void transformer::reset()
        {
            m_inference_in_progress = false;

            if (auto first_error = status::check_error((*m_io).reset(), m_decoders[0].reset()))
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

            if (auto first_error = status::check_error((*m_io).reset(), m_decoders[0].reset()))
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
            return *basic::matrix<float, row_major>::construct(1, 1);
        }

        auto transformer::validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool
        {
            auto buffer_sz = get_env_size("KAI_BUFFER_IN_SZ", 128);

            if (token_ids.size() > *buffer_sz)
            {
                LOG_ERROR("Prompt size {} exceeds limit {}", token_ids.size(), *buffer_sz);

                return false;
            }

            return true;
        }

        auto transformer::validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
            -> std::size_t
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
        auto
        transformer::forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
            -> std::size_t
        {
            auto embed_state = m_embedding.apply(tokens, m_io->buffer1);

            const float scale_val = std::sqrt(static_cast<float>(m_config.vector_dim()));

            scale_parallel(m_io->buffer1[0], scale_val);
            scale_parallel(m_io->buffer1[1], scale_val);
            for (auto& dec : m_decoders) { auto state = dec.forward_parallel(batch); }

            m_final_norm.forward_parallel(m_io->buffer1, m_io->buffer1, batch);

            auto lm_state = m_lm_head.forward_parallel(m_io->buffer1, tokens.size());

            return lm_state.value();
        }
    } // namespace gemma2_2b_it
} // namespace model
