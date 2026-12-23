#include "transformer.hpp"

#include "components/config/batch.hpp"
#include "components/lm_head/lm_head.hpp"
#include "components/lm_head/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/utils/logger.hpp"
#include "decoder_weights.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/token_embedding.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder.hpp"
#include "optimizer/utils.hpp"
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
    namespace phi3_mini_128k_instruct {
        auto transformer::construct(
            configs::model_config& model_config,
            phi3_mini_128k_instruct::decoder_weights decoder_wts)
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

            std::vector<model::phi3_mini_128k_instruct::decoder> decoders;
            decoders.reserve(model_config.num_blocks());

            {
                std::vector<std::vector<phi3_mini_128k_instruct::decoder>> decoder_layers(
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
            auto lm_head_pi3    = component::lm_head::construct(
                std::move(lm_head_weight.value()),
                std::move(lm_head_buffer.value()));
            if (!lm_head_pi3) { return lm_head_pi3.error().propagate(); }
            auto lm_head_comp = std::move(lm_head_pi3.value());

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

        auto transformer::forward(const std::vector<std::size_t>& token_ids, configs::batch_config& batch)
            -> std::expected<std::size_t, status::error>
        {

            auto embed_result = m_embedding.apply(token_ids, m_io_buffer_ptr->buffer1);
            if (!embed_result) { return embed_result.error().propagate(); }

            for (auto& decoder : m_decoders)
            {
                auto decoder_result = decoder.forward_parallel(batch);
                if (!decoder_result) { return decoder_result.error().propagate(); }
            }

            m_final_norm.forward_parallel(
                m_io_buffer_ptr->buffer1,
                m_io_buffer_ptr->buffer1,
                batch);

            auto lm_result =
                m_lm_head.forward_parallel(m_io_buffer_ptr->buffer1, token_ids.size());
            if (!lm_result.has_value())
            {
                return status::error::construct(
                    status::error_code::empty_resourse,
                    "No Token returned by LM Head!!");
            }

            return lm_result.value();
        }

        auto transformer::forward_next(const size_t token_id, configs::batch_config& batch)
            -> std::expected<std::size_t, status::error>
        {
            auto embed_result = m_embedding.apply(token_id, m_io_buffer_ptr->buffer1[0]);
            if (!embed_result) { return embed_result.error().propagate(); }

            if (m_optimization == 1)
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result = decoder.forward_next_opt1(batch);
                    if (!decoder_result) { return decoder_result.error().propagate(); }
                }
            }
            else
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_result = decoder.forward_next(batch);
                    if (!decoder_result) { return decoder_result.error().propagate(); }
                }
            }

            m_final_norm.forward_next_parallel(
                m_io_buffer_ptr->buffer1[0],
                m_io_buffer_ptr->buffer1[0]);

            auto lm_result = m_lm_head.forward_next_parallel(m_io_buffer_ptr->buffer1);
            if (!lm_result.has_value())
            {
                return status::error::construct(
                    status::error_code::empty_resourse,
                    "No Token returned by LM Head!!");
            }
            return lm_result.value();
        }

        auto transformer::is_eos(const std::size_t token_id) -> bool
        {
            return m_config.eos_ids().contains(token_id);
        }

        void transformer::reset()
        {
            m_inference_in_progress = false;
            if (auto first_error =
                    status::check_error((*m_io_buffer_ptr).reset(), m_decoders[0].reset()))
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
            const std::vector<std::size_t>& token_ids,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            auto embed_result = m_embedding.apply(token_ids, m_io_buffer_ptr->buffer1);

            for (auto& decoder : m_decoders)
            {
                auto decoder_result = decoder.forward_parallel(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_ptr->buffer1,
                m_io_buffer_ptr->buffer1,
                batch);

            auto lm_result = m_lm_head.get_logits(m_io_buffer_ptr->buffer1, token_ids.size());
            return lm_result;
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
    } // namespace phi3_mini_128k_instruct
} // namespace model
