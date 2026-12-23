#include "transformer.hpp"

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/token_embedding.hpp"
#include "components/lm_head/lm_head.hpp"
#include "components/lm_head/weights.hpp"
#include "components/relative_pos_enc/relative_position_encoding.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "decoder.hpp"
#include "encoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/utils.hpp"
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace Flan_T5 {
        auto
        transformer::construct(configs::model_config& model_config, model::Flan_T5::hf_weights hf_wts)
            -> std::expected<transformer, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (auto err = status::check_error(io_buffer)) { return err->propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto embedding_matrix = std::move(hf_wts.shared_embedding.value());
            auto embedding_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                embedding_matrix,
                embedding_matrix.rows(),
                embedding_matrix.cols());
            auto embedding_block = component::token_embed::construct(
                std::move(*embedding_tiled_));

            component::relative_position_config encoder_relative_config;
            component::relative_position_config decoder_relative_config;

            encoder_relative_config.max_distance  = 128;
            encoder_relative_config.num_buckets   = 32;
            encoder_relative_config.seq_len       = 512;
            encoder_relative_config.bidirectional = true;

            decoder_relative_config.max_distance  = 128;
            decoder_relative_config.num_buckets   = 32;
            decoder_relative_config.bidirectional = false;
            decoder_relative_config.seq_len       = 512;

            // encoder relative bias
            auto encoder_relative_bias = component::relative_position_bias::construct(
                model_config,
                encoder_relative_config);

            auto encoder_rel_result =
                encoder_relative_bias->compute(hf_wts.encoder_relative_bias_encoding.value());
            if (auto err = status::check_error(encoder_rel_result)) { return err->propagate(); }

            auto encoder_rel_buffer = buffer::relative_bias_encoding_buffer::construct(
                std::move(encoder_rel_result.value()));
            if (auto err = status::check_error(encoder_rel_buffer)) { return err->propagate(); }
            auto encoder_rel_buffer_shared =
                std::make_shared<buffer::relative_bias_encoding_buffer>(
                    std::move(*encoder_rel_buffer));

            auto decoder_relative_bias = component::relative_position_bias::construct(
                model_config,
                decoder_relative_config);

            auto decoder_rel_result =
                decoder_relative_bias->compute(hf_wts.decoder_relative_bias_encoding.value());
            if (auto err = status::check_error(decoder_rel_result)) { return err->propagate(); }

            auto decoder_rel_buffer = buffer::relative_bias_encoding_buffer::construct(
                std::move(decoder_rel_result.value()));
            if (auto err = status::check_error(decoder_rel_buffer)) { return err->propagate(); }
            auto decoder_rel_buffer_shared =
                std::make_shared<buffer::relative_bias_encoding_buffer>(
                    std::move(*decoder_rel_buffer));

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (auto err = status::check_error(gqa_buffer)) { return err->propagate(); }
            auto gqa_buffer_shared =
                std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_buffer_shared =
                std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            std::vector<Flan_T5::encoder> encoders;
            encoders.reserve(model_config.num_blocks());

            {
                std::vector<std::vector<Flan_T5::encoder>> encoder_layers(
                    model_config.num_blocks());

                for (std::size_t i = 0; i < model_config.encoder_blocks().value(); ++i)
                {
                    encoder_layers.at(i).emplace_back(
                        encoder::construct(
                            model_config,
                            io_buffer_shared,
                            gqa_buffer_shared,
                            ffn_buffer_shared,
                            encoder_rel_buffer_shared,
                            hf_wts.encoder->blocks.at(i)));
                }

                for (auto& layer : encoder_layers)
                {
                    encoders.insert(
                        encoders.end(),
                        std::make_move_iterator(layer.begin()),
                        std::make_move_iterator(layer.end()));
                }
            }

            auto final_rms_block = component::rms_norm::construct(
                model_config,
                std::move(hf_wts.encoder_final_layer_norm.value()));

            std::vector<Flan_T5::decoder> decoders;
            decoders.reserve(model_config.num_blocks());

            {
                std::vector<std::vector<Flan_T5::decoder>> decoder_layers(
                    model_config.num_blocks());

                for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
                {
                    decoder_layers.at(i).emplace_back(
                        decoder::construct(
                            model_config,
                            io_buffer_shared,
                            gqa_buffer_shared,
                            ffn_buffer_shared,
                            decoder_rel_buffer_shared,
                            hf_wts.decoder->blocks.at(i)));
                }

                for (auto& layer : decoder_layers)
                {
                    decoders.insert(
                        decoders.end(),
                        std::make_move_iterator(layer.begin()),
                        std::make_move_iterator(layer.end()));
                }
            }

            auto decoder_final_rms_block = component::rms_norm::construct(
                model_config,
                std::move(hf_wts.decoder_final_layer_norm.value()));

            auto lm_buffer = buffer::lm_head_buffer::construct(model_config);
            if (auto err = status::check_error(lm_buffer)) { return err->propagate(); }
            auto lm_wts = weights::lm_head_weights::construct(hf_wts.lm_head.value());
            auto lmhead_block =
                component::lm_head::construct(std::move(lm_wts.value()), std::move(*lm_buffer));

            auto t = transformer(
                model_config.clone(),
                std::move(*embedding_block),
                std::move(encoders),
                std::move(decoders),
                std::move(final_rms_block),
                std::move(decoder_final_rms_block),
                std::move(*lmhead_block),
                io_buffer_shared);

            auto opt = get_env_size("KAI_OPT", 0);
            if (status::has_error(opt)) { t.m_optimization = 1; }
            else
            {
                t.m_optimization = opt.value();
            }
            std::println("Optimization set to {}", t.m_optimization);
            return t;
        }

        auto transformer::forward(
            const std::vector<size_t>& tokens_encoder,
            configs::batch_config& batch) noexcept -> std::size_t
        {

            auto embed_status = m_embedding.apply(tokens_encoder, m_io_buffer_shared->buffer1);

            for (auto& encoder : m_encoders)
            {
                auto encoder_result_state = encoder.forward_parallel(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            for (int i = 0; i < m_config.num_blocks(); i++)
            {
                auto decoder_result_state =
                    m_decoders.at(i).init_cross_attention(m_io_buffer_shared->buffer2, batch);
            }

            m_io_buffer_shared->resize_for_next_token_generation();
            m_decoders[0].resize_for_next_token_generation();

            auto forward_next_result =
                forward_next(m_config.decoder_start_token_id().value(), batch);

            return forward_next_result;
        }

        auto transformer::forward_next(std::size_t token, configs::batch_config& batch) -> std::size_t
        {

            m_embedding.apply(token, m_io_buffer_shared->buffer1[0]);
            if (m_optimization == 1)
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_state = decoder.forward_next_opt1(batch);
                }
            }
            else
            {
                for (auto& decoder : m_decoders)
                {
                    auto decoder_state = decoder.forward(batch);
                }
            }

            m_final_norm_decoder.forward_next_parallel(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto next_token = m_lm_head.forward_next_parallel(m_io_buffer_shared->buffer2);

            return next_token.value();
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
            std::println("Buffers reset!");
        }

        auto transformer::get_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            auto embed_status = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            for (auto& encoder : m_encoders)
            {
                auto encoder_result_state = encoder.forward_parallel(batch);
            }

            m_final_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            auto lm_head_logits =
                m_lm_head.get_logits(m_io_buffer_shared->buffer1, tokens.size());

            return lm_head_logits;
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
    } // namespace Flan_T5
} // namespace model
