#include "transformer.hpp"

#include "components/activation/gelu.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/convolution/whisper_conv1d/conv1d.hpp"
#include "components/embedding/absolute_embedding.hpp"
#include "components/embedding/token_embedding.hpp"
#include "components/lm_head/lm_head.hpp"
#include "components/lm_head/weights.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/logger.hpp"
#include "core/utils/utils.hpp"
#include "decoder.hpp"
#include "encoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <future>
#include <memory>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace whisper {
        auto transformer::construct(configs::model_config& model_config, whisper::hf_weights hf_wts)
            -> std::expected<transformer, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (!io_buffer) { return io_buffer.error().propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto conv_buffer = buffer::conv_buffer::construct(model_config);
            if (!conv_buffer) { return conv_buffer.error().propagate(); }

            auto& enc_wt  = hf_wts.m_encoder_weights;
            auto& dec_wt  = hf_wts.m_decoder_weights;
            auto& conv_wt = enc_wt.m_conv_weights;

            auto may_conv1 = component::whisper_conv1d::construct(
                std::move(conv_wt[0].m_weight.value()),
                std::move(conv_wt[0].m_bias));
            if (!may_conv1) { return may_conv1.error().propagate(); }
            auto conv1 = std::move(*may_conv1);

            auto may_conv2 = component::whisper_conv1d::construct(
                std::move(conv_wt[1].m_weight.value()),
                std::move(conv_wt[1].m_bias));
            if (!may_conv2) { return may_conv2.error().propagate(); }
            auto conv2 = std::move(*may_conv2);

            auto en_learned_pos_emb =
                component::absolute::construct(enc_wt.m_embed_positions_weight.value());
            if (!en_learned_pos_emb) { return en_learned_pos_emb.error().propagate(); }

            auto layer_norm_buffer = buffer::layernorm_buffer::construct(model_config);
            if (auto err = status::check_error(layer_norm_buffer)) { return err->propagate(); }
            auto layer_norm_buffer_shared =
                std::make_shared<buffer::layernorm_buffer>(*layer_norm_buffer);

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (!gqa_buffer) { return gqa_buffer.error().propagate(); }
            auto gqa_buffer_shared =
                std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_buffer_shared =
                std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            // Parallelize the Encoder
            std::vector<std::future<encoder>> encoder_futures;
            encoder_futures.reserve(model_config.encoder_blocks().value());

            for (std::size_t i = 0; i < model_config.encoder_blocks().value(); ++i)
            {
                auto future = std::async(
                    std::launch::async,
                    [&model_config,
                     io_buffer_shared,
                     layer_norm_buffer_shared,
                     gqa_buffer_shared,
                     ffn_buffer_shared,
                     &enc_wt,
                     i]() -> encoder
                    {
                        return *encoder::construct(
                            model_config,
                            io_buffer_shared,
                            layer_norm_buffer_shared,
                            gqa_buffer_shared,
                            ffn_buffer_shared,
                            std::move(enc_wt.m_encoder_layer_weights[i]));
                    });
                encoder_futures.emplace_back(std::move(future));
            }

            std::vector<encoder> encoder_layer;
            for (auto& future : encoder_futures)
            {
                if (!future.valid())
                {
                    return status::error::construct(
                        status::error_code::exception_thrown,
                        "Failed to construct encoder layer");
                }
                auto encoder = future.get();
                encoder_layer.emplace_back(std::move(encoder));
            }

            auto en_layer_norm = component::layer_norm::construct(
                model_config,
                layer_norm_buffer_shared,
                std::move(enc_wt.m_layer_norm_weight.m_weight),
                std::move(enc_wt.m_layer_norm_weight.m_bias));

            // Parallelize the Decoder
            std::vector<std::future<decoder>> decoder_futures;
            decoder_futures.reserve(model_config.num_blocks());

            for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
            {
                auto future = std::async(
                    std::launch::async,
                    [&model_config,
                     io_buffer_shared,
                     layer_norm_buffer_shared,
                     gqa_buffer_shared,
                     ffn_buffer_shared,
                     &dec_wt,
                     i]() -> decoder
                    {
                        return *decoder::construct(
                            model_config,
                            io_buffer_shared,
                            layer_norm_buffer_shared,
                            gqa_buffer_shared,
                            ffn_buffer_shared,
                            std::move(dec_wt.m_decoder_layer_weights[i]));
                    });
                decoder_futures.emplace_back(std::move(future));
            }

            std::vector<decoder> decoder_layer;
            for (auto& future : decoder_futures)
            {
                if (!future.valid())
                {
                    return status::error::construct(
                        status::error_code::exception_thrown,
                        "Failed to construct decoder layer");
                }
                auto decoder = future.get();
                decoder_layer.emplace_back(std::move(decoder));
            }
            auto dec_token_emb = component::token_embed::construct(
                std::move(dec_wt.m_embed_tokens_weight.value()));
            if (!dec_token_emb) { return dec_token_emb.error().propagate(); }

            auto dec_pos_emb =
                component::absolute::construct(dec_wt.m_embed_positions_weight.value());
            if (!dec_pos_emb) { return dec_pos_emb.error().propagate(); }

            auto dec_layer_norm = component::layer_norm::construct(
                model_config,
                layer_norm_buffer_shared,
                std::move(dec_wt.m_layer_norm.m_weight),
                std::move(dec_wt.m_layer_norm.m_bias));

            auto batch = configs::batch_config::construct();

            auto lm_buffer = buffer::lm_head_buffer::construct(model_config);
            if (auto err = status::check_error(lm_buffer)) { return err->propagate(); }
            auto lm_wts = weights::lm_head_weights::construct(dec_wt.m_lm_head_weight.value());
            auto lm_block =
                component::lm_head::construct(std::move(lm_wts.value()), std::move(*lm_buffer));
            if (!lm_block) { return lm_block.error().propagate(); }

            return transformer(
                model_config.clone(),
                std::move(*conv_buffer),
                io_buffer_shared,
                std::move(conv1),
                std::move(conv2),
                std::move(*en_learned_pos_emb),
                std::move(encoder_layer),
                std::move(en_layer_norm),
                std::move(*dec_token_emb),
                std::move(*dec_pos_emb),
                std::move(decoder_layer),
                std::move(dec_layer_norm),
                std::move(*lm_block));
        }

        auto transformer::resize_for_next_token() -> void
        {
            m_io_buffer_shared->resize_for_next_token_generation();
            m_decoder[0].resize_for_next_token_generation();
        }

        auto transformer::forward(const std::vector<float>& input, configs::batch_config& batch)
            -> std::size_t
        {
            batch.add(
                configs::prompt_metadata::construct(
                    0,
                    m_config.context_len(),
                    0,
                    0,
                    448,
                    0,
                    448));

            // It will convert the input to matrix as transposed, 3000 is constant for the
            // whisper model for 30 sec chunks
            for (std::size_t i = 0; i < 3000; ++i)
            {
                for (std::size_t j = 0; j < m_config.num_mel_bins().value(); ++j)
                {
                    m_conv_buffer.input[i, j] =
                        simd::dispatch::default_bf16_ops::scalar_to_bf16(input[(j * 3000) + i]);
                }
            }
            m_conv1.apply(m_conv_buffer.buffer_stride_1.view(), m_conv_buffer.input, 1, 1);
            GELU::apply(m_conv_buffer.buffer_stride_1.view());
            auto out = m_conv2.apply(
                m_conv_buffer.buffer_stride_2.view(),
                m_conv_buffer.buffer_stride_1.view(),
                2,
                1);
            GELU::apply(m_conv_buffer.buffer_stride_2.view());
            auto out_mat = m_conv_buffer.buffer_stride_2.view();

            // Manual Copy in Node for processing further in parallel + Numa Node
            auto& output              = m_io_buffer_shared->buffer1;
            auto x_partition          = model_planner::partition::input_x_parts;
            auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
            auto tokens_per_part      = ceil_divide(out_mat.rows(), x_partition);
            auto tokens_at_first_part = std::min(
                out_mat.rows(),
                core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
            std::size_t tokens_at_last_part = tokens_at_first_part;
            if (x_partition > 1)
            {
                tokens_at_last_part = out_mat.rows() - tokens_at_first_part;
            }

#pragma omp parallel for schedule(static)
            for (std::size_t p = 0; p < x_partition; ++p)
            {
                auto max_tokens =
                    (p == x_partition - 1) ? tokens_at_last_part : tokens_at_first_part;
                auto token_offset = p * tokens_at_first_part;

                for (std::size_t i = 0; i < max_tokens; ++i)
                {
                    const auto row_no = token_offset + i;

                    auto src  = out_mat.ith_row(row_no);
                    auto dest = output[p].ith_row(i).chunk(0);

                    std::memcpy(dest.data(), src.data(), dest.size() * sizeof(__bf16));
                }
            }

            m_en_ln_pos_embd.forward(m_io_buffer_shared->buffer1, batch);

            for (auto& encoder : m_encoder) { auto encoder_state = encoder.forward(batch); }

            m_en_ln_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            for (std::size_t i = 0; i < m_config.num_blocks(); ++i)
            {
                auto status =
                    m_decoder[i].init_cross_attention(m_io_buffer_shared->buffer2, batch);
                if (status::check_and_parse_error(status)) { return 0; }
            }

            resize_for_next_token();

            auto forward_next_id =
                forward_next(m_config.decoder_start_token_id().value(), batch);

            return forward_next_id;
        }

        auto transformer::forward_next(std::size_t token, configs::batch_config& batch)
            -> std::size_t
        {
            m_dec_token_emb.apply(token, m_io_buffer_shared->buffer1[0]);
            m_dec_pos_emb.forward_next(
                m_io_buffer_shared->buffer1[0],
                batch.prompt_at(0).sequence_number());

            for (auto& decoder : m_decoder) { auto decoder_state = decoder.forward(batch); }

            m_dec_ln_norm.forward_next(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto next_token = m_lm_head.forward_next_parallel(m_io_buffer_shared->buffer2);

            return next_token.value();
        }

        auto transformer::get_logits(
            const std::vector<float>& input,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            // It will convert the input to matrix as transposed, 3000 is constant for the
            // whisper model for 30 sec chunks
            for (std::size_t i = 0; i < 3000; ++i)
            {
                for (std::size_t j = 0; j < m_config.num_mel_bins().value(); ++j)
                {
                    m_conv_buffer.input[i, j] =
                        simd::dispatch::default_bf16_ops::scalar_to_bf16(input[(j * 3000) + i]);
                }
            }
            m_conv1.apply(m_conv_buffer.buffer_stride_1.view(), m_conv_buffer.input, 1, 1);
            GELU::apply(m_conv_buffer.buffer_stride_1.view());
            auto out = m_conv2.apply(
                m_conv_buffer.buffer_stride_2.view(),
                m_conv_buffer.buffer_stride_1.view(),
                2,
                1);
            GELU::apply(m_conv_buffer.buffer_stride_2.view());
            auto out_mat = m_conv_buffer.buffer_stride_2.view();

            // Manual Copy in Node for processing further in parallel + Numa Node
            auto& output              = m_io_buffer_shared->buffer1;
            auto x_partition          = model_planner::partition::input_x_parts;
            auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
            auto tokens_per_part      = ceil_divide(out_mat.rows(), x_partition);
            auto tokens_at_first_part = std::min(
                out_mat.rows(),
                core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
            std::size_t tokens_at_last_part = tokens_at_first_part;
            if (x_partition > 1)
            {
                tokens_at_last_part = out_mat.rows() - tokens_at_first_part;
            }

#pragma omp parallel for schedule(static)
            for (std::size_t p = 0; p < x_partition; ++p)
            {
                auto max_tokens =
                    (p == x_partition - 1) ? tokens_at_last_part : tokens_at_first_part;
                auto token_offset = p * tokens_at_first_part;

                for (std::size_t i = 0; i < max_tokens; ++i)
                {
                    const auto row_no = token_offset + i;

                    auto src  = out_mat.ith_row(row_no);
                    auto dest = output[p].ith_row(i).chunk(0);

                    std::memcpy(dest.data(), src.data(), dest.size() * sizeof(__bf16));
                }
            }

            m_en_ln_pos_embd.forward(m_io_buffer_shared->buffer1, batch);

            for (auto& encoder : m_encoder) { auto encoder_state = encoder.forward(batch); }

            m_en_ln_norm.forward_parallel(
                m_io_buffer_shared->buffer2,
                m_io_buffer_shared->buffer1,
                batch);

            for (std::size_t i = 0; i < m_config.num_blocks(); ++i)
            {
                auto status =
                    m_decoder[i].init_cross_attention(m_io_buffer_shared->buffer2, batch);
                // if (!status) { return status.error().propagate(); }
            }

            resize_for_next_token();

            m_dec_token_emb.apply(
                m_config.decoder_start_token_id().value(),
                m_io_buffer_shared->buffer1[0]);
            m_dec_pos_emb.forward_next(
                m_io_buffer_shared->buffer1[0],
                batch.prompt_at(0).sequence_number());

            for (auto& decoder : m_decoder) { auto decoder_state = decoder.forward(batch); }

            m_dec_ln_norm.forward_next(
                m_io_buffer_shared->buffer2[0],
                m_io_buffer_shared->buffer1[0]);

            auto logits = m_lm_head.get_logits(m_io_buffer_shared->buffer2, 1);
            return logits;
        }

        void transformer::reset()
        {
            if (auto first_error = status::check_error(
                    (*m_io_buffer_shared).reset(),
                    m_decoder[0].reset(),
                    m_encoder[0].reset()))
            {
                std::println("{}", first_error->message());
            }
            for (auto& decoder : m_decoder)
            {
                if (auto first_error = status::check_error(decoder.reset_kv_cache()))
                {
                    std::println("{}", first_error->message());
                }
            }
            for (auto& encoder : m_encoder)
            {
                if (auto first_error = status::check_error(encoder.reset_kv_cache()))
                {
                    std::println("{}", first_error->message());
                }
            }

            std::println("Buffers reset!");
        }

        auto transformer::validate_input_size(const std::vector<float>& token_ids) const -> bool
        {
            const auto expected_size =
                m_config.context_len() * m_config.num_mel_bins().value() * 2;

            if (token_ids.size() > expected_size)
            {
                LOG_ERROR(
                    "Audio feature size {} exceeds limit {}",
                    token_ids.size(),
                    expected_size);

                return false;
            }

            return true;
        }

        auto transformer::validate_kv_cache(std::size_t requested_max_length) const -> std::size_t
        {
            auto kv_cache_sz = get_env_size("KAI_CACHE_KV_SZ", 2048);

            std::size_t effective_max_length = requested_max_length;

            if (requested_max_length > *kv_cache_sz)
            {
                effective_max_length = *kv_cache_sz;

                LOG_WARN(
                    "Requested generation length {} exceeds KV cache limit {}. "
                    "Clamping generation length to {}",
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
    } // namespace whisper
} // namespace model
