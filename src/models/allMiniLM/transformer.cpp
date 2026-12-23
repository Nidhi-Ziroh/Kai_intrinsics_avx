#include "transformer.hpp"

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/absolute_embedding.hpp"
#include "components/embedding/segment_embedding.hpp"
#include "components/embedding/token_embedding.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/pooling/mean_pool.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "encoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/utils.hpp"
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace allMiniLM {
        auto
        transformer::construct(configs::model_config& model_config, model::allMiniLM::hf_weights hf_wts)
            -> std::expected<transformer, error_type>
        {
            auto io_buffer = buffer::io_buffer::construct();

            if (!io_buffer.has_value()) { return std::unexpected(io_buffer.error()); }

            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto& word_basic = hf_wts.word_embeddings.value();

            auto token_tiled =
                tiled_type::construct_from(word_basic, word_basic.rows(), word_basic.cols());

            if (!token_tiled.has_value()) { return std::unexpected(token_tiled.error()); }

            auto token_block = component::token_embed::construct(
                std::move(*token_tiled));

            if (!token_block.has_value()) { return std::unexpected(token_block.error()); }

            auto& pos_basic = hf_wts.position_embeddings.value();

            auto pos_tiled =
                tiled_type::construct_from(pos_basic, pos_basic.rows(), pos_basic.cols());

            if (!pos_tiled.has_value()) { return std::unexpected(pos_tiled.error()); }

            auto pos_block = component::absolute::construct(std::move(*pos_tiled));

            if (!pos_block.has_value()) { return std::unexpected(pos_block.error()); }

            auto& seg_basic = hf_wts.token_type_embeddings.value();

            auto seg_tiled =
                tiled_type::construct_from(seg_basic, seg_basic.rows(), seg_basic.cols());

            if (!seg_tiled.has_value()) { return std::unexpected(seg_tiled.error()); }

            auto seg_block =
                component::segment::construct(std::move(*seg_tiled));

            if (!seg_block.has_value()) { return std::unexpected(seg_block.error()); }

            auto ln_buffer = buffer::layernorm_buffer::construct(model_config);

            if (!ln_buffer.has_value()) { return std::unexpected(ln_buffer.error()); }

            auto ln_buffer_shared = std::make_shared<buffer::layernorm_buffer>(*ln_buffer);

            auto norm_block = component::layer_norm::construct(
                model_config,
                ln_buffer_shared,
                std::move(hf_wts.embedding_ln_gamma.value()),
                std::move(hf_wts.embedding_ln_beta.value()));

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);

            if (!gqa_buffer.has_value()) { return std::unexpected(gqa_buffer.error()); }

            auto gqa_buffer_shared =
                std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);

            if (!ffn_buffer.has_value()) { return std::unexpected(ffn_buffer.error()); }

            auto ffn_buffer_shared =
                std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            auto mean_pool = component::mean_pooling::construct();

            if (!mean_pool.has_value()) { return std::unexpected(mean_pool.error()); }

            std::vector<encoder> encoders;

            encoders.reserve(model_config.num_blocks());

            for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
            {
                encoders.emplace_back(
                    encoder::construct(
                        model_config,
                        io_buffer_shared,
                        ln_buffer_shared,
                        ffn_buffer_shared,
                        gqa_buffer_shared,
                        hf_wts.layers.at(i).value()));
            }

            return transformer(
                model_config.clone(),
                std::move(*token_block),
                std::move(*pos_block),
                std::move(*seg_block),
                std::move(norm_block),
                std::move(encoders),
                *mean_pool,
                io_buffer_shared);
        }

        auto
        transformer::forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
            -> std::vector<std::size_t>
        {
            const std::size_t seq_len = tokens.size();

            m_token_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            m_position_embedding.forward(m_io_buffer_shared->buffer1, batch);

            m_segment_embedding.forward(m_io_buffer_shared->buffer1, batch, seq_len);

            m_embedding_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            for (auto& encoder : m_encoders) { encoder.forward_parallel(batch); }

            auto sentence_embedding = m_mean_pool.forward(m_io_buffer_shared->buffer1, seq_len);

            logging::print_matrix(sentence_embedding, "mean pool o/p");
            return {};
        }

        auto transformer::get_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            const std::size_t seq_len = tokens.size();
            m_token_embedding.apply(tokens, m_io_buffer_shared->buffer1);

            m_position_embedding.forward(m_io_buffer_shared->buffer1, batch);

            m_segment_embedding.forward(m_io_buffer_shared->buffer1, batch, seq_len);

            m_embedding_norm.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            for (auto& encoder : m_encoders) { encoder.forward_parallel(batch); }

            auto sentence_embedding = m_mean_pool.forward(m_io_buffer_shared->buffer1, seq_len);

            return sentence_embedding;
        }

        void transformer::reset()
        {
            if (auto first_error =
                    status::check_error((*m_io_buffer_shared).reset(), m_encoders[0].reset()))
            {
                std::println("{}", first_error->message());
            }
            for (auto& encoder : m_encoders)
            {
                if (auto first_error = status::check_error(encoder.reset_kv_cache()))
                {
                    std::println("{}", first_error->message());
                }
            }

            std::println("Buffers reset!");
        }

        auto transformer::validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool
        {
            auto buffer_sz = get_env_size("KAI_BUFFER_IN_SZ", 128);

            if (token_ids.size() > *buffer_sz)
            {
                LOG_ERROR("Input size {} exceeds limit {}", token_ids.size(), *buffer_sz);

                return false;
            }

            return true;
        }
    } // namespace allMiniLM
} // namespace model
