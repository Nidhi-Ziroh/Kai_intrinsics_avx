#pragma once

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

        class transformer
        {
            using value_type = __bf16;
            using tiled_type = tiled::row_row_major_numa_bf16;
            using error_type = status::error;

        public:
            static auto
            construct(configs::model_config& model_config, model::allMiniLM::hf_weights hf_wts)
                -> std::expected<transformer, error_type>;

            [[deprecated("Use getlogits instead")]]
            auto
            forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::vector<std::size_t>;

            auto get_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;
            void reset();

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

        private:
            transformer(
                configs::model_config config,
                component::token_embed token_embedding,
                component::absolute position_embedding,
                component::segment segment_embedding,
                component::layer_norm embedding_norm,
                std::vector<encoder> encoders,
                component::mean_pooling mean_pool,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_config(std::move(config)),
                  m_token_embedding(std::move(token_embedding)),
                  m_position_embedding(std::move(position_embedding)),
                  m_segment_embedding(std::move(segment_embedding)),
                  m_embedding_norm(std::move(embedding_norm)),
                  m_encoders(std::move(encoders)),
                  m_mean_pool(mean_pool),
                  m_io_buffer_shared(std::move(io_buffer_shared))
            {
            }

            configs::model_config m_config;
            component::token_embed m_token_embedding;
            component::absolute m_position_embedding;
            component::segment m_segment_embedding;
            component::layer_norm m_embedding_norm;
            std::vector<encoder> m_encoders;
            component::mean_pooling m_mean_pool;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
        };

    } // namespace allMiniLM
} // namespace model