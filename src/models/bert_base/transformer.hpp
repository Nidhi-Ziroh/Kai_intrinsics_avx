#pragma once

#include "components/activation/gelu.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/absolute_embedding.hpp"
#include "components/embedding/segment_embedding.hpp"
#include "components/embedding/token_embedding.hpp"
#include "components/linear/linear.hpp"
#include "components/linear/weights.hpp"
#include "components/lm_head/mlm_head/mlm_head.hpp"
#include "components/lm_head/mlm_head/weights.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "encoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/hardware_config.hpp"
#include "optimizer/utils.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace bert {

        class transformer
        {
            using value_type = __bf16;
            using tiled_type = tiled::row_row_major_numa_bf16;
            using error_type = status::error;

        public:
            static auto
            construct(configs::model_config& model_config, model::bert::hf_weights hf_wts)
                -> std::expected<transformer, error_type>;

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
                component::linear linear_layer,
                component::layer_norm mlm_norm,
                component::mlm_head mlm_head,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_config(std::move(config)),
                  m_token_embedding(std::move(token_embedding)),
                  m_position_embedding(std::move(position_embedding)),
                  m_segment_embedding(std::move(segment_embedding)),
                  m_embedding_norm(std::move(embedding_norm)),
                  m_encoders(std::move(encoders)),
                  m_linear(std::move(linear_layer)),
                  m_mlm_norm(std::move(mlm_norm)),
                  m_mlm_head(std::move(mlm_head)),
                  m_io_buffer_shared(std::move(io_buffer_shared))
            {
            }

            configs::model_config m_config;
            component::token_embed m_token_embedding;
            component::absolute m_position_embedding;
            component::segment m_segment_embedding;
            component::layer_norm m_embedding_norm;
            std::vector<encoder> m_encoders;
            component::linear m_linear;
            component::layer_norm m_mlm_norm;
            component::mlm_head m_mlm_head;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            bool m_inference_in_progress{ false };
        };

    } // namespace bert
} // namespace model
