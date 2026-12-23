#pragma once

#include "components/classification_head/classification_head.hpp"
#include "components/classification_head/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/absolute_embedding.hpp"
#include "components/embedding/class_token_embedding.hpp"
#include "components/embedding/patch_embedding.hpp"
#include "components/image_preprocessing/preprocessing.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "runtime/logits_params.hpp"

#include "encoder.hpp"
#include "hf_weights.hpp"

#include <cstddef>
#include <expected>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace vit_base {

        class transformer
        {
            using value_type  = __bf16;
            using matrix_type = tiled::row_row_major_numa_bf16;

        public:
            static auto construct(configs::model_config& model_config, hf_weights hf_wts) noexcept
                -> std::expected<transformer, status::error>;

            auto
            forward(const std::vector<float>& input_value, configs::batch_config& batch) noexcept
                -> configs::prediction;

            auto
            get_logits(const std::vector<float>& input_value, configs::batch_config& batch) noexcept
                -> basic::matrix<float, row_major>;
            void reset();

            auto validate_input_size(const std::vector<float>& token_ids) const -> bool;

        private:
            transformer(
                configs::model_config config,
                component::patch_embed patch_embed,
                cls_token cls_token,
                component::absolute pos_embed,
                std::vector<encoder> encoders,
                component::layer_norm final_ln,
                component::classification_head classifier,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared) noexcept
                : m_config{ std::move(config) },
                  m_patch_embed(std::move(patch_embed)),
                  m_cls_token(std::move(cls_token)),
                  m_pos_embed(std::move(pos_embed)),
                  m_encoders{ std::move(encoders) },
                  m_final_ln(std::move(final_ln)),
                  m_classifier(std::move(classifier)),
                  m_io_buffer_shared(std::move(io_buffer_shared))
            {
            }

            configs::model_config m_config;
            component::patch_embed m_patch_embed;

            cls_token m_cls_token;
            component::absolute m_pos_embed;

            std::vector<encoder> m_encoders;

            component::layer_norm m_final_ln;
            component::classification_head m_classifier;

            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;

            bool m_inference_in_progress{};
        };
    } // namespace vit_base
} // namespace model
