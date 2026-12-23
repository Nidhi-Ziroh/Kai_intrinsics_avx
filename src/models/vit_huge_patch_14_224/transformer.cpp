#include "transformer.hpp"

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
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"
#include "encoder.hpp"
#include "hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <utility>
#include <vector>

namespace model {
    namespace vit_huge {
        auto transformer::construct(configs::model_config& model_config, hf_weights hf_wts) noexcept
            -> std::expected<transformer, status::error>
        {
            auto io_buffer = buffer::io_buffer::construct();
            if (auto err = status::check_error(io_buffer)) { return err->propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto patch_matrix = std::move(hf_wts.patch_proj_weight.value());
            auto patch        = model_config.patch_size().value_or(16);
            auto img          = model_config.image_size().value();
            auto patch_tile   = [&]()
            {
                const std::size_t C          = model_config.num_channels().value_or(3);
                const std::size_t patch_cols = patch * patch;

                return tiled::row_row_major_numa_bf16::construct_from(patch_matrix, C, patch_cols);
            }();
            auto patch_block = component::patch_embed::construct(
                std::move(*patch_tile),
                std::move(hf_wts.patch_proj_bias.value()));
            if (auto err = status::check_error(patch_block)) { return err->propagate(); }

            auto cls_matrix = std::move(hf_wts.cls_token.value());
            auto cls_tile   = tiled::row_row_major_numa_bf16::construct_from(
                cls_matrix,
                cls_matrix.rows(),
                cls_matrix.cols());
            auto cls_block = cls_token::construct(std::move(*cls_tile));
            if (!cls_block) { return cls_block.error().propagate(); }

            auto pos_matrix = std::move(hf_wts.position_embeddings.value());
            auto pos_tile   = tiled::row_row_major_numa_bf16::construct_from(
                pos_matrix,
                pos_matrix.rows(),
                pos_matrix.cols());
            auto pos_block = component::absolute::construct(std::move(*pos_tile));
            if (!pos_block) { return pos_block.error().propagate(); }

            auto layernorm_buffer = buffer::layernorm_buffer::construct(model_config);
            if (auto err = status::check_error(layernorm_buffer)) { return err->propagate(); }
            auto layernorm_buffer_shared =
                std::make_shared<buffer::layernorm_buffer>(*layernorm_buffer);

            auto gqa_buffer = buffer::gqa_buffer::construct(model_config);
            if (auto err = status::check_error(gqa_buffer)) { return err->propagate(); }
            auto gqa_buffer_shared = std::make_shared<buffer::gqa_buffer>(std::move(*gqa_buffer));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_buffer_shared = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            std::vector<model::vit_huge::encoder> encoders;
            encoders.reserve(model_config.num_blocks());

            {
                std::vector<std::vector<encoder>> encoder_layers(model_config.num_blocks());

                for (std::size_t i = 0; i < model_config.num_blocks(); ++i)
                {
                    encoder_layers.at(i).emplace_back(
                        encoder::construct(
                            model_config,
                            layernorm_buffer_shared,
                            gqa_buffer_shared,
                            ffn_buffer_shared,
                            io_buffer_shared,
                            hf_wts.encoders.at(i).value()));
                }

                for (auto& layer : encoder_layers)
                {
                    encoders.insert(
                        encoders.end(),
                        std::make_move_iterator(layer.begin()),
                        std::make_move_iterator(layer.end()));
                }
            }

            auto final_ln_buffer = buffer::layernorm_buffer::construct(model_config);
            if (auto err = status::check_error(final_ln_buffer)) { return err->propagate(); }
            auto final_ln_buffer_shared =
                std::make_shared<buffer::layernorm_buffer>(*final_ln_buffer);

            auto final_ln = component::layer_norm::construct(
                model_config,
                final_ln_buffer_shared,
                std::move(hf_wts.final_ln_weight.value()),
                std::move(hf_wts.final_ln_bias.value()));

            auto classifier_buffer = buffer::lm_head_buffer::construct(model_config);
            if (auto err = status::check_error(classifier_buffer)) { return err->propagate(); }
            auto classifier_wts =
                weights::classification_head_weights::construct(hf_wts.classifier_weight.value());
            if (auto err = status::check_error(classifier_wts)) { return err->propagate(); }

            auto classifier_head = component::classification_head::construct(
                std::move(*classifier_wts),
                std::move(*classifier_buffer),
                hf_wts.classifier_bias.value());
            if (auto err = status::check_error(classifier_head)) { return err->propagate(); }

            auto t = transformer(
                model_config.clone(),
                std::move(*patch_block),
                std::move(*cls_block),
                std::move(*pos_block),
                std::move(encoders),
                std::move(final_ln),
                std::move(*classifier_head),
                std::move(io_buffer_shared));

            return t;
        }

        auto transformer::forward(
            const std::vector<float>& input_value,
            configs::batch_config& batch) noexcept -> configs::prediction
        {
            auto image_area = (m_config.image_size().value() * m_config.image_size().value());
            auto patch_area = (m_config.patch_size().value() * m_config.patch_size().value());
            auto input_matrix_rows = (image_area / patch_area) + 1;

            batch.add(
                configs::prompt_metadata::construct(
                    0,
                    input_matrix_rows,
                    input_matrix_rows - 1,
                    0,
                    512,
                    0,
                    512));

            const auto seq_len = input_matrix_rows;

            auto maybe_image = tiled::row_row_major_numa_bf16::construct(
                m_config.num_channels().value(),
                m_config.image_size().value() * m_config.image_size().value(),
                m_config.num_channels().value(),
                m_config.image_size().value());
            auto& image = *maybe_image;
            fp32_to_bf16(input_value, std::span<__bf16>(image.data().data(), input_value.size()));

            auto reordered = tiled::row_row_major_numa_bf16::construct(
                                 m_config.num_channels().value(),
                                 m_config.image_size().value() * m_config.image_size().value(),
                                 m_config.num_channels().value(),
                                 m_config.patch_size().value() * m_config.patch_size().value())
                                 .value();

            component::reorder_image::apply(reordered, image, m_config.patch_size().value());

            auto patch_out = tiled::row_row_major_numa_bf16::construct(
                                 m_config.context_len(),
                                 m_config.vector_dim(),
                                 m_config.context_len(),
                                 m_config.vector_dim())
                                 .value();

            m_patch_embed.apply(patch_out, reordered);

            const auto valid_rows = m_config.context_len();
            m_cls_token.forward_parallel(m_io_buffer_shared->buffer1, patch_out, valid_rows);

            m_pos_embed.forward(m_io_buffer_shared->buffer1, batch);

            std::size_t layer_idx = 0;
            for (auto& enc : m_encoders)
            {
                auto enc_out = enc.forward(batch);
                ++layer_idx;
            }

            m_final_ln.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            // logging::print_matrix(m_io_buffer_shared->buffer1[0], "After Final Layer Norm");
            // logging::print_matrix(m_io_buffer_shared->buffer1[1], "After Final Layer Norm");

            auto pred_class = m_classifier.forward_parallel(m_io_buffer_shared->buffer1[0]);

            const auto& result = pred_class.value();
            return configs::prediction{ .class_id = result.class_id, .confidence = result.confidence };
        }

        auto transformer::get_logits(
            const std::vector<float>& input_value,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
        {
            auto image_area = (m_config.image_size().value() * m_config.image_size().value());
            auto patch_area = (m_config.patch_size().value() * m_config.patch_size().value());
            auto input_matrix_rows = (image_area / patch_area) + 1;

            batch.add(
                configs::prompt_metadata::construct(
                    0,
                    input_matrix_rows,
                    input_matrix_rows - 1,
                    0,
                    512,
                    0,
                    512));

            const auto seq_len = input_matrix_rows;

            auto maybe_image = tiled::row_row_major_numa_bf16::construct(
                m_config.num_channels().value(),
                m_config.image_size().value() * m_config.image_size().value(),
                m_config.num_channels().value(),
                m_config.image_size().value());
            auto& image = *maybe_image;
            fp32_to_bf16(input_value, std::span<__bf16>(image.data().data(), input_value.size()));

            auto reordered = tiled::row_row_major_numa_bf16::construct(
                                 m_config.num_channels().value(),
                                 m_config.image_size().value() * m_config.image_size().value(),
                                 m_config.num_channels().value(),
                                 m_config.patch_size().value() * m_config.patch_size().value())
                                 .value();

            component::reorder_image::apply(reordered, image, m_config.patch_size().value());

            auto patch_out = tiled::row_row_major_numa_bf16::construct(
                                 m_config.context_len(),
                                 m_config.vector_dim(),
                                 m_config.context_len(),
                                 m_config.vector_dim())
                                 .value();

            m_patch_embed.apply(patch_out, reordered);

            const auto valid_rows = m_config.context_len();
            m_cls_token.forward_parallel(m_io_buffer_shared->buffer1, patch_out, valid_rows);

            m_pos_embed.forward(m_io_buffer_shared->buffer1, batch);

            std::size_t layer_idx = 0;
            for (auto& enc : m_encoders)
            {
                auto enc_out = enc.forward(batch);
                ++layer_idx;
            }

            m_final_ln.forward_parallel(
                m_io_buffer_shared->buffer1,
                m_io_buffer_shared->buffer1,
                batch);

            // logging::print_matrix(m_io_buffer_shared->buffer1[0], "After Final Layer Norm");
            // logging::print_matrix(m_io_buffer_shared->buffer1[1], "After Final Layer Norm");

            auto logits = m_classifier.get_logits(m_io_buffer_shared->buffer1[0]);

            return logits;
        }

        void transformer::reset()
        {
            m_inference_in_progress = false;
            if (auto first_error =
                    status::check_error((*m_io_buffer_shared).reset(), m_encoders[0].reset()))
            {
                std::println("{}", first_error->message());
            }
            for (auto& encoder : m_encoders)
            {
                if (auto first_error = status::check_error(encoder.reset()))
                {
                    std::println("{}", first_error->message());
                }
            }
            std::println("Buffers reset!");
        }

        auto transformer::validate_input_size(const std::vector<float>& token_ids) const -> bool
        {
            const auto expected_size = m_config.image_size().value() *
                                       m_config.image_size().value() *
                                       m_config.num_channels().value();

            if (token_ids.size() > expected_size)
            {
                LOG_ERROR(
                    "Image feature size {} exceeds limit {}",
                    token_ids.size(),
                    expected_size);

                return false;
            }

            return true;
        }
    } // namespace vit_huge
} // namespace model
