#pragma once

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
#include "core/matrices/matrix_logger.hpp"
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
        class transformer
        {
            using value_type = __bf16;

        public:
            static auto
            construct(configs::model_config& model_config, model::gemma2_2b_it::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            auto
            forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto forward_next(std::size_t token, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto resize_for_next_token()
            {
                if (auto first_error = status::check_and_parse_error(
                        m_io->resize_for_next_token_generation(),
                        m_decoders[0].resize_for_next_token_generation()))
                {
                }
            }

            /**
             * @brief checks if the end of end of token is reached
             */
            auto is_eos(const std::size_t token_id) -> bool;

            /**
             * @brief Resets decoder for next batch
             */
            void reset();

            static auto get_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

            auto eos_token() const -> std::size_t { return *m_config.eos_ids().begin(); }

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
                -> std::size_t;

        private:
            transformer(
                configs::model_config cfg,
                std::vector<model::gemma2_2b_it::decoder> decoders,
                component::token_embed embedding,
                component::rms_norm final_norm,
                component::lm_head lm_head,
                std::shared_ptr<buffer::io_buffer> io)
                : m_config(std::move(cfg)),
                  m_embedding(std::move(embedding)),
                  m_decoders(std::move(decoders)),
                  m_final_norm(std::move(final_norm)),
                  m_lm_head(std::move(lm_head)),
                  m_io(std::move(io))
            {
            }

            configs::model_config m_config;
            component::token_embed m_embedding;
            std::vector<model::gemma2_2b_it::decoder> m_decoders;
            component::rms_norm m_final_norm;
            component::lm_head m_lm_head;
            std::shared_ptr<buffer::io_buffer> m_io;
            bool m_inference_in_progress{};
            std::size_t m_optimization;
        };
    } // namespace gemma2_2b_it
} // namespace model