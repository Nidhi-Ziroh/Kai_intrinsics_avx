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
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "decoder.hpp"
#include "hf_weights.hpp"
#include "optimizer/utils.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <iostream>
#include <iterator>
#include <memory>
#include <print>
#include <utility>
#include <vector>

namespace model {
    namespace llama3_2 {

        class transformer
        {
            using value_type = __bf16;

        public:
            static auto
            construct(configs::model_config& model_config, model::llama3_2::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            auto
            forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto forward_next(const size_t token_id, configs::batch_config& batch) noexcept
                -> std::size_t;

            auto resize_for_next_token()
            {

                if (auto first_error = status::check_and_parse_error(
                        m_io_buffer_shared->resize_for_next_token_generation(),
                        m_decoders[0].resize_for_next_token_generation()))
                {
                }
            }

            auto is_eos(const std::size_t token_id) -> bool;

            auto reset()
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

            auto get_logits(
                const std::vector<std::size_t>& tokens,
                configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

            auto eos_token() const -> std::size_t { return *m_config->eos_ids().begin(); }

            auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
                -> std::size_t;

        private:
            transformer(
                const configs::model_config& config,
                std::vector<llama3_2::decoder> decoders,
                component::token_embed embedding,
                component::rms_norm final_norm,
                component::lm_head lm_head,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared)
                : m_config(&config),
                  m_embedding{ std::move(embedding) },
                  m_decoders{ std::move(decoders) },
                  m_final_norm{ std::move(final_norm) },
                  m_lm_head{ std::move(lm_head) },
                  m_io_buffer_shared{ std::move(io_buffer_shared) }
            {
            }

            const configs::model_config* m_config;
            component::token_embed m_embedding;
            std::vector<llama3_2::decoder> m_decoders;
            component::rms_norm m_final_norm;
            component::lm_head m_lm_head;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            bool m_inference_in_progress{};
        };
    } // namespace llama3_2
} // namespace model