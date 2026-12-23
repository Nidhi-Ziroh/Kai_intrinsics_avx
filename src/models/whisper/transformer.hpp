#pragma once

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
        class transformer
        {
        public:
            static auto construct(configs::model_config& model_config, whisper::hf_weights hf_wts)
                -> std::expected<transformer, status::error>;

            auto resize_for_next_token() -> void;

            //! Only works for audio less than 30 sec
            auto forward(const std::vector<float>& input, configs::batch_config& batch)
                -> std::size_t;

            auto forward_next(std::size_t token, configs::batch_config& batch) -> std::size_t;

            auto get_logits(const std::vector<float>& input, configs::batch_config& batch) noexcept
                -> basic::matrix<float, row_major>;

            void reset();

            auto is_eos(const std::size_t token_id) -> bool;

            auto eos_token() const -> std::size_t { return *m_config.eos_ids().begin(); }

            auto validate_input_size(const std::vector<float>& token_ids) const -> bool;

            auto validate_kv_cache(std::size_t requested_max_length) const -> std::size_t;

        private:
            explicit transformer(
                configs::model_config config,
                buffer::conv_buffer conv_buffer,
                std::shared_ptr<buffer::io_buffer> io_buffer_shared,
                component::whisper_conv1d conv1,
                component::whisper_conv1d conv2,
                component::absolute en_pos_embd,
                std::vector<encoder> enc,
                component::layer_norm enc_ln_norm,
                component::token_embed dec_token_emb,
                component::absolute dec_pos_emb,
                std::vector<decoder> dec,
                component::layer_norm dec_ln_norm,
                component::lm_head lm_head_block)
                : m_config(std::move(config)),
                  m_conv_buffer(std::move(conv_buffer)),
                  m_io_buffer_shared(std::move(io_buffer_shared)),
                  m_conv1(std::move(conv1)),
                  m_conv2(std::move(conv2)),
                  m_en_ln_pos_embd(std::move(en_pos_embd)),
                  m_encoder(std::move(enc)),
                  m_en_ln_norm(std::move(enc_ln_norm)),
                  m_dec_token_emb(std::move(dec_token_emb)),
                  m_dec_pos_emb(std::move(dec_pos_emb)),
                  m_decoder(std::move(dec)),
                  m_dec_ln_norm(std::move(dec_ln_norm)),
                  m_lm_head(std::move(lm_head_block))
            {
            }

            configs::model_config m_config;
            buffer::conv_buffer m_conv_buffer;
            std::shared_ptr<buffer::io_buffer> m_io_buffer_shared;
            component::whisper_conv1d m_conv1;
            component::whisper_conv1d m_conv2;
            component::absolute m_en_ln_pos_embd;
            std::vector<encoder> m_encoder;
            component::layer_norm m_en_ln_norm;

            component::token_embed m_dec_token_emb;
            component::absolute m_dec_pos_emb;
            std::vector<decoder> m_decoder;
            component::layer_norm m_dec_ln_norm;

            component::lm_head m_lm_head;
        };
    } // namespace whisper
} // namespace model