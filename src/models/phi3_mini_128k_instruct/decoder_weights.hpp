#pragma once

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "hf_weights.hpp"

#include "core/matrices/tiled/matrix.hpp"
#include <cmath>
#include <cstddef>
#include <expected>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace phi3_mini_128k_instruct {
        struct attention_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type q_wts;
            matrix_type k_wts;
            matrix_type v_wts;
            matrix_type wo;

            attention_weights(
                matrix_type combined_qkv_wts,
                basic::matrix<value_type, row_major> wo_trans);

            static auto construct(
                basic::matrix<value_type, row_major> combined_qkv_wts,
                basic::matrix<value_type, row_major> wo_trans) -> attention_weights
            {
                return attention_weights{ std::move(combined_qkv_wts), std::move(wo_trans) };
            }
        };

        struct linear_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type w1;
            matrix_type w2;
            matrix_type w3;

            linear_weights(matrix_type w1, matrix_type w2, matrix_type w3)
                : w1(std::move(w1)), w2(std::move(w2)), w3(std::move(w3))
            {
            }

            static auto construct(matrix_type w1, matrix_type w2, matrix_type w3) -> linear_weights
            {
                return linear_weights{ std::move(w1), std::move(w2), std::move(w3) };
            }
        };

        struct block_layer_weights
        {
            std::vector<__bf16> input_layernorm;
            std::vector<__bf16> post_attention_layernorm;
            attention_weights attention_wts;
            linear_weights linear_wts;

            block_layer_weights(
                std::vector<__bf16> input_layernorm,
                std::vector<__bf16> post_attention_layernorm,
                attention_weights attention_wts,
                linear_weights linear_wts) noexcept
                : input_layernorm(std::move(input_layernorm)),
                  post_attention_layernorm(std::move(post_attention_layernorm)),
                  attention_wts(std::move(attention_wts)),
                  linear_wts(std::move(linear_wts))
            {
            }

            static auto construct(
                std::vector<__bf16> input_layernorm,
                std::vector<__bf16> post_attention_layernorm,
                attention_weights attention_wts,
                linear_weights linear_wts) noexcept -> block_layer_weights
            {
                return block_layer_weights{ std::move(input_layernorm),
                                            std::move(post_attention_layernorm),
                                            std::move(attention_wts),
                                            std::move(linear_wts) };
            }
        };

        struct decoder_weights
        {
            using value_type = __bf16;

            static auto construct(
                model::phi3_mini_128k_instruct::hf_weights hf_wt,
                configs::model_config& config) -> std::expected<decoder_weights, status::error>;

            decoder_weights(
                model::phi3_mini_128k_instruct::hf_weights hf_wt,
                std::vector<std::optional<block_layer_weights>> layer_wt);

            tiled::matrix<__bf16, row_major, row_major> embedding_weights;
            basic::matrix<__bf16, row_major> lm_head;
            std::vector<__bf16> final_norm;
            std::vector<std::optional<block_layer_weights>> layer_wts;
        };
    } // namespace phi3_mini_128k_instruct
} // namespace model