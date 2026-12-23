#include "decoder_weights.hpp"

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
        attention_weights::attention_weights(
            matrix_type combined_qkv_wts,
            basic::matrix<value_type, row_major> wo_trans)
            : q_wts(
                  matrix_type::construct(combined_qkv_wts.rows(), combined_qkv_wts.cols() / 3)
                      .value()),
              k_wts(
                  matrix_type::construct(combined_qkv_wts.rows(), combined_qkv_wts.cols() / 3)
                      .value()),
              v_wts(
                  matrix_type::construct(combined_qkv_wts.rows(), combined_qkv_wts.cols() / 3)
                      .value()),
              wo(std::move(wo_trans))
        {
            const std::size_t rows = combined_qkv_wts.rows();
            const std::size_t cols = combined_qkv_wts.cols();

            for (std::size_t i = 0; i < rows; ++i)
            {
                for (std::size_t j = 0; j < cols; ++j)
                {
                    if (j < (cols / 3)) { q_wts[i, j] = combined_qkv_wts[i, j]; }
                    else if (j < (2 * cols / 3))
                    {
                        k_wts[i, j - (cols / 3)] = combined_qkv_wts[i, j];
                    }
                    else
                    {
                        v_wts[i, j - (2 * cols / 3)] = combined_qkv_wts[i, j];
                    }
                }
            }
        }

        auto decoder_weights::construct(
            model::phi3_mini_128k_instruct::hf_weights hf_wt,
            configs::model_config& config) -> std::expected<decoder_weights, status::error>
        {
            if (!hf_wt.is_valid())
            {
                return status::error::construct(
                    status::error_code::empty_resourse,
                    "Final Layernorm Weight is Empty!");
            }
            const std::size_t layer = config.num_blocks();
            std::vector<std::optional<block_layer_weights>> layer_wts(layer);

#pragma omp parallel for schedule(static)
            for (std::size_t curr_layer = 0; curr_layer < layer; ++curr_layer)
            {
                auto& curr_hf_layer_wt = hf_wt.blocks[curr_layer];

                auto& curr_hf_attn_qkv = curr_hf_layer_wt.attn.qkv_proj_weight.value();
                // float inv_sqrt_dk      = 1.0F / std::sqrtf(static_cast<float>(config.dk()));
                // std::transform(
                //     curr_hf_attn_qkv.data().data(),
                //     curr_hf_attn_qkv.data().data() + config.vector_dim(),
                //     curr_hf_attn_qkv.data().data(),
                //     [inv_sqrt_dk](auto x) -> __bf16
                //     { return _mm_cvtness_sbh(_mm_cvtsbh_ss(x) * inv_sqrt_dk); });
                curr_hf_attn_qkv.transpose();
                auto& curr_hf_attn_o = curr_hf_layer_wt.attn.o_proj_weight.value();
                curr_hf_attn_o.transpose();
                auto curr_attn_wt = attention_weights::construct(
                    std::move(curr_hf_attn_qkv),
                    std::move(curr_hf_attn_o));

                auto& curr_linear_wt_w1_w2 =
                    curr_hf_layer_wt.mlp_weights.gate_up_proj_weight.value();
                auto& curr_linear_wt_w1_w2_data = curr_linear_wt_w1_w2.data();
                auto w1_w2_rows                 = curr_linear_wt_w1_w2.rows();
                auto w1_w2_cols                 = curr_linear_wt_w1_w2.cols();
                const std::size_t half          = (w1_w2_rows * w1_w2_cols) / 2;

                std::vector<__bf16> w1_data(
                    std::make_move_iterator(curr_linear_wt_w1_w2_data.begin()),
                    std::make_move_iterator(
                        curr_linear_wt_w1_w2_data.begin() + static_cast<std::ptrdiff_t>(half)));
                auto curr_linear_wt_w1 = *basic::matrix<__bf16, row_major>::construct_from(
                    w1_data,
                    w1_w2_rows / 2,
                    w1_w2_cols);

                std::vector<__bf16> w2_data(
                    std::make_move_iterator(
                        curr_linear_wt_w1_w2_data.begin() + static_cast<std::ptrdiff_t>(half)),
                    std::make_move_iterator(curr_linear_wt_w1_w2_data.end()));
                auto curr_linear_wt_w2 = *basic::matrix<__bf16, row_major>::construct_from(
                    w2_data,
                    w1_w2_rows / 2,
                    w1_w2_cols);

                curr_linear_wt_w1.transpose();
                curr_linear_wt_w2.transpose();

                auto& curr_linear_wt_w3 = curr_hf_layer_wt.mlp_weights.down_proj_weight.value();
                curr_linear_wt_w3.transpose();
                auto curr_linear_wt = linear_weights::construct(
                    std::move(curr_linear_wt_w1),
                    std::move(curr_linear_wt_w2),
                    std::move(curr_linear_wt_w3));

                auto curr_layer_weight = block_layer_weights::construct(
                    std::move(curr_hf_layer_wt.input_layernorm.weight.value()),
                    std::move(curr_hf_layer_wt.post_attn_layernorm.weight.value()),
                    std::move(curr_attn_wt),
                    std::move(curr_linear_wt));
                layer_wts[curr_layer].emplace(std::move(curr_layer_weight));
            }

            return decoder_weights(std::move(hf_wt), std::move(layer_wts));
        }

        decoder_weights::decoder_weights(
            model::phi3_mini_128k_instruct::hf_weights hf_wt,
            std::vector<std::optional<block_layer_weights>> layer_wt)
            : embedding_weights(*tiled::matrix<__bf16, row_major, row_major>::construct(
                  hf_wt.token_embedding->rows(),
                  hf_wt.token_embedding->cols(),
                  hf_wt.token_embedding->rows(),
                  hf_wt.token_embedding->cols())),
              lm_head(std::move(hf_wt.lm_head.value())),
              final_norm(std::move(hf_wt.final_layernorm.weight.value())),
              layer_wts(std::move(layer_wt))
        {
            auto tiled_embed_weight =
                *tiled::matrix<__bf16, row_major, row_major>::construct_from(
                    hf_wt.token_embedding.value(),
                    hf_wt.token_embedding->rows(),
                    hf_wt.token_embedding->cols());
            embedding_weights = std::move(tiled_embed_weight);
        }
    } // namespace phi3_mini_128k_instruct
} // namespace model
