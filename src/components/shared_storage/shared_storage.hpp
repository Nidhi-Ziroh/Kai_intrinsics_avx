#pragma once

#include "../config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <utility>
#include <vector>

namespace storage {
    struct rms_shared_storage
    {
        std::vector<float> intermediate_out;
        tiled::matrix<__bf16, row_major, row_major> rms_result;
        std::vector<__bf16> rms_result_next_token;

        static auto construct(const std::size_t vec_dim, const std::size_t batch_size)
            -> std::expected<rms_shared_storage, status::error>
        {
            auto rms_res = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                vec_dim,
                configs::dims::BLOCK_RMS_OUT_ROWS,
                configs::dims::BLOCK_RMS_OUT_COLS);
            if (!rms_res) { return rms_res.error().propagate(); }
            return rms_shared_storage{ std::vector<float>(vec_dim),
                                       std::move(*rms_res),
                                       std::vector<__bf16>(vec_dim) };
        }

        auto clone() const noexcept -> rms_shared_storage
        {
            return rms_shared_storage{ intermediate_out,
                                       rms_result.clone(),
                                       rms_result_next_token };
        }

    private:
        rms_shared_storage(
            std::vector<float> intermediate_out,
            tiled::matrix<__bf16, row_major, row_major> rms_result,
            std::vector<__bf16> rms_result_next_token)
            : intermediate_out(std::move(intermediate_out)),
              rms_result(std::move(rms_result)),
              rms_result_next_token(std::move(rms_result_next_token))
        {
        }
    };

    struct batchnorm1D_shared_storage
    {
        std::vector<float> mean;
        std::vector<float> variance;

        tiled::matrix<__bf16, row_major, row_major> batchnorm1D_result;
        std::vector<__bf16> batchnorm1D_result_next_token;

        static auto construct(
            const std::size_t channels,
            const std::size_t length,
            const std::size_t batch_size)
            -> std::expected<batchnorm1D_shared_storage, status::error>
        {
            const std::size_t feature_dim = channels * length;

            const std::size_t tile_r = std::min(configs::dims::BLOCK_NORM_OUT_ROWS, batch_size);
            const std::size_t tile_c = std::min(configs::dims::BLOCK_NORM_OUT_COLS, feature_dim);

            auto batchnorm_res = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                feature_dim,
                tile_r,
                tile_c);

            if (!batchnorm_res) { return batchnorm_res.error().propagate(); }

            return batchnorm1D_shared_storage{ std::vector<float>(channels),
                                               std::vector<float>(channels),
                                               std::move(*batchnorm_res),
                                               std::vector<__bf16>(feature_dim) };
        }

        auto clone() const noexcept -> batchnorm1D_shared_storage
        {
            return batchnorm1D_shared_storage{ mean,
                                               variance,
                                               batchnorm1D_result.clone(),
                                               batchnorm1D_result_next_token };
        }

    private:
        batchnorm1D_shared_storage(
            std::vector<float> mean,
            std::vector<float> variance,
            tiled::matrix<__bf16, row_major, row_major> batchnorm1D_result,
            std::vector<__bf16> batchnorm1D_result_next_token)
            : mean(std::move(mean)),
              variance(std::move(variance)),
              batchnorm1D_result(std::move(batchnorm1D_result)),
              batchnorm1D_result_next_token(std::move(batchnorm1D_result_next_token))
        {
        }
    };

    struct batchnorm2D_shared_storage
    {
        std::vector<float> mean;
        std::vector<float> variance;

        tiled::matrix<__bf16, row_major, row_major> batchnorm2D_result;
        std::vector<__bf16> batchnorm2D_result_next_token;

        static auto construct(
            std::size_t channels,
            std::size_t height,
            std::size_t width,
            std::size_t batch_size) -> std::expected<batchnorm2D_shared_storage, status::error>
        {
            const std::size_t length      = height * width;
            const std::size_t feature_dim = channels * length;

            const std::size_t tile_r = std::min(configs::dims::BLOCK_NORM_OUT_ROWS, batch_size);
            const std::size_t tile_c = std::min(configs::dims::BLOCK_NORM_OUT_COLS, feature_dim);

            auto batchnorm_res = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                feature_dim,
                tile_r,
                tile_c);

            if (!batchnorm_res) { return batchnorm_res.error().propagate(); }

            return batchnorm2D_shared_storage{ std::vector<float>(channels),
                                               std::vector<float>(channels),
                                               std::move(*batchnorm_res),
                                               std::vector<__bf16>(feature_dim) };
        }

        auto clone() const noexcept -> batchnorm2D_shared_storage
        {
            return batchnorm2D_shared_storage{ mean,
                                               variance,
                                               batchnorm2D_result.clone(),
                                               batchnorm2D_result_next_token };
        }

    private:
        batchnorm2D_shared_storage(
            std::vector<float> mean,
            std::vector<float> variance,
            tiled::matrix<__bf16, row_major, row_major> batchnorm2D_result,
            std::vector<__bf16> batchnorm2D_result_next_token)
            : mean(std::move(mean)),
              variance(std::move(variance)),
              batchnorm2D_result(std::move(batchnorm2D_result)),
              batchnorm2D_result_next_token(std::move(batchnorm2D_result_next_token))
        {
        }
    };

    struct std_scaling_shared_storage
    {
        std::vector<float> mean;
        std::vector<float> variance;
        tiled::matrix<__bf16, row_major, row_major> std_scaling_result;
        std::vector<__bf16> std_scaling_result_next_token;

        static auto construct(const std::size_t feature_dim, const std::size_t batch_size)
            -> std::expected<std_scaling_shared_storage, status::error>
        {
            // FIX: clamp tile sizes to valid limits
            const std::size_t tile_r = std::min(configs::dims::BLOCK_NORM_OUT_ROWS, batch_size);
            const std::size_t tile_c = std::min(configs::dims::BLOCK_NORM_OUT_COLS, feature_dim);

            auto std_scaling_res = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                feature_dim,
                tile_r,
                tile_c);

            if (!std_scaling_res) { return std_scaling_res.error().propagate(); }

            return std_scaling_shared_storage{ std::vector<float>(feature_dim),
                                               std::vector<float>(feature_dim),
                                               std::move(*std_scaling_res),
                                               std::vector<__bf16>(feature_dim) };
        }

        auto clone() const noexcept -> std_scaling_shared_storage
        {
            return std_scaling_shared_storage{ mean,
                                               variance,
                                               std_scaling_result.clone(),
                                               std_scaling_result_next_token };
        }

    private:
        std_scaling_shared_storage(
            std::vector<float> mean,
            std::vector<float> variance,
            tiled::matrix<__bf16, row_major, row_major> std_scaling_result,
            std::vector<__bf16> std_scaling_result_next_token)
            : mean(std::move(mean)),
              variance(std::move(variance)),
              std_scaling_result(std::move(std_scaling_result)),
              std_scaling_result_next_token(std::move(std_scaling_result_next_token))
        {
        }
    };

    struct layernorm_shared_storage
    {
        tiled::matrix<__bf16, row_major, row_major> layernorm_result;
        std::vector<__bf16> layernorm_result_next_token;

        static auto construct(
            const std::size_t sequence_length,
            const std::size_t dimension,
            const std::size_t batch_size) -> std::expected<layernorm_shared_storage, status::error>
        {
            const std::size_t feature_dim = sequence_length * dimension;

            const std::size_t tile_r = std::min(configs::dims::BLOCK_NORM_OUT_ROWS, batch_size);
            const std::size_t tile_c = std::min(configs::dims::BLOCK_NORM_OUT_COLS, feature_dim);

            auto ln_res = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                feature_dim,
                tile_r,
                tile_c);

            if (!ln_res) { return ln_res.error().propagate(); }

            return layernorm_shared_storage{ std::move(*ln_res), std::vector<__bf16>(feature_dim) };
        }

        auto clone() const noexcept -> layernorm_shared_storage
        {
            return layernorm_shared_storage{ layernorm_result.clone(),
                                             layernorm_result_next_token };
        }

    private:
        layernorm_shared_storage(
            tiled::matrix<__bf16, row_major, row_major> layernorm_result,
            std::vector<__bf16> layernorm_result_next_token)
            : layernorm_result(std::move(layernorm_result)),
              layernorm_result_next_token(std::move(layernorm_result_next_token))
        {
        }
    };

    struct groupnorm_shared_storage
    {
        tiled::matrix<__bf16, row_major, row_major> groupnorm_result;
        std::vector<__bf16> groupnorm_result_next_token;

        static auto construct(
            const std::size_t sequence_length,
            const std::size_t dimension,
            const std::size_t batch_size) -> std::expected<groupnorm_shared_storage, status::error>
        {
            const std::size_t feature_dim = sequence_length * dimension;

            const std::size_t tile_r = std::min(configs::dims::BLOCK_NORM_OUT_ROWS, batch_size);
            const std::size_t tile_c = std::min(configs::dims::BLOCK_NORM_OUT_COLS, feature_dim);

            auto gn_res = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                feature_dim,
                tile_r,
                tile_c);
            if (!gn_res) { return gn_res.error().propagate(); }

            return groupnorm_shared_storage{ std::move(*gn_res), std::vector<__bf16>(dimension) };
        }

        auto clone() const noexcept -> groupnorm_shared_storage
        {
            return groupnorm_shared_storage{ groupnorm_result.clone(),
                                             groupnorm_result_next_token };
        }

    private:
        groupnorm_shared_storage(
            tiled::matrix<__bf16, row_major, row_major> groupnorm_result,
            std::vector<__bf16> groupnorm_result_next_token)
            : groupnorm_result(std::move(groupnorm_result)),
              groupnorm_result_next_token(std::move(groupnorm_result_next_token))
        {
        }
    };

    struct ffn_shared_storage
    {
        std::vector<float> w1_out;
        std::vector<float> w2_out;
        std::vector<float> sigmoid;
        std::vector<__bf16> ele_mul_out_row_mat;
        std::vector<__bf16> w3_out_row_mat;

        std::size_t inner_dim{};

        tiled::matrix<__bf16, row_major, row_major> ele_mul_out;
        tiled::matrix<__bf16, row_major, row_major> w3_out;
        std::vector<__bf16> w3_out_next_token;
        basic::matrix<std::int8_t, row_major> x_mat_quant;
        std::vector<float> scaling_factors_x;
        basic::matrix<std::int8_t, row_major> ele_mul_out_quant;
        std::vector<float> scaling_factors_ele_mul_out;
        tiled::matrix<std::int8_t, row_major, row_major> x_mat_quant_tiled;
        tiled::matrix<std::int8_t, row_major, row_major> ele_out_quant_tiled;
        std::vector<float> scaling_factors_ele_out;

        static auto construct(
            const std::size_t inner_dim,
            const std::size_t vector_dim,
            const std::size_t batch_size) noexcept
            -> std::expected<ffn_shared_storage, status::error>
        {
            auto w1_out              = std::vector<float>(inner_dim);
            auto w2_out              = std::vector<float>(inner_dim);
            auto sigmoid             = std::vector<float>(inner_dim);
            auto ele_mul_out_row_mat = std::vector<__bf16>(inner_dim);
            auto w3_out_row_mat      = std::vector<__bf16>(vector_dim);

            auto elm_mul_out = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                inner_dim,
                configs::dims::BLOCK_FFN_W2_OUT_ROWS,
                configs::dims::BLOCK_FFN_W2_OUT_COLS);

            auto w3_out = tiled::matrix<__bf16, row_major, row_major>::construct(
                batch_size,
                vector_dim,
                configs::dims::BLOCK_FFN_W3_OUT_ROWS,
                configs::dims::BLOCK_FFN_W3_OUT_COLS);

            auto w3_out_net_token = std::vector<__bf16>(vector_dim);

            auto x_mat_quant = basic::matrix<std::int8_t, row_major>::construct(1, inner_dim);

            auto scaling_factors_x = std::vector<float>(batch_size);

            auto ele_mul_out_quant = basic::matrix<std::int8_t, row_major>::construct(1, inner_dim);

            auto scaling_factors_ele_mul_out = std::vector<float>(1);

            auto x_mat_quant_tiled = tiled::matrix<std::int8_t, row_major, row_major>::construct(
                batch_size,
                vector_dim,
                configs::dims::BLOCK_X_ROWS,
                configs::dims::BLOCK_X_COLS);

            auto ele_out_quant_tiled = tiled::matrix<std::int8_t, row_major, row_major>::construct(
                batch_size,
                inner_dim,
                configs::dims::BLOCK_FFN_W2_OUT_ROWS,
                configs::dims::BLOCK_FFN_W2_OUT_COLS);

            auto scaling_factors_ele_out = std::vector<float>(batch_size);

            if (auto first_err = status::check_error(
                    elm_mul_out,
                    w3_out,
                    x_mat_quant,
                    ele_mul_out_quant,
                    x_mat_quant_tiled,
                    ele_out_quant_tiled))
            {
                return first_err->propagate();
            }

            return ffn_shared_storage{ std::move(w1_out),
                                       std::move(w2_out),
                                       std::move(sigmoid),
                                       std::move(ele_mul_out_row_mat),
                                       std::move(w3_out_row_mat),
                                       inner_dim,
                                       std::move(*elm_mul_out),
                                       std::move(*w3_out),
                                       std::move(w3_out_net_token),
                                       std::move(*x_mat_quant),
                                       std::move(scaling_factors_x),
                                       std::move(*ele_mul_out_quant),
                                       std::move(scaling_factors_ele_mul_out),
                                       std::move(*x_mat_quant_tiled),
                                       std::move(*ele_out_quant_tiled),
                                       std::move(scaling_factors_ele_out) };
        }

        auto clone() const noexcept -> ffn_shared_storage
        {
            return ffn_shared_storage{ w1_out,
                                       w2_out,
                                       sigmoid,
                                       ele_mul_out_row_mat,
                                       w3_out_row_mat,
                                       inner_dim,
                                       ele_mul_out.clone(),
                                       w3_out.clone(),
                                       w3_out_next_token,
                                       x_mat_quant.clone(),
                                       scaling_factors_x,
                                       ele_mul_out_quant.clone(),
                                       scaling_factors_ele_mul_out,
                                       x_mat_quant_tiled.clone(),
                                       ele_out_quant_tiled.clone(),
                                       scaling_factors_ele_out };
        }

    private:
        ffn_shared_storage(
            std::vector<float> w1_out,
            std::vector<float> w2_out,
            std::vector<float> sigmoid,
            std::vector<__bf16> ele_mul_out_row_mat,
            std::vector<__bf16> w3_out_row_mat,
            std::size_t inner_dim,
            tiled::matrix<__bf16, row_major, row_major> ele_mul_out,
            tiled::matrix<__bf16, row_major, row_major> w3_out,
            std::vector<__bf16> w3_out_next_token,
            basic::matrix<std::int8_t, row_major> x_mat_quant,
            std::vector<float> scaling_factors_x,
            basic::matrix<std::int8_t, row_major> ele_mul_out_quant,
            std::vector<float> scaling_factors_ele_mul_out,
            tiled::matrix<std::int8_t, row_major, row_major> x_mat_quant_tiled,
            tiled::matrix<std::int8_t, row_major, row_major> ele_out_quant_tiled,
            std::vector<float> scaling_factors_ele_out)
            : w1_out(std::move(w1_out)),
              w2_out(std::move(w2_out)),
              sigmoid(std::move(sigmoid)),
              ele_mul_out_row_mat(std::move(ele_mul_out_row_mat)),
              w3_out_row_mat(std::move(w3_out_row_mat)),
              inner_dim(inner_dim),
              ele_mul_out(std::move(ele_mul_out)),
              w3_out(std::move(w3_out)),
              w3_out_next_token(std::move(w3_out_next_token)),
              x_mat_quant(std::move(x_mat_quant)),
              scaling_factors_x(std::move(scaling_factors_x)),
              ele_mul_out_quant(std::move(ele_mul_out_quant)),
              scaling_factors_ele_mul_out(std::move(scaling_factors_ele_mul_out)),
              x_mat_quant_tiled(std::move(x_mat_quant_tiled)),
              ele_out_quant_tiled(std::move(ele_out_quant_tiled)),
              scaling_factors_ele_out(std::move(scaling_factors_ele_out))
        {
        }
    };

    struct qkv
    {
        basic::matrix<__bf16, row_major> q;
        std::optional<basic::matrix<__bf16, row_major>> k;
        std::optional<basic::matrix<__bf16, row_major>> v;
    };

    struct mha_storage
    {
        using matrix_type = tiled::matrix<__bf16, row_major, row_major>;

        matrix_type xw_out;
        matrix_type wo_out;
        matrix_type merged_mha_out;

        std::vector<qkv> weight_qkv;

        static auto
        construct(const configs::model_config& mod_con, const std::size_t batch_size) noexcept
            -> std::expected<mha_storage, status::error>
        {
            const auto num_heads  = mod_con.num_heads();
            const auto vector_dim = mod_con.vector_dim();
            const auto group_size = mod_con.num_heads() / mod_con.num_kv_heads();
            const auto dk         = mod_con.dk();

            auto maybe_xw_out = matrix_type::construct(
                batch_size,
                vector_dim + ((dk * 2) * num_heads),
                configs::dims::BLOCK_XW_ROWS,
                configs::dims::BLOCK_XW_COLS);

            auto maybe_wo_out = matrix_type::construct(
                batch_size,
                vector_dim,
                configs::dims::BLOCK_WO_OUT_ROWS,
                configs::dims::BLOCK_WO_OUT_COLS);

            auto maybe_merged_mha_out = matrix_type::construct(
                batch_size,
                dk * num_heads,
                configs::dims::BLOCK_MHA_HEAD_ROWS,
                configs::dims::BLOCK_MHA_HEAD_COLS);

            if (auto err = status::check_error(maybe_xw_out, maybe_wo_out, maybe_merged_mha_out))
            {
                return err->propagate();
            }

            std::vector<qkv> wt_qkv;
            wt_qkv.reserve(num_heads);

            for (std::size_t hi = 0; hi < num_heads; ++hi)
            {
                const auto is_first_in_group = (hi % group_size) == 0;
                auto q_ = basic::matrix<__bf16, row_major>::construct(batch_size, dk);
                if (!q_) { return q_.error().propagate(); }
                auto q = std::move(*q_);
                auto k = std::optional<basic::matrix<__bf16, row_major>>{};
                auto v = std::optional<basic::matrix<__bf16, row_major>>{};
                if (is_first_in_group)
                {
                    auto k_ = basic::matrix<__bf16, row_major>::construct(batch_size, dk);
                    auto v_ = basic::matrix<__bf16, row_major>::construct(batch_size, dk);
                    if (auto err = status::check_error(k_, v_)) { return err->propagate(); }
                    k = std::move(*k_);
                    v = std::move(*v_);
                }
                wt_qkv.emplace_back(std::move(q), std::move(k), std::move(v));
            }
            return mha_storage{ std::move(*maybe_xw_out),
                                std::move(*maybe_wo_out),
                                std::move(*maybe_merged_mha_out),
                                std::move(wt_qkv) };
        }

    private:
        mha_storage(
            matrix_type xw_out,
            matrix_type wo_out,
            matrix_type merged_mha_out,
            std::vector<qkv> weight_qkv) noexcept
            : xw_out(std::move(xw_out)),
              wo_out(std::move(wo_out)),
              merged_mha_out(std::move(merged_mha_out)),
              weight_qkv(std::move(weight_qkv))
        {
        }
    };
} // namespace storage
