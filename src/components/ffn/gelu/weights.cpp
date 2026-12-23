#include "weights.hpp"
#include "core/error/error.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    auto ffn_gelu_weights::construct(
        basic::matrix<__bf16, row_major>& w1,
        basic::matrix<__bf16, row_major>& w2,
        basic::matrix<__bf16, row_major>& b1,
        basic::matrix<__bf16, row_major>& b2) noexcept
        -> std::expected<ffn_gelu_weights, status::error>
    {
        namespace stdrv = std::ranges::views;

        auto w1_splits = *split_matrix_vertically(w1, model_planner::get_ffn_w1_node_ids());
        auto w2_splits = *split_matrix_vertically(w2, model_planner::get_ffn_w2_node_ids());

        std::vector<matrix_type> w1_vec;
        std::vector<matrix_type> w2_vec;

        w1_vec.reserve(w1_splits.size());
        w2_vec.reserve(w2_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, w1_splits.size()))
        {
            auto tiled_ = matrix_type::construct_from(
                w1_splits[i],
                w1_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w1_col_tile);

            amx::rhs::matrix_view{ tiled_->view() }.align();
            w1_vec.emplace_back(std::move(*tiled_));
        }

        for (auto i : stdrv::iota(std::size_t{}, w2_splits.size()))
        {
            auto tiled_ = matrix_type::construct_from(
                w2_splits[i],
                w2_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w3_col_tile);

            amx::rhs::matrix_view{ tiled_->view() }.align();
            w2_vec.emplace_back(std::move(*tiled_));
        }

        auto b1_bf16_splits =
            *split_matrix_vertically(b1, model_planner::get_ffn_w1_node_ids());

        auto b2_bf16_splits =
            *split_matrix_vertically(b2, model_planner::get_ffn_w2_node_ids());
        std::vector<matrix_type> bias_w1_vec;
        std::vector<matrix_type> bias_w2_vec;

        bias_w1_vec.reserve(b1_bf16_splits.size());
        bias_w2_vec.reserve(b2_bf16_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, b1_bf16_splits.size()))
        {
            auto tiled_ = matrix_type::construct_from(
                b1_bf16_splits[i],
                b1_bf16_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w1_col_tile);

            if (!tiled_)
            {
                return std::unexpected(
                    status::error::construct(
                        status::error_code::invalid_operation,
                        "FFN GELU bias_w1 bf16 tiling failed"));
            }

            bias_w1_vec.emplace_back(std::move(*tiled_));
        }

        for (auto i : stdrv::iota(std::size_t{}, b2_bf16_splits.size()))
        {
            auto tiled_ = matrix_type::construct_from(
                b2_bf16_splits[i],
                b2_bf16_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w3_col_tile);

            if (!tiled_)
            {
                return std::unexpected(
                    status::error::construct(
                        status::error_code::invalid_operation,
                        "FFN GELU bias_w2 bf16 tiling failed"));
            }

            bias_w2_vec.emplace_back(std::move(*tiled_));
        }

        auto b1_f32_state = basic::matrix<float, row_major>::construct(1, b1.cols());
        auto b2_f32_state = basic::matrix<float, row_major>::construct(1, b2.cols());

        if (!b1_f32_state || !b2_f32_state)
        {
            return std::unexpected(
                status::error::construct(
                    status::error_code::invalid_operation,
                    "FFN GELU bias fp32 allocation failed"));
        }

        auto b1_f32 = std::move(*b1_f32_state);
        auto b2_f32 = std::move(*b2_f32_state);

        // bf16 -> float conversion
        for (std::size_t i = 0; i < b1.cols(); ++i)
        {
            b1_f32.data()[i] = static_cast<float>(b1.data()[i]);
        }

        for (std::size_t i = 0; i < b2.cols(); ++i)
        {
            b2_f32.data()[i] = static_cast<float>(b2.data()[i]);
        }

        auto b1_fp32_splits =
            *split_matrix_vertically(b1_f32, model_planner::get_ffn_w1_node_ids());

        auto b2_fp32_splits =
            *split_matrix_vertically(b2_f32, model_planner::get_ffn_w2_node_ids());

        std::vector<matrix_type_fp32> bias_w1_fp32_vec;
        std::vector<matrix_type_fp32> bias_w2_fp32_vec;

        bias_w1_fp32_vec.reserve(b1_fp32_splits.size());
        bias_w2_fp32_vec.reserve(b2_fp32_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, b1_fp32_splits.size()))
        {
            auto tiled_ = matrix_type_fp32::construct_from(
                b1_fp32_splits[i],
                b1_fp32_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w1_col_tile);

            if (!tiled_)
            {
                return std::unexpected(
                    status::error::construct(
                        status::error_code::invalid_operation,
                        "FFN GELU bias_w1 fp32 tiling failed"));
            }

            bias_w1_fp32_vec.emplace_back(std::move(*tiled_));
        }

        for (auto i : stdrv::iota(std::size_t{}, b2_fp32_splits.size()))
        {
            auto tiled_ = matrix_type_fp32::construct_from(
                b2_fp32_splits[i],
                b2_fp32_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w3_col_tile);

            if (!tiled_)
            {
                return std::unexpected(
                    status::error::construct(
                        status::error_code::invalid_operation,
                        "FFN GELU bias_w2 fp32 tiling failed"));
            }

            bias_w2_fp32_vec.emplace_back(std::move(*tiled_));
        }

        return ffn_gelu_weights(
            std::move(w1_vec),
            std::move(w2_vec),
            std::move(bias_w1_vec),
            std::move(bias_w2_vec),
            std::move(bias_w1_fp32_vec),
            std::move(bias_w2_fp32_vec));
    }
} // namespace weights
