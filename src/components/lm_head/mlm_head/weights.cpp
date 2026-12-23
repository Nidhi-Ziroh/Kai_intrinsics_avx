#include "weights.hpp"
#include "core/error/error.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    auto mlm_head_weights::construct(
        const basic::matrix<__bf16, row_major>& w1,
        const basic::matrix<__bf16, row_major>& bias)
        -> std::expected<mlm_head_weights, status::error>
    {
        namespace stdrv = std::ranges::views;

        if (model_planner::partition::node_tiling::sz_lm_w1_col_tile % 16 != 0)
        {
            model_planner::partition::node_tiling::sz_lm_w1_col_tile =
                ceil_divide(model_planner::partition::node_tiling::sz_lm_w1_col_tile, 16) * 16;
        }

        std::vector<basic::matrix<__bf16, row_major, std::vector, numa_allocator<__bf16>>>
            w1_splits;

        std::vector<basic::matrix<__bf16, row_major, std::vector, numa_allocator<__bf16>>>
            bias_splits;

        if (w1.cols() % 16 != 0)
        {
            auto padded_cols = model_planner::partition::node_tiling::sz_lm_w1_col_tile *
                               model_planner::partition::lm_w1_parts;

            auto lm_weight =
                basic::matrix<__bf16, row_major>::construct(w1.rows(), padded_cols);

            if (!lm_weight.has_value()) { return std::unexpected(lm_weight.error()); }

            for (std::size_t row = 0; row < w1.rows(); ++row)
            {
                std::memcpy(
                    lm_weight->data_handle() + (row * lm_weight->cols()),
                    w1.data_handle() + (row * w1.cols()),
                    w1.cols() * sizeof(__bf16));
            }

            auto lm_bias = basic::matrix<__bf16, row_major>::construct(1, padded_cols);

            if (!lm_bias.has_value()) { return std::unexpected(lm_bias.error()); }

            std::memcpy(
                lm_bias->data_handle(),
                bias.data_handle(),
                bias.cols() * sizeof(__bf16));

            auto weight_split =
                split_matrix_vertically(lm_weight.value(), model_planner::get_lm_w1_ids());

            if (!weight_split.has_value()) { return std::unexpected(weight_split.error()); }

            auto bias_split =
                split_matrix_vertically(lm_bias.value(), model_planner::get_lm_w1_ids());

            if (!bias_split.has_value()) { return std::unexpected(bias_split.error()); }

            w1_splits = std::move(*weight_split);

            bias_splits = std::move(*bias_split);
        }
        else
        {
            auto weight_split = split_matrix_vertically(w1, model_planner::get_lm_w1_ids());

            if (!weight_split.has_value()) { return std::unexpected(weight_split.error()); }

            auto bias_split = split_matrix_vertically(bias, model_planner::get_lm_w1_ids());

            if (!bias_split.has_value()) { return std::unexpected(bias_split.error()); }

            w1_splits = std::move(*weight_split);

            bias_splits = std::move(*bias_split);
        }

        std::vector<std::size_t> actual_cols;

        actual_cols.reserve(w1_splits.size());

        std::vector<matrix_type> w1_vec;

        std::vector<matrix_type> bias_vec;

        w1_vec.reserve(w1_splits.size());

        bias_vec.reserve(bias_splits.size());

        for (auto idx : stdrv::iota(std::size_t{}, w1_splits.size()))
        {
            actual_cols.push_back(w1_splits[idx].cols());

            auto w1_tiled_ = matrix_type::construct_from(
                w1_splits[idx],
                w1_splits[idx].rows(),
                model_planner::partition::node_tiling::sz_lm_w1_col_tile);

            if (!w1_tiled_.has_value()) { return std::unexpected(w1_tiled_.error()); }

            auto& w1_tiled = *w1_tiled_;

            auto amx_rhs = amx::rhs::matrix_view{ w1_tiled.view() };

            amx_rhs.align();

            w1_vec.emplace_back(std::move(w1_tiled));
        }

        for (auto idx : stdrv::iota(std::size_t{}, bias_splits.size()))
        {
            auto bias_tiled_ = matrix_type::construct_from(
                bias_splits[idx],
                1,
                model_planner::partition::node_tiling::sz_lm_w1_col_tile);

            if (!bias_tiled_.has_value()) { return std::unexpected(bias_tiled_.error()); }

            auto& bias_tiled = *bias_tiled_;

            bias_vec.emplace_back(std::move(bias_tiled));
        }

        return mlm_head_weights{ std::move(w1_vec),
                                 std::move(bias_vec),
                                 std::move(actual_cols) };
    }

} // namespace weights
