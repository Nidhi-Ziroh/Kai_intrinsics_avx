#include "weights.hpp"

#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"

#include <cstddef>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    auto linear_weights::construct(
        basic::matrix<__bf16, row_major>& weight_matrix,
        basic::matrix<__bf16, row_major>& bias_matrix) noexcept
        -> std::expected<linear_weights, status::error>
    {
        auto weight_tiled_ = matrix_type::construct_from(
            weight_matrix,
            weight_matrix.rows(),
            model_planner::partition::node_tiling::sz_x_col_N,
            0);

        if (!weight_tiled_) { return std::unexpected(weight_tiled_.error()); }
        auto& weight_tiled = *weight_tiled_;
        auto amx_rhs       = amx::rhs::matrix_view{ weight_tiled.view() };
        amx_rhs.align();

        auto bias_tiled_ = matrix_type::construct_from(
            bias_matrix,
            1,
            model_planner::partition::node_tiling::sz_x_col_N,
            0);
        if (!bias_tiled_) { return std::unexpected(bias_tiled_.error()); }

        auto bias_fp32_tiled_ = matrix_type_fp32::construct(
            1,
            bias_matrix.cols(),
            1,
            model_planner::partition::node_tiling::sz_x_col_N,
            0);
        if (!bias_fp32_tiled_) { return std::unexpected(bias_fp32_tiled_.error()); }

        auto& bias_tiled      = *bias_tiled_;
        auto& bias_fp32_tiled = *bias_fp32_tiled_;

        auto bias_row_bf16 = bias_tiled.ith_row(0);
        auto bias_row_fp32 = bias_fp32_tiled.ith_row(0);
        for (std::size_t chunk_idx = 0; chunk_idx < bias_row_bf16.chunk_count(); ++chunk_idx)
        {
            kernel::bf16_to_fp32(
                bias_row_bf16.chunk(chunk_idx),
                bias_row_fp32.chunk(chunk_idx));
        }

        std::vector<matrix_type> weight_vec;
        std::vector<matrix_type> bias_vec;
        std::vector<matrix_type_fp32> bias_fp32_vec;
        weight_vec.emplace_back(std::move(weight_tiled));
        bias_vec.emplace_back(std::move(bias_tiled));
        bias_fp32_vec.emplace_back(std::move(bias_fp32_tiled));

        return linear_weights(
            std::move(weight_vec),
            std::move(bias_vec),
            std::move(bias_fp32_vec));
    }

    auto linear_weights::construct_without_bias(
        basic::matrix<__bf16, row_major>& weight_matrix) noexcept
        -> std::expected<linear_weights, status::error>
    {
        namespace stdrv = std::ranges::views;

        auto weight_splits =
            *split_matrix_vertically(weight_matrix, model_planner::get_input_x_node_ids());

        std::vector<matrix_type> weight_vec;

        weight_vec.reserve(weight_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, weight_splits.size()))
        {
            auto weight_tiled_ = matrix_type::construct_from(
                weight_splits[i],
                weight_splits[i].rows(),
                model_planner::partition::core_tiling::sz_w3_col_tile,
                weight_splits[i].node_id());

            if (!weight_tiled_) { return std::unexpected(weight_tiled_.error()); }

            auto& weight_tiled = *weight_tiled_;

            auto amx_rhs = amx::rhs::matrix_view{ weight_tiled.view() };

            amx_rhs.align();

            weight_vec.emplace_back(std::move(weight_tiled));
        }

        return linear_weights(std::move(weight_vec));
    }

} // namespace weights
