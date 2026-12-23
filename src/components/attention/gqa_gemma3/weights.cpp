#include "weights.hpp"

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {
    auto gqa_weights_qknorm::construct(
        const configs::model_config& config,
        basic_matrix_type& query_weight,
        basic_matrix_type& key_weight,
        basic_matrix_type& value_weight,
        std::vector<value_type>& query_norm,
        std::vector<value_type>& key_norm,
        basic_matrix_type& output_weight) -> std::expected<gqa_weights_qknorm, status::error>
    {
        namespace stdrv = std::ranges::views;

        auto wk_splits =
            *split_matrix_vertically(key_weight, model_planner::get_attn_wkv_node_ids());

        auto wv_splits =
            *split_matrix_vertically(value_weight, model_planner::get_attn_wkv_node_ids());

        auto wq_splits =
            *split_matrix_vertically(query_weight, model_planner::get_attn_wq_node_ids());

        auto wo_splits =
            *split_matrix_vertically(output_weight, model_planner::get_attn_wo_node_ids());

        std::vector<matrix_type> wk_vec;
        std::vector<matrix_type> wv_vec;
        std::vector<matrix_type> wq_vec;
        std::vector<matrix_type> wo_vec;
        wk_vec.reserve(wk_splits.size());
        wv_vec.reserve(wv_splits.size());
        wq_vec.reserve(wq_splits.size());
        wo_vec.reserve(wo_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, wk_splits.size()))
        {
            auto wk_tiled_ = matrix_type::construct_from(
                wk_splits[i],
                wk_splits[i].rows(),
                model_planner::partition::core_tiling::sz_wkv_col_tile);
            auto& wk_tiled = *wk_tiled_;
            auto amx_rhs   = amx::rhs::matrix_view{ wk_tiled.view() };
            amx_rhs.align();
            wk_vec.emplace_back(std::move(wk_tiled));

            auto wv_tiled_ = matrix_type::construct_from(
                wv_splits[i],
                wv_splits[i].rows(),
                model_planner::partition::core_tiling::sz_wkv_col_tile);
            auto& wv_tiled = *wv_tiled_;
            amx_rhs        = amx::rhs::matrix_view{ wv_tiled.view() };
            amx_rhs.align();
            wv_vec.emplace_back(std::move(wv_tiled));
        }

        for (auto i : stdrv::iota(std::size_t{}, wq_splits.size()))
        {
            auto wq_tiled_ = matrix_type::construct_from(
                wq_splits[i],
                wq_splits[i].rows(),
                model_planner::partition::core_tiling::sz_wq_col_tile);
            auto& wq_tiled = *wq_tiled_;
            auto amx_rhs   = amx::rhs::matrix_view{ wq_tiled.view() };
            amx_rhs.align();
            wq_vec.emplace_back(std::move(wq_tiled));
        }

        for (auto i : stdrv::iota(std::size_t{}, wo_splits.size()))
        {
            auto wo_tiled_ = matrix_type::construct_from(
                wo_splits[i],
                model_planner::partition::core_tiling::sz_wo_row_tile,
                model_planner::partition::core_tiling::sz_wo_col_tile);
            auto& wo_tiled = *wo_tiled_;
            auto amx_rhs   = amx::rhs::matrix_view{ wo_tiled.view() };
            amx_rhs.align();
            wo_vec.emplace_back(std::move(wo_tiled));
        }
        return gqa_weights_qknorm(
            std::move(wq_vec),
            std::move(wk_vec),
            std::move(wv_vec),
            std::move(query_norm),
            std::move(key_norm),
            std::move(wo_vec));
    }
} // namespace weights
