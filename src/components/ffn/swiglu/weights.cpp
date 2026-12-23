#include "weights.hpp"
#include "core/error/error.hpp"
#include "core/kernel/pack_b.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"
#include <cstddef>
#include <cstring>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace weights {

    auto ffn_weights::construct(matrix_type w1, matrix_type w2, matrix_type w3) noexcept
        -> std::expected<ffn_weights, status::error>
    {
        auto amx_rhs = amx::rhs::matrix_view{ w1.view() };
        amx_rhs.align();
        amx_rhs = amx::rhs::matrix_view{ w2.view() };
        amx_rhs.align();
        amx_rhs = amx::rhs::matrix_view{ w3.view() };
        amx_rhs.align();
        std::vector<matrix_type> w1_vec;
        w1_vec.reserve(1);
        w1_vec.emplace_back(std::move(w1));
        std::vector<matrix_type> w2_vec;
        w2_vec.reserve(1);
        w2_vec.emplace_back(std::move(w2));
        std::vector<matrix_type> w3_vec;
        w3_vec.reserve(1);
        w3_vec.emplace_back(std::move(w3));
        return ffn_weights(std::move(w1_vec), std::move(w2_vec), std::move(w3_vec));
    }

    namespace {

        using split_matrix = basic::row_major_numa_bf16;
        using matrix_type  = ffn_weights::matrix_type;

        struct bf16_weight_set
        {
            std::vector<matrix_type> w1;
            std::vector<matrix_type> w2;
            std::vector<matrix_type> w3;
        };

        auto p_build_bf16_weights(
            std::vector<split_matrix>& w1_splits,
            std::vector<split_matrix>& w2_splits,
            std::vector<split_matrix>& w3_splits) -> bf16_weight_set
        {
            namespace stdrv = std::ranges::views;

            std::vector<matrix_type> w1_vec;
            std::vector<matrix_type> w2_vec;
            std::vector<matrix_type> w3_vec;
            w1_vec.reserve(w1_splits.size());
            w2_vec.reserve(w2_splits.size());
            w3_vec.reserve(w3_splits.size());

            for (auto i : stdrv::iota(std::size_t{}, w1_splits.size()))
            {
                auto w1_tiled_ = matrix_type::construct_from(
                    w1_splits[i],
                    w1_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_w1_col_tile,
                    w1_splits[i].node_id());
                auto& w1_tiled = *w1_tiled_;
                kernel::pack_b(w1_tiled);
                w1_vec.emplace_back(std::move(w1_tiled));
            }
            for (auto i : stdrv::iota(std::size_t{}, w2_splits.size()))
            {
                auto w2_tiled_ = matrix_type::construct_from(
                    w2_splits[i],
                    w2_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_w2_col_tile,
                    w2_splits[i].node_id());
                auto& w2_tiled = *w2_tiled_;
                kernel::pack_b(w2_tiled);
                w2_vec.emplace_back(std::move(w2_tiled));
            }
            for (auto i : stdrv::iota(std::size_t{}, w3_splits.size()))
            {
                auto w3_tiled_ = matrix_type::construct_from(
                    w3_splits[i],
                    w3_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_w3_col_tile,
                    w3_splits[i].node_id());
                auto& w3_tiled = *w3_tiled_;
                kernel::pack_b(w3_tiled);
                w3_vec.emplace_back(std::move(w3_tiled));
            }

            return bf16_weight_set{ std::move(w1_vec), std::move(w2_vec), std::move(w3_vec) };
        }

    } // namespace

    auto ffn_weights::construct(
        basic::matrix<__bf16, row_major>& w1,
        basic::matrix<__bf16, row_major>& w2,
        basic::matrix<__bf16, row_major>& w3) noexcept -> std::expected<ffn_weights, status::error>
    {
        auto w1_splits = *split_matrix_vertically(w1, model_planner::get_ffn_w1_node_ids());
        auto w2_splits = *split_matrix_vertically(w2, model_planner::get_ffn_w2_node_ids());
        auto w3_splits = *split_matrix_vertically(w3, model_planner::get_ffn_w3_node_ids());

        auto bf16 = p_build_bf16_weights(w1_splits, w2_splits, w3_splits);
        return ffn_weights(std::move(bf16.w1), std::move(bf16.w2), std::move(bf16.w3));
    }

} // namespace weights
