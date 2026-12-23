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

    auto classification_head_weights::construct(const basic::matrix<__bf16, row_major>& w1)
        -> std::expected<classification_head_weights, status::error>
    {
        namespace stdrv   = std::ranges::views;
        auto lm_head_cols = model_planner::partition::node_tiling::sz_lm_w1_col_tile;
        if (model_planner::partition::node_tiling::sz_lm_w1_col_tile % 16 != 0)
        {
            lm_head_cols =
                ceil_divide(model_planner::partition::node_tiling::sz_lm_w1_col_tile, 16) * 16;
        }

        auto w1_splits = *split_matrix_vertically(w1, model_planner::get_lm_w1_ids());

        std::vector<matrix_type> w1_vec;

        w1_vec.reserve(w1_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, w1_splits.size()))
        {
            const std::size_t logical_cols = w1_splits[i].cols();

            const std::size_t tile_cols = lm_head_cols;

            const std::size_t padded_cols =
                ((logical_cols + tile_cols - 1) / tile_cols) * tile_cols;

            auto w1_tiled_ = matrix_type::construct(
                w1_splits[i].rows(),
                padded_cols,
                w1_splits[i].rows(),
                tile_cols,
                w1_splits[i].node_id());

            if (!w1_tiled_) { return std::unexpected(w1_tiled_.error()); }

            auto& w1_tiled = *w1_tiled_;

            // ----------------------------------------------------------
            // copy logical rows
            // ----------------------------------------------------------

            for (std::size_t r = 0; r < w1_splits[i].rows(); ++r)
            {
                for (std::size_t c = 0; c < logical_cols; ++c)
                {
                    w1_tiled[r, c] = w1_splits[i][r, c];
                }
            }

            auto amx_rhs = amx::rhs::matrix_view{ w1_tiled.view() };

            amx_rhs.align();

            w1_vec.emplace_back(std::move(w1_tiled));
        }

        return classification_head_weights{ std::move(w1_vec) };
    }

} // namespace weights
