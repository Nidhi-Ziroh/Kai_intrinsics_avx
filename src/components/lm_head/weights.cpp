#include "weights.hpp"
#include "core/error/error.hpp"
#include "core/kernel/pack_b.hpp"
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

    auto lm_head_weights::construct(const basic::matrix<__bf16, row_major>& w1)
        -> std::expected<lm_head_weights, status::error>
    {
        namespace stdrv = std::ranges::views;
        if (model_planner::partition::node_tiling::sz_lm_w1_col_tile % 16 != 0)
        {
            model_planner::partition::node_tiling::sz_lm_w1_col_tile =
                ceil_divide(model_planner::partition::node_tiling::sz_lm_w1_col_tile, 16) * 16;
        }

        std::vector<basic::matrix<__bf16, row_major, std::vector, numa_allocator<__bf16>>>
            w1_splits;

        if (w1.cols() % 16 != 0)
        {
            auto lm_weight = basic::matrix<__bf16, row_major>::construct(
                w1.rows(),
                model_planner::partition::node_tiling::sz_lm_w1_col_tile *
                    model_planner::partition::lm_w1_parts);
            for (size_t r = 0; r < w1.rows(); ++r)
            {
                std::memcpy(
                    lm_weight->data_handle() + (r * lm_weight->cols()),
                    w1.data_handle() + (r * w1.cols()),
                    w1.cols() * sizeof(__bf16));
            }
            w1_splits =
                *split_matrix_vertically(lm_weight.value(), model_planner::get_lm_w1_ids());
        }
        else
        {
            w1_splits = *split_matrix_vertically(w1, model_planner::get_lm_w1_ids());
        }

        std::vector<matrix_type> w1_vec;
        w1_vec.reserve(w1_splits.size());

        for (auto i : stdrv::iota(std::size_t{}, w1_splits.size()))
        {
            auto w1_tiled_ = matrix_type::construct_from(
                w1_splits[i],
                w1_splits[i].rows(),
                model_planner::partition::core_tiling::sz_lm_w1_col_tile);
            auto& w1_tiled = *w1_tiled_;
            kernel::pack_b(w1_tiled);
            w1_vec.emplace_back(std::move(w1_tiled));
        }
        // One padded weight part per NUMA node on nodes 0-3
        // (forward_next_parallel_padded); skip off the 4-node layout —
        // single-node machines have no nodes 1-3 to allocate on.
        std::vector<tiled::row_row_major_numa_bf16> w1_vec_padded;
        if (model_planner::partition::nodes == 4)
        {
            w1_vec_padded.reserve(4);
            for (std::size_t i = 0; i < 4; i++)
            {
                auto w1_tiled_ = tiled::row_row_major_numa_bf16::construct(
                    w1_splits[0].rows(),
                    38016,
                    w1_splits[0].rows(),
                    1584,
                    i);
                auto& w1_tiled = *w1_tiled_;
                kernel::pack_b(w1_tiled);
                w1_vec_padded.emplace_back(std::move(w1_tiled));
            }
        }

        return lm_head_weights{ std::move(w1_vec), std::move(w1_vec_padded), w1.cols() };
    }

} // namespace weights
