#include "weights.hpp"

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/kernel/pack_b.hpp"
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
    namespace {
        using matrix_type       = gqa_weights_gemma4::matrix_type;
        using basic_matrix_type = gqa_weights_gemma4::basic_matrix_type;

        template <class NodeIds>
        auto split_tile_align(
            basic_matrix_type& w,
            NodeIds node_ids,
            std::size_t row_tile_or_zero, 
            std::size_t col_tile) -> std::vector<matrix_type>
        {
            auto splits = *split_matrix_vertically(w, node_ids);
            std::vector<matrix_type> out;
            out.reserve(splits.size());
            for (auto i : std::ranges::views::iota(std::size_t{}, splits.size()))
            {
                const auto row_tile = row_tile_or_zero == 0 ? splits[i].rows() : row_tile_or_zero;
                auto tiled_ = matrix_type::construct_from(splits[i], row_tile, col_tile, splits[i].node_id());
                auto& tiled = *tiled_;
                kernel::pack_b(tiled);
                out.emplace_back(std::move(tiled));
            }
            return out;
        }
    } // namespace

    auto gqa_weights_gemma4::construct(
        const configs::model_config& /*config*/,
        basic_matrix_type& query_weight,
        basic_matrix_type* key_weight,
        basic_matrix_type* value_weight,
        std::vector<value_type>& query_norm,
        std::vector<value_type>* key_norm,
        basic_matrix_type& output_weight) -> std::expected<gqa_weights_gemma4, status::error>
    {
        const bool has_kv = key_weight != nullptr && value_weight != nullptr && key_norm != nullptr;

        std::vector<matrix_type> wk_vec;
        std::vector<matrix_type> wv_vec;
        std::vector<value_type> kn;
        if (has_kv)
        {
            wk_vec = split_tile_align(
                *key_weight,
                model_planner::get_attn_wkv_node_ids(),
                0,
                model_planner::partition::core_tiling::sz_wkv_col_tile);
            wv_vec = split_tile_align(
                *value_weight,
                model_planner::get_attn_wkv_node_ids(),
                0,
                model_planner::partition::core_tiling::sz_wkv_col_tile);
            kn = std::move(*key_norm);
        }

        auto wq_vec = split_tile_align(
            query_weight,
            model_planner::get_attn_wq_node_ids(),
            0,
            model_planner::partition::core_tiling::sz_wq_col_tile);

        auto wo_vec = split_tile_align(
            output_weight,
            model_planner::get_attn_wo_node_ids(),
            model_planner::partition::core_tiling::sz_wo_row_tile,
            model_planner::partition::core_tiling::sz_wo_col_tile);

        return gqa_weights_gemma4(
            std::move(wq_vec),
            std::move(wk_vec),
            std::move(wv_vec),
            std::move(query_norm),
            std::move(kn),
            std::move(wo_vec));
    }
} // namespace weights