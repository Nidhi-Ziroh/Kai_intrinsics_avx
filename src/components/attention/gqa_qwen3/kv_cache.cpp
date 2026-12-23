#include "kv_cache.hpp"

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <cstddef>
#include <expected>
#include <format>
#include <ranges>
#include <utility>
#include <vector>

namespace qk_norm {
    namespace component {

        auto kv_cache::construct(const configs::model_config& model_config) noexcept
            -> std::expected<kv_cache, status::error>
        {
            namespace stdrv                     = std::ranges::views;
            const std::size_t max_batch_prompts = *get_env_size("KAI_BATCH_SIZE", 1);

            std::vector<matrix_type> cache_K_vec;
            std::vector<matrix_type> cache_V_vec;
            auto cache_K_splits =
                max_batch_prompts * model_planner::get_attn_cache_KV_node_ids().size();
            cache_K_vec.reserve(cache_K_splits);
            cache_V_vec.reserve(cache_K_splits);
            auto batch_per_node = max_batch_prompts / 2; // 2 nodes per socket
            if (batch_per_node == 0) { batch_per_node = 1; }
            auto node_ids = model_planner::get_attn_cache_KV_node_ids();
            auto kv_parts = node_ids.size();

            // A cache part stores one dk-row tile per KV head it holds; every
            // reader/writer remaps a global KV head to (part, tile) with
            // num_kv_heads / kv_parts.
            const auto num_kv_heads = model_config.num_kv_heads();
            if (kv_parts == 0 || (num_kv_heads % kv_parts) != 0)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    std::format(
                        "attn_cache_KV_parts ({}) must evenly divide num_kv_heads ({})",
                        kv_parts,
                        num_kv_heads));
            }
            const auto kv_heads_per_part = num_kv_heads / kv_parts;
            const auto part_rows = model_planner::partition::node_tiling::sz_cache_k_row_tile;
            const auto head_rows = model_planner::partition::core_tiling::sz_cache_k_row_tile;
            if (part_rows != kv_heads_per_part * head_rows)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    std::format(
                        "node_tiling::sz_cache_k_row_tile ({}) must be "
                        "kv-heads-per-part * dk ({} * {}) for {} KV heads over {} cache parts",
                        part_rows,
                        kv_heads_per_part,
                        head_rows,
                        num_kv_heads,
                        kv_parts));
            }
            LOG_INFO(
                "[kv_cache] {} part(s) per prompt, {} KV head(s) per part ({} rows/part)",
                kv_parts,
                kv_heads_per_part,
                part_rows);

            for (auto b : stdrv::iota(std::size_t{}, max_batch_prompts))
            {
                for (auto i : stdrv::iota(std::size_t{}, kv_parts))
                {
                    auto node = node_ids[i];
                    if (kv_parts < model_planner::partition::nodes) { node += b / batch_per_node; }
                    auto K_ = matrix_type::construct(
                        model_planner::partition::node_tiling::sz_cache_k_row_tile,
                        model_planner::partition::node_tiling::sz_cache_k_col_tile,
                        model_planner::partition::node_tiling::sz_cache_k_row_tile,
                        model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                        model_planner::partition::core_tiling::sz_cache_k_row_tile,
                        model_planner::partition::core_tiling::sz_cache_k_col_tile,
                        node);

                    auto V_ = matrix_type::construct(
                        model_planner::partition::node_tiling::sz_cache_k_col_tile,
                        model_planner::partition::node_tiling::sz_cache_k_row_tile,
                        model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                        model_planner::partition::node_tiling::sz_cache_k_row_tile,
                        model_planner::partition::core_tiling::sz_cache_k_col_tile,
                        model_planner::partition::core_tiling::sz_cache_k_row_tile,
                        node);
                    cache_K_vec.emplace_back(std::move(*K_));
                    cache_V_vec.emplace_back(std::move(*V_));
                }
            }

            auto cache = kv_cache(std::move(cache_K_vec), std::move(cache_V_vec));

#ifndef NDEBUG
            cache.validate();
#endif
            return cache;
        }

        auto kv_cache::validate() const noexcept -> bool
        {
            const bool ok = !cache_K.empty() && cache_K.size() == cache_K.size();
#ifndef NDEBUG
            LOG_INFO("[cache_K] splits = {}", cache_K.size());
            for (std::size_t i = 0; i < cache_K.size(); ++i)
            {
                LOG_INFO(
                    "  [{}] cache_K {}x{} (tile {}x{}), cache_V {}x{} (tile {}x{})",
                    i,
                    cache_K[i].rows(),
                    cache_K[i].cols(),
                    cache_K[i].tile_rows(),
                    cache_K[i].tile_cols(),
                    cache_V[i].rows(),
                    cache_V[i].cols(),
                    cache_V[i].tile_rows(),
                    cache_V[i].tile_cols());
            }
            LOG_INFO("[kv_cache] validation {}", ok ? "PASSED" : "FAILED");
#endif
            return ok;
        }
    } // namespace component
} // namespace qk_norm