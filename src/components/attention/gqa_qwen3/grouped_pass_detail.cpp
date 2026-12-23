#include "grouped_pass_detail.hpp"

#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "omp.h"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <expected>

namespace qk_norm {
    namespace component {
        namespace gqa_detail {

            void accum_notify(accum_sync_flag& sync, int state) noexcept
            {
                sync.flag.store(state, std::memory_order_release);
            }

            void accum_wait_while(accum_sync_flag& sync, int state) noexcept
            {
                // Spin unitil flag is updated to required value.
                while (sync.flag.load(std::memory_order_acquire) == state) {}
            }

            void accum_wait_until(accum_sync_flag& sync, int gen) noexcept
            {
                while (sync.flag.load(std::memory_order_acquire) < gen) {}
            }

            auto get_grouped_pass_values(const grouped_pass_args& args, std::size_t pass_requests)
                -> grouped_pass_geom
            {
                const auto total_heads_per_node = model_planner::partition::heads_per_node;
                const auto kv_heads_per_node    = model_planner::partition::kv_heads_per_node;
                const auto heads_per_group      = total_heads_per_node / kv_heads_per_node;

                const auto socket_cores = args.hw.cores_per_socket();
                const auto kv_per_node  = args.num_kv_heads / model_planner::partition::nodes;
                const auto pool_cores = args.qkv_per_node ? args.hw.cores_per_numa() : socket_cores;
                const auto pool_heads = args.qkv_per_node ? kv_per_node : kv_heads_per_node;

                const bool subsharded      = pool_heads > 1 && (pool_cores % pool_heads) == 0;
                const auto shards_per_pool = subsharded ? pool_heads : std::size_t{ 1 };
                const auto shard_cores     = pool_cores / shards_per_pool;

                const auto qkt_parts      = model_planner::partition::attn_out_QKT_parts;
                const auto num_nodes      = model_planner::partition::nodes;
                const auto parts_per_node = qkt_parts / num_nodes;
                const auto pools =
                    args.qkv_per_node
                        ? num_nodes
                        : std::max<std::size_t>(model_planner::max_threads / pool_cores, 1);
                const auto nodes_per_pool = std::max<std::size_t>(num_nodes / pools, 1);
                const auto subs_per_node =
                    std::max<std::size_t>(shards_per_pool / nodes_per_pool, 1);
                const bool score_local = subsharded && (qkt_parts % num_nodes) == 0 &&
                                         (shards_per_pool % nodes_per_pool) == 0 &&
                                         (subs_per_node * heads_per_group) <= parts_per_node;

                const auto tid     = static_cast<std::size_t>(omp_get_thread_num());
                const auto node_id = args.hw.get_node_id(tid);

                const auto pool_local = tid % pool_cores;
                const auto local_core = pool_local % shard_cores;

                return grouped_pass_geom{
                    .heads_per_group = heads_per_group,
                    .group_rows      = pass_requests * heads_per_group,
                    .kv_heads_per_cache_part =
                        args.num_kv_heads / model_planner::partition::attn_cache_KV_parts,
                    .shard_cores     = shard_cores,
                    .heads_per_shard = pool_heads / shards_per_pool,
                    .parts_per_node  = parts_per_node,
                    .subs_per_node   = subs_per_node,
                    .score_local     = score_local,
                    .n_slots         = std::min(
                        (pool_heads / shards_per_pool) * pass_requests,
                        args.buf.QkTV_partial_buffers[0].capacity_row() / heads_per_group),
                    .tid     = tid,
                    .node_id = node_id,
                    .pool_first_head =
                        args.qkv_per_node
                            ? model_planner::get_attn_qkv_per_node_idx(args.hw, tid) * kv_per_node
                            : (node_id / 2) * kv_heads_per_node,
                    .q_part     = args.qkv_per_node
                                      ? model_planner::get_attn_qkv_per_node_idx(args.hw, tid)
                                      : model_planner::get_attn_wq_idx(args.hw, tid),
                    .shard_idx  = pool_local / shard_cores,
                    .local_core = local_core,
                    .shard_base = tid - local_core,
                };
            }

            auto grouped_pass_capacity_check(buffer::gqa_buffer& buf, std::size_t pass_requests)
                -> std::expected<void, status::error>
            {
                const auto heads_per_group = model_planner::partition::heads_per_node /
                                             model_planner::partition::kv_heads_per_node;
                if ((pass_requests * heads_per_group) > buf.QKT_out_vec[0].capacity_row())
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        "QKT score buffers are too small for one row per head of a group");
                }
                if ((buf.QkTV_partial_buffers[0].capacity_row() / heads_per_group) == 0)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        "QkTV partial buffers are too small for one row per head of a group");
                }
                return {};
            }

        } // namespace gqa_detail
    } // namespace component
} // namespace qk_norm