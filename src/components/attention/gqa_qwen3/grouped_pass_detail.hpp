#pragma once

#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/config/batch.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "optimizer/hardware_config.hpp"

#include <atomic>
#include <cstddef>
#include <expected>
#include <span>
#include <utility>
#include <vector>

namespace qk_norm {
    namespace component {
        namespace gqa_detail {

            // Lock-free per-core sync flag used by the tree-reduction accumulator.
            enum accum_state : int
            {
                ACC_PENDING = 0,
                ACC_DONE
            };

            struct alignas(64) accum_sync_flag
            {
                std::atomic<int> flag{ ACC_PENDING };
                char padding[64 - sizeof(std::atomic<int>)]{};
            };

            void accum_notify(accum_sync_flag& sync, int state) noexcept;

            void accum_wait_while(accum_sync_flag& sync, int state) noexcept;

            void accum_wait_until(accum_sync_flag& sync, int gen) noexcept;

            struct grouped_pass_args
            {
                buffer::gqa_buffer& buf;
                kv_cache& cache;
                configs::batch_config& batch;
                configs::hardware_config& hw;
                std::size_t num_kv_heads;
                float dk_scale;
                bool qkv_per_node;
            };

            struct grouped_pass_geom
            {
                std::size_t heads_per_group;
                std::size_t group_rows;
                std::size_t kv_heads_per_cache_part;
                std::size_t shard_cores;
                std::size_t heads_per_shard;
                std::size_t parts_per_node;
                std::size_t subs_per_node;
                bool score_local;
                std::size_t n_slots;
                std::size_t tid;
                std::size_t node_id;
                std::size_t pool_first_head;
                std::size_t q_part;
                std::size_t shard_idx;
                std::size_t local_core;
                std::size_t shard_base;

                [[nodiscard]] auto score_part_of(std::size_t g) const noexcept -> std::size_t
                {
                    return score_local ? (node_id * parts_per_node) +
                                             ((g % subs_per_node) * heads_per_group)
                                       : (pool_first_head + g) * heads_per_group;
                }
            };

            auto get_grouped_pass_values(const grouped_pass_args& args, std::size_t pass_requests)
                -> grouped_pass_geom;

            auto grouped_pass_capacity_check(buffer::gqa_buffer& buf, std::size_t pass_requests)
                -> std::expected<void, status::error>;

            using kv_windows_t   = std::vector<std::vector<std::pair<std::size_t, std::size_t>>>;
            using kv_win_tiles_t = std::vector<std::vector<std::size_t>>;

        } // namespace gqa_detail
    } // namespace component
} // namespace qk_norm