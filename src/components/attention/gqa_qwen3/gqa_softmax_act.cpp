#include "gqa_softmax_act.hpp"

#include "components/attention/gqa_qwen3/grouped_pass_detail.hpp"
#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/attention/gqa_qwen3/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rope/rope.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/kernel/fusion.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/kernel/kv_cache_gemm.hpp"
#include "core/kernel/pack_b.hpp"
#include "core/kernel/row_ops.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/bitmask.hpp"
#include "core/utils/conversions.hpp"
#include "core/utils/utils.hpp"
#include "omp.h"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <print>
#include <span>
#include <utility>
#include <vector>

namespace qk_norm {
    namespace component {

        using namespace gqa_detail;

        gqa_softmax::gqa_softmax(
            configs::model_config model_config,
            operations::rope rope,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights> weights,
            std::unique_ptr<component::kv_cache> KV_cache)
            : m_config{ std::move(model_config) },
              m_rope{ std::move(rope) },
              m_buffer{ std::move(buffer) },
              m_weights{ std::move(weights) },
              m_kv_cache{ std::move(KV_cache) },
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        auto gqa_softmax::construct(
            const configs::model_config& model_config,
            const configs::rope_config& rope_config,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights>& weights,
            std::unique_ptr<component::kv_cache>& kv_cache) -> gqa_softmax
        {
            auto rope = operations::rope::construct(
                model_config,
                rope_config,
                *get_env_size("KAI_BUFFER_IN_SZ", 128) + *get_env_size("KAI_CACHE_KV_SZ", 128));
            return gqa_softmax(
                model_config.clone(),
                std::move(*rope),
                std::move(buffer),
                std::move(weights),
                std::move(kv_cache));
        }

        [[deprecated("use parallel batch")]]
        auto gqa_softmax::forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) -> std::expected<void, status::error>
        {
            return {};
        }

        auto gqa_softmax::forward_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            const utils::bitmask& mask,
            configs::batch_config& batch) -> std::expected<void, status::error>
        {
            // X is split into 2 nodes . Computes the tokens in Node 0 and Node 1.
            auto total_padded_tokens  = mask.size();
            auto x_partition          = model_planner::partition::input_x_parts;
            auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
            auto tokens_per_part      = ceil_divide(total_padded_tokens, x_partition);
            auto tokens_at_first_part = std::min(
                total_padded_tokens,
                core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
            std::size_t tokens_at_last_part = tokens_at_first_part;
            if (x_partition > 1)
            {
                tokens_at_last_part = total_padded_tokens - tokens_at_first_part;
            }

            auto k_partition = model_planner::partition::core_tiling::sz_cache_k_col_tile;
            auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
            auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

// In case of batching, the prompts of all batches are concatenated.1 or more tile can represent a
// prompt. Tile map {tile_index, prompt} maps the tile index and the prompt id for each node.
#pragma message("Supports only 96 cores currently")
            std::array<std::vector<kernel::kv_cache::tile_prompt>, 2> window_tile_map;

            std::array<std::vector<std::size_t>, 2> window_rope_positions;
            std::vector<std::size_t> prompt_key_tiles(batch.total_requests());

            const auto num_prompts                       = batch.total_requests();
            const std::array<std::size_t, 2> window_size = { active_tile_in_first_part,
                                                             active_tile_in_last_part };

            std::vector<std::size_t> prompt_tile_start(num_prompts);
            std::vector<std::size_t> prompt_prefill_offset(num_prompts);
            std::vector<std::size_t> prompt_key_tiles_acc(num_prompts);
            for (std::size_t p = 0; p < num_prompts; ++p)
            {
                auto& prompt_meta        = batch.prompt_at(p);
                prompt_tile_start[p]     = prompt_meta.start_index() / k_partition;
                prompt_key_tiles[p]      = ceil_divide(prompt_meta.input_size(), k_partition);
                prompt_prefill_offset[p] = prompt_meta.prefill_offset();
                prompt_key_tiles_acc[p]  = ceil_divide(
                    prompt_meta.prefill_offset() + prompt_meta.input_size(),
                    k_partition);
            }

            for (std::size_t w = 0; w < 2; ++w)
            {
                const auto window_begin = w * active_tile_in_first_part;
                const auto window_end   = window_begin + window_size[w];

                std::vector<std::size_t> offset(num_prompts + 1, 0);
                for (std::size_t p = 0; p < num_prompts; ++p)
                {
                    const auto begin = std::max(prompt_tile_start[p], window_begin);
                    const auto end =
                        std::min(prompt_tile_start[p] + prompt_key_tiles[p], window_end);
                    offset[p + 1] = offset[p] + (end > begin ? end - begin : 0);
                }
                const auto total = offset[num_prompts];

                window_tile_map[w].resize(total);
                window_rope_positions[w].resize(total);

#pragma omp parallel for num_threads(model_planner::max_threads) schedule(dynamic)
                for (std::size_t p = 0; p < num_prompts; ++p)
                {
                    const auto tile_start = prompt_tile_start[p];
                    const auto begin      = std::max(tile_start, window_begin);
                    const auto end        = std::min(tile_start + prompt_key_tiles[p], window_end);

                    auto idx = offset[p];

                    auto prompt_local_pos =
                        (begin - tile_start) * k_partition + prompt_prefill_offset[p];
                    for (auto t = begin; t < end; ++t, ++idx, prompt_local_pos += k_partition)
                    {
                        window_tile_map[w][idx]       = { .tile_index      = t - window_begin,
                                                          .prompt          = p,
                                                          .sequence_number = prompt_local_pos };
                        window_rope_positions[w][idx] = prompt_local_pos;
                    }
                }
            }

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid          = static_cast<std::size_t>(omp_get_thread_num());
                auto local_tid    = tid % m_hw_config.cores_per_numa();
                auto node_id      = m_hw_config.get_node_id(tid);
                auto actual_tiles = active_tile_in_first_part;
                if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

                auto input_x_idx     = model_planner::get_input_x_idx(m_hw_config, tid);
                auto attn_wk_idx     = model_planner::get_attn_wkv_idx(m_hw_config, tid);
                auto attn_out_KV_idx = model_planner::get_attn_out_KV_idx(m_hw_config, tid);

                // Per-tile RoPE positions for this thread's x partition window.
                const auto& rope_positions =
                    window_rope_positions[(node_id % x_partition) != 0 ? 1 : 0];

                auto xwk_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_k_norm_rope(
                    (*m_buffer).K_out[attn_out_KV_idx],
                    (*m_buffer).K_out_intermediate[attn_out_KV_idx],
                    input_x[input_x_idx],
                    (*m_weights).weight_k[attn_wk_idx],
                    (*m_weights).k_norm,
                    m_config.rms_norm_eps(),
                    m_rope,
                    0,
                    actual_tiles,
                    m_hw_config.cores_per_numa(),
                    local_tid,
                    rope_positions);

                auto xwv_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_qwen3(
                    (*m_buffer).V_out[attn_out_KV_idx],
                    (*m_buffer).V_out_intermediate[attn_out_KV_idx],
                    input_x[input_x_idx],
                    (*m_weights).weight_v[attn_wk_idx],
                    actual_tiles,
                    m_hw_config.cores_per_numa(),
                    local_tid);

                auto attn_wq_idx    = model_planner::get_attn_wq_idx(m_hw_config, tid);
                auto attn_out_Q_idx = model_planner::get_attn_out_Q_idx(m_hw_config, tid);

                auto xwq_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_norm_rope(
                    (*m_buffer).Q_out[attn_out_Q_idx],
                    (*m_buffer).Q_out_intermediate[attn_out_Q_idx],
                    input_x[input_x_idx],
                    (*m_weights).weight_q[attn_wq_idx],
                    (*m_weights).q_norm,
                    m_config.rms_norm_eps(),
                    m_rope,
                    0,
                    actual_tiles, // Input on each partion of x
                    m_hw_config.cores_per_numa(),
                    local_tid,
                    rope_positions);
            }

            auto kv_parts = model_planner::get_attn_cache_KV_node_ids().size();
            for (std::size_t node = 0; node < model_planner::partition::nodes; node++)
            {
                auto window_begin = (node % 2) * active_tile_in_first_part;
                auto window_end   = window_begin + ((node % 2 == 0) ? active_tile_in_first_part
                                                                    : active_tile_in_last_part);

                for (std::size_t p = 0; p < batch.total_requests(); ++p)
                {
                    auto& prompt_meta = batch.prompt_at(p);

                    auto tile_start = prompt_meta.start_index() / k_partition;
                    auto tile_end = tile_start + ceil_divide(prompt_meta.input_size(), k_partition);

                    auto begin = std::max(tile_start, window_begin);
                    auto end   = std::min(tile_end, window_end);
                    if (begin >= end) { continue; }

                    // Sets pad rows of the prompt's last active tile to zeros; Populated due to
                    // bias;
                    auto actual_rows = prompt_meta.input_size() %
                                       model_planner::partition::core_tiling::sz_x_row_M;
                    if (actual_rows > 0 && end == tile_end)
                    {
                        auto local_last = (tile_end - 1) - window_begin;
                        for (int n = 0; n < (*m_buffer).K_out[0].vertical_tiles(); ++n)
                        {
                            auto last_active_tile_K = (*m_buffer).K_out[node].tile(local_last, n);
                            auto last_active_tile_V = (*m_buffer).V_out[node].tile(local_last, n);

                            std::memset(
                                last_active_tile_K.data().data() +
                                    (actual_rows * last_active_tile_K.cols()),
                                0,
                                (last_active_tile_K.rows() - actual_rows) *
                                    last_active_tile_K.cols() * 2);
                            std::memset(
                                last_active_tile_V.data_handle() +
                                    (actual_rows * last_active_tile_V.cols()),
                                0,
                                (last_active_tile_V.rows() - actual_rows) *
                                    last_active_tile_V.cols() * 2);
                        }
                        for (int n = 0; n < (*m_buffer).Q_out[0].vertical_tiles(); ++n)
                        {
                            auto last_active_tile_Q = (*m_buffer).Q_out[node].tile(local_last, n);

                            std::memset(
                                last_active_tile_Q.data().data() +
                                    (actual_rows * last_active_tile_Q.cols()),
                                0,
                                (last_active_tile_Q.rows() - actual_rows) *
                                    last_active_tile_Q.cols() * 2);
                        }
                    }

                    auto src_tile_start = begin - window_begin; // tile within K_out[node]

                    auto cache_tile_start =
                        (begin - tile_start) + (prompt_meta.prefill_offset() / k_partition);

                    const auto head_tiles = (*m_buffer).K_out[node].vertical_tiles();
                    const auto kv_heads_per_cache_part =
                        m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                    for (std::size_t hc = 0; hc < head_tiles; ++hc)
                    {
                        const auto kv_head   = ((node / 2) * head_tiles) + hc;
                        const auto cache_idx = (prompt_meta.partition_id() * kv_parts) +
                                               (kv_head / kv_heads_per_cache_part);

                        kernel::transpose_and_pack_b(
                            (*m_buffer).K_out[node],
                            (*m_kv_cache).cache_K[cache_idx],
                            src_tile_start,
                            cache_tile_start,
                            end - begin,
                            hc,
                            kv_head % kv_heads_per_cache_part);

                        kernel::pack_b(
                            (*m_buffer).V_out[node],
                            (*m_kv_cache).cache_V[cache_idx],
                            src_tile_start,
                            cache_tile_start,
                            end - begin,
                            hc,
                            kv_head % kv_heads_per_cache_part);
                    }
                }
            }

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid            = static_cast<std::size_t>(omp_get_thread_num());
                auto node_id        = m_hw_config.get_node_id(tid);
                auto local_core_tid = tid % m_hw_config.cores_per_numa();
                if (local_core_tid < model_planner::partition::active_cores_per_node())
                {
                    auto total_heads_per_node    = model_planner::partition::heads_per_node;
                    auto total_kv_heads_per_node = model_planner::partition::kv_heads_per_node;

                    // Every active core walks all of the node's heads here; the
                    // rows of each head are split across qkt_cores inside the
                    // kernel, so this pass needs no head map.
                    auto attn_Q_idx = model_planner::get_attn_out_Q_idx(m_hw_config, tid);

                    const auto& tile_map = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];

                    const auto kv_heads_per_cache_part =
                        m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                    std::vector<std::vector<kernel::kv_cache::tiled_matrix>> cache_K_views(
                        total_kv_heads_per_node);
                    for (std::size_t g = 0; g < total_kv_heads_per_node; ++g)
                    {
                        const auto kv_head = ((node_id / 2) * total_kv_heads_per_node) + g;
                        cache_K_views[g].reserve(batch.total_requests());
                        for (std::size_t p = 0; p < batch.total_requests(); ++p)
                        {
                            cache_K_views[g].emplace_back(
                                (*m_kv_cache)
                                    .cache_K
                                        [(batch.prompt_at(p).partition_id() * kv_parts) +
                                         (kv_head / kv_heads_per_cache_part)]);
                        }
                    }

                    const auto qkt_cores = std::min<std::size_t>(
                        m_hw_config.cores_per_numa(),
                        model_planner::partition::active_cores_per_node());
                    for (int h = 0; h < total_heads_per_node; h++)
                    {
                        auto head_index = ((node_id / 2) * total_heads_per_node) + h;
                        auto heads_per_group =
                            total_heads_per_node / model_planner::partition::kv_heads_per_node;
                        auto local_kv = h / heads_per_group;
                        auto kv_head  = ((node_id / 2) * total_kv_heads_per_node) + local_kv;
                        auto attn_QKT_out_idx =
                            model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);

                        auto xwq_state = kernel::kv_cache::gemm_parallel_rm_tm_tm_cache_k(
                            (*m_buffer).QkT_out_intermediate[attn_QKT_out_idx],
                            (*m_buffer).Q_out[attn_Q_idx],
                            tile_map,
                            cache_K_views[local_kv],
                            prompt_key_tiles_acc,
                            h,
                            kv_head % kv_heads_per_cache_part,
                            qkt_cores,
                            local_core_tid);
                    }
                }
            }

            const float dk_scale = 1.0F / static_cast<float>(std::sqrt(m_config.dk()));

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid       = static_cast<std::size_t>(omp_get_thread_num());
                auto node_id   = m_hw_config.get_node_id(tid);
                auto local_tid = tid % m_hw_config.cores_per_numa();

                auto actual_tiles = active_tile_in_first_part;
                if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }
                const auto& tile_map = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];

                auto heads_per_node = model_planner::partition::heads_per_node;
                auto tiles_in_node  = heads_per_node * actual_tiles;
                for (std::size_t w = local_tid; w < tiles_in_node;
                     w += m_hw_config.cores_per_numa())
                {
                    auto h_id    = w / actual_tiles;
                    auto tm      = w % actual_tiles;
                    auto head_id = (node_id * heads_per_node) + h_id;

                    auto score = m_buffer->QkT_out_intermediate[head_id].tile(tm, 0);

                    const auto valid_cols = std::min(
                        score.cols(),
                        ceil_divide(tile_map[tm].sequence_number + score.rows(), k_partition) *
                            k_partition);

                    kernel::fused_causal_mask_softmax_scale_to_bf16_batch(
                        score,
                        m_buffer->QkT_out[head_id].tile(tm, 0),
                        dk_scale,
                        score.rows(),
                        tile_map[tm].sequence_number,
                        valid_cols);
                }
            }

            std::vector<accum_sync_flag> thread_sync(model_planner::max_threads);

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid            = static_cast<std::size_t>(omp_get_thread_num());
                auto node_id        = m_hw_config.get_node_id(tid);
                auto local_core_tid = tid % m_hw_config.cores_per_numa();
                if (local_core_tid < model_planner::partition::active_cores_per_node())
                {
                    auto cores_per_head = model_planner::partition::cores_per_head;
                    auto heads_per_core = model_planner::partition::heads_per_core;
                    auto head_core_id   = local_core_tid % cores_per_head;

                    auto kv_heads_per_cache_part =
                        m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;

                    auto attn_out_QKTV_idx = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);

                    auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();

                    const auto& tile_map = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];

                    auto actual_tiles = (node_id % x_partition) != 0 ? active_tile_in_last_part
                                                                     : active_tile_in_first_part;

                    // With more heads than cores a core owns heads_per_core of them
                    // and walks its slots one at a time, reusing the same partial
                    // buffer. cores_per_head is 1 in that regime, so the tree
                    // reduction below is a no-op and the slots cannot race.
                    for (std::size_t head_slot = 0; head_slot < heads_per_core; ++head_slot)
                    {
                        auto map_index  = (tid * heads_per_core) + head_slot;
                        auto head_index = model_planner::partition::gqa_head_id_for_core[map_index];
                        auto kv_head_index =
                            model_planner::partition::gqa_kv_head_id_for_core[map_index];

                        auto attn_cache_V_idx    = kv_head_index / kv_heads_per_cache_part;
                        auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                        std::ranges::fill(
                            partial_view.data().begin(),
                            partial_view.data().end(),
                            0);

                        auto attn_QKT_out_idx =
                            model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);

                        std::vector<kernel::kv_cache::tiled_matrix> cache_V_views;
                        cache_V_views.reserve(batch.total_requests());
                        for (std::size_t p = 0; p < batch.total_requests(); ++p)
                        {
                            cache_V_views.emplace_back(
                                (*m_kv_cache)
                                    .cache_V
                                        [(batch.prompt_at(p).partition_id() * kv_parts) +
                                         attn_cache_V_idx]);
                        }

                        auto xwq_state = kernel::kv_cache::gemm_parallel_tm_tm_tm_cache_v_partial(
                            partial_view,
                            (*m_buffer).QkT_out[attn_QKT_out_idx],
                            tile_map,
                            cache_V_views,
                            prompt_key_tiles_acc,
                            local_kv_head_index,
                            cores_per_head,
                            head_core_id);

                        auto slot       = cache_V_views[0].tile_rows() * partial_view.cols();
                        auto active     = actual_tiles * slot;
                        auto group_base = tid - head_core_id;
                        for (std::size_t stride = 1; stride < cores_per_head; stride <<= 1)
                        {
                            if ((head_core_id % (2 * stride)) != 0)
                            {
                                // This core's subtree is fully summed; publish and exit.
                                accum_notify(thread_sync[tid], ACC_DONE);
                                break;
                            }
                            auto pair_head_core_id = head_core_id + stride;
                            if (pair_head_core_id >= cores_per_head) { continue; }

                            auto pair_tid = group_base + pair_head_core_id;
                            // Wait for the partner to publish its subtree sum.
                            accum_wait_while(thread_sync[pair_tid], ACC_PENDING);

                            kernel::accumulate(
                                partial_view.data().subspan(0, active),
                                (*m_buffer).QkTV_partial_buffers[pair_tid].view().data().subspan(
                                    0,
                                    active));
                        }

                        if (head_core_id == 0)
                        {
                            for (std::size_t tm = 0; tm < actual_tiles; ++tm)
                            {
                                fp32_to_bf16(
                                    partial_view.data().subspan(tm * slot, slot),
                                    (*m_buffer)
                                        .QkTV_out[attn_out_QKTV_idx]
                                        .tile(tm, head_index)
                                        .data());
                            }
                        }
                    }
                }
            }

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid               = static_cast<std::size_t>(omp_get_thread_num());
                auto local_tid         = tid % m_hw_config.cores_per_numa();
                auto attn_wo_idx       = model_planner::get_attn_wo_idx(m_hw_config, tid);
                auto attn_out_QKTV_idx = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);
                auto attn_out_wo_idx   = model_planner::get_attn_out_wo_idx(m_hw_config, tid);
                auto wo_state          = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging(
                    output_x[attn_out_QKTV_idx].view(),
                    (*m_buffer).wo_out_intermediate[attn_out_wo_idx].view(),
                    (*m_buffer).QkTV_out[attn_out_QKTV_idx].view(),
                    (*m_weights).weight_o[attn_wo_idx].view(),
                    (attn_wo_idx * (*m_weights).weight_o[0].cols()),
                    m_hw_config.cores_per_numa(),
                    local_tid);
            }
            return {};
        }

        // Called when batch size is 1.
        auto gqa_softmax::forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            configs::batch_config& batch) -> std::expected<void, status::error>
        {
            auto seq_no = batch.prompt_at(0).sequence_number();

            auto partition_size = model_planner::partition::core_tiling::sz_cache_k_col_tile;
            auto update_size    = ((seq_no / partition_size) + 1) * partition_size;
            for (std::size_t i = 0; i < (*m_kv_cache).cache_K.size(); ++i)
            {
                (*m_kv_cache)
                    .cache_K[i]
                    .update_column_size(update_size, (*m_kv_cache).cache_K[0].tile_cols());
                (*m_kv_cache)
                    .cache_V[i]
                    .update_row_size(update_size, (*m_kv_cache).cache_V[0].tile_rows());
            }
            for (auto& QKT_out : (*m_buffer).QKT_out_vec)
            {
                QKT_out.update_column_size(update_size);
            }
            for (auto& QKT_out : (*m_buffer).QKT_out_intermediate_vec)
            {
                QKT_out.update_column_size(update_size);
            }
#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid          = static_cast<std::size_t>(omp_get_thread_num());
                auto attn_wkv_idx = model_planner::get_attn_wkv_idx(m_hw_config, tid);
                auto attn_wq_idx  = model_planner::get_attn_wq_idx(m_hw_config, tid);

                auto total_cores   = m_hw_config.cores_per_socket();
                auto local_tid     = tid % total_cores;
                auto cores_per_ops = total_cores / 3;
                if (local_tid < cores_per_ops)
                {
                    auto xwk_state = kernel::kv_cache::next_token_compute_and_update_cache_K_qwen3(
                        (*m_buffer).K_out[attn_wkv_idx],
                        (*m_buffer).K_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_k[attn_wkv_idx],
                        m_rope,
                        (*m_weights).k_norm,
                        m_config.rms_norm_eps(),
                        seq_no,
                        (*m_kv_cache).cache_K,
                        batch.prompt_at(0).prompt_id() *
                            model_planner::partition::attn_cache_KV_parts,
                        attn_wkv_idx * (*m_buffer).K_out[attn_wkv_idx].vertical_tiles(),
                        cores_per_ops,
                        local_tid % cores_per_ops);
                }
                else if (local_tid < (cores_per_ops * 2))
                {
                    auto xwv_state = kernel::kv_cache::next_token_compute_and_update_cache_V_qwen3(
                        (*m_buffer).V_out[attn_wkv_idx],
                        (*m_buffer).V_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_v[attn_wkv_idx],
                        seq_no,
                        (*m_kv_cache).cache_V,
                        batch.prompt_at(0).prompt_id() *
                            model_planner::partition::attn_cache_KV_parts,
                        attn_wkv_idx * (*m_buffer).V_out[attn_wkv_idx].vertical_tiles(),
                        cores_per_ops,
                        local_tid % cores_per_ops);
                }
                else if (local_tid < (cores_per_ops * 3))
                {
                    auto xwq_state = kernel::gemm_parallel::gemv_parallel_tm_rm_tm_rope_with_QKnorm(
                        (*m_buffer).Q_out[attn_wq_idx],
                        (*m_buffer).Q_out_intermediate[attn_wq_idx],
                        input_x[0],
                        (*m_weights).weight_q[attn_wq_idx],
                        (*m_weights).q_norm,
                        m_config.rms_norm_eps(),
                        m_rope,
                        seq_no,
                        cores_per_ops,
                        local_tid % cores_per_ops);
                }
            }

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid            = static_cast<std::size_t>(omp_get_thread_num());
                auto node_id        = m_hw_config.get_node_id(tid);
                auto local_core_tid = tid % m_hw_config.cores_per_socket();
                if (local_core_tid < model_planner::partition::active_cores_per_node_next())
                {
                    auto cores_per_head = model_planner::partition::cores_per_head_next;
                    auto heads_per_core = model_planner::partition::heads_per_core_next;
                    auto head_core_id   = local_core_tid % cores_per_head;

                    auto kv_heads_per_cache_part =
                        m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;

                    auto attn_wq_idx = model_planner::get_attn_wq_idx(m_hw_config, tid);

                    // One score row per Q head. When heads outnumber cores each core
                    // walks its heads_per_core slots in turn.
                    for (std::size_t head_slot = 0; head_slot < heads_per_core; ++head_slot)
                    {
                        auto map_index = (tid * heads_per_core) + head_slot;
                        auto head_index =
                            model_planner::partition::gqa_next_head_id_for_core[map_index];
                        auto kv_head_index =
                            model_planner::partition::gqa_next_kv_head_id_for_core[map_index];
                        auto local_head_index =
                            head_index % model_planner::partition::heads_per_node;

                        auto attn_cache_K_idx    = kv_head_index / kv_heads_per_cache_part;
                        auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                        auto S_state = kernel::kv_cache::gemv_parallel_tm_tm_tm_cache_k(
                            (*m_buffer).QKT_out_intermediate_vec[head_index],
                            (*m_buffer).Q_out[attn_wq_idx],
                            (*m_kv_cache)
                                .cache_K
                                    [(batch.prompt_at(0).prompt_id() *
                                      model_planner::partition::attn_cache_KV_parts) +
                                     attn_cache_K_idx],
                            local_head_index,
                            local_kv_head_index,
                            cores_per_head,
                            head_core_id);
                    }
                }
            }

#pragma omp parallel for num_threads(model_planner::max_threads)
            for (std::size_t head_index = 0; head_index < m_config.num_heads(); ++head_index)
            {
                div_by_root_dk(
                    (*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(
                        0,
                        seq_no + 1),
                    m_config.dk());
                apply_softmax((*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(
                    0,
                    seq_no + 1)); // this is equal to the input_size params in batch

                fp32_to_bf16(
                    (*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(
                        0,
                        seq_no + 1),
                    (*m_buffer).QKT_out_vec[head_index].ith_row(0).subspan(0, seq_no + 1));
            }

            std::vector<accum_sync_flag> thread_sync(model_planner::max_threads);

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid            = static_cast<std::size_t>(omp_get_thread_num());
                auto node_id        = m_hw_config.get_node_id(tid);
                auto local_core_tid = tid % m_hw_config.cores_per_socket();
                if (local_core_tid < model_planner::partition::active_cores_per_node_next())
                {
                    auto cores_per_head = model_planner::partition::cores_per_head_next;
                    auto heads_per_core = model_planner::partition::heads_per_core_next;
                    auto head_core_id   = local_core_tid % cores_per_head;

                    auto kv_heads_per_cache_part =
                        m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;

                    (*m_buffer).QkTV_partial_buffers[tid].update_row_size(1);
                    auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();

                    // Same slot walk as the score pass. The kernel writes (rather
                    // than accumulates) its first V tile, so consecutive slots can
                    // share one partial buffer; cores_per_head is 1 whenever
                    // heads_per_core is above 1, so the reduction below is skipped.
                    for (std::size_t head_slot = 0; head_slot < heads_per_core; ++head_slot)
                    {
                        auto map_index = (tid * heads_per_core) + head_slot;
                        auto head_index =
                            model_planner::partition::gqa_next_head_id_for_core[map_index];
                        auto kv_head_index =
                            model_planner::partition::gqa_next_kv_head_id_for_core[map_index];

                        auto attn_cache_V_idx    = kv_head_index / kv_heads_per_cache_part;
                        auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                        auto xwq_state =
                            kernel::kv_cache::gemv_parallel_tm_tm_tm_cache_v_partial_accumulate(
                                (*m_buffer).QkTV_out[0],
                                partial_view,
                                (*m_buffer).QKT_out_vec[head_index],
                                (*m_kv_cache)
                                    .cache_V
                                        [(batch.prompt_at(0).prompt_id() *
                                          model_planner::partition::attn_cache_KV_parts) +
                                         attn_cache_V_idx],
                                head_index,
                                local_kv_head_index,
                                cores_per_head,
                                head_core_id,
                                nullptr,
                                nullptr);

                        auto group_base = tid - (head_core_id);
                        for (std::size_t stride = 1; stride < cores_per_head; stride <<= 1)
                        {
                            if ((head_core_id % (2 * stride)) != 0)
                            {
                                accum_notify(thread_sync[tid], ACC_DONE);
                                break;
                            }
                            auto pair_head_core_id = head_core_id + stride;
                            if (pair_head_core_id >= cores_per_head) { continue; }

                            auto pair_tid = group_base + pair_head_core_id;

                            // Wait for the partner to publish its subtree sum.
                            accum_wait_while(thread_sync[pair_tid], ACC_PENDING);

                            if (pair_head_core_id <
                                (*m_kv_cache).cache_V[attn_cache_V_idx].horizontal_tiles())
                            {
                                kernel::accumulate(
                                    partial_view.data(),
                                    (*m_buffer).QkTV_partial_buffers[pair_tid].view().data());
                            }
                        }

                        // The root core holds the full head sum; convert it once to bf16.
                        if (head_core_id == 0)
                        {
                            fp32_to_bf16(
                                partial_view.data(),
                                (*m_buffer).QkTV_out[0].tile(0, head_index).data());
                        }
                    }
                }
            }

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid               = static_cast<std::size_t>(omp_get_thread_num());
                auto local_tid         = tid % m_hw_config.cores_per_socket();
                auto attn_wo_idx       = model_planner::get_attn_wo_idx(m_hw_config, tid);
                auto attn_out_QKTV_idx = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);
                auto attn_out_wo_idx   = model_planner::get_attn_out_wo_idx(m_hw_config, tid);

                auto total_cores = m_hw_config.cores_per_socket();

                auto wo_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging(
                    output_x[0].view(),
                    (*m_buffer).wo_out_intermediate[attn_wo_idx].view(),
                    (*m_buffer).QkTV_out[0].view(),
                    (*m_weights).weight_o[attn_wo_idx].view(),
                    (attn_wo_idx * (*m_weights).weight_o[0].cols()),
                    total_cores,
                    local_tid);
            }

            return {};
        }

        namespace {

            void grouped_pass_worker(
                const grouped_pass_args& args,
                std::size_t pass_first,
                std::size_t pass_requests,
                accum_sync_flag* thread_sync)
            {
                const float dk_scale = args.dk_scale;
                const auto values    = get_grouped_pass_values(args, pass_requests);

                const auto heads_per_group         = values.heads_per_group;
                const auto group_rows              = values.group_rows;
                const auto kv_heads_per_cache_part = values.kv_heads_per_cache_part;
                const auto shard_cores             = values.shard_cores;
                const auto heads_per_shard         = values.heads_per_shard;
                const auto n_slots                 = values.n_slots;
                const auto tid                     = values.tid;
                const auto pool_first_head         = values.pool_first_head;
                const auto q_part                  = values.q_part;
                const auto shard_idx               = values.shard_idx;
                const auto local_core              = values.local_core;
                const auto shard_base              = values.shard_base;

                const auto seq_tile_len = args.cache.cache_K[0].tile_cols();

                std::size_t seq_tiles[pass_requests];
                std::size_t flat_total = 0;
                for (std::size_t b = 0; b < pass_requests; ++b)
                {
                    const auto len = args.batch.prompt_at(pass_first + b).sequence_number() + 1;
                    seq_tiles[b]   = ceil_divide(len, seq_tile_len);
                    flat_total += seq_tiles[b];
                }

                const auto score_part_of = [&values](std::size_t g) noexcept
                {
                    return values.score_part_of(g);
                };

                const auto flat_div   = flat_total / shard_cores;
                const auto flat_rem   = flat_total % shard_cores;
                const auto flat_begin = (local_core * flat_div) + std::min(local_core, flat_rem);
                const auto flat_end   = flat_begin + flat_div + (local_core < flat_rem ? 1 : 0);

                for (std::size_t hs = 0; hs < heads_per_shard; ++hs)
                {
                    const auto g          = (shard_idx * heads_per_shard) + hs;
                    const auto kv_head    = pool_first_head + g;
                    const auto score_part = score_part_of(g);

                    std::size_t acc = 0;
                    for (std::size_t b = 0; b < pass_requests && acc < flat_end; ++b)
                    {
                        const auto batch_no = pass_first + b;
                        const auto tile_lo  = std::max(flat_begin, acc);
                        const auto tile_hi  = std::min(flat_end, acc + seq_tiles[b]);
                        if (tile_lo < tile_hi)
                        {
                            auto S_state = kernel::kv_cache::
                                gemm_parallel_tm_tm_tm_cache_k_batch_grouped_tiles(
                                    args.buf.QKT_out_intermediate_vec[score_part],
                                    args.buf.Q_out[q_part],
                                    args.cache.cache_K
                                        [(args.batch.prompt_at(batch_no).prompt_id() *
                                          model_planner::partition::attn_cache_KV_parts) +
                                         (kv_head / kv_heads_per_cache_part)],
                                    g * heads_per_group,
                                    heads_per_group,
                                    kv_head % kv_heads_per_cache_part,
                                    tile_lo - acc,
                                    tile_hi - acc,
                                    batch_no,
                                    b * heads_per_group);
                        }
                        acc += seq_tiles[b];
                    }
                }

#pragma omp barrier

                for (std::size_t hs = 0; hs < heads_per_shard; ++hs)
                {
                    const auto score_part = score_part_of((shard_idx * heads_per_shard) + hs);
                    for (std::size_t row = local_core; row < group_rows; row += shard_cores)
                    {
                        const auto len = args.batch.prompt_at(pass_first + (row / heads_per_group))
                                             .sequence_number() +
                                         1;
                        kernel::softmax_scale_to_bf16_libm(
                            args.buf.QKT_out_intermediate_vec[score_part].ith_row(row).subspan(
                                0,
                                len),
                            args.buf.QKT_out_vec[score_part].ith_row(row).subspan(0, len),
                            dk_scale,
                            len);
                    }
                }

#pragma omp barrier

                args.buf.QkTV_partial_buffers[tid].update_row_size(n_slots * heads_per_group);
                auto partial_view = args.buf.QkTV_partial_buffers[tid].view();
                memset(partial_view.data().data(), 0, partial_view.data().size() * sizeof(float));

                for (std::size_t hs = 0; hs < heads_per_shard; ++hs)
                {
                    const auto g                = (shard_idx * heads_per_shard) + hs;
                    const auto kv_head          = pool_first_head + g;
                    const auto score_part       = score_part_of(g);
                    const auto out_head_base    = kv_head * heads_per_group;
                    const auto attn_cache_V_idx = kv_head / kv_heads_per_cache_part;

                    for (std::size_t b = 0; b < pass_requests; ++b)
                    {
                        const auto batch_no    = pass_first + b;
                        const auto item        = (hs * pass_requests) + b;
                        const auto gen         = static_cast<int>(item + 1);
                        const auto partial_row = (item % n_slots) * heads_per_group;
                        const auto v_tiles     = seq_tiles[b];

                        if (item >= n_slots)
                        {
                            accum_wait_until(
                                thread_sync[shard_base],
                                gen - static_cast<int>(n_slots));
                        }

                        auto xwq_state = kernel::kv_cache::
                            gemm_parallel_tm_tm_tm_cache_v_partial_accumulate_batch_grouped(
                                partial_view,
                                args.buf.QKT_out_vec[score_part],
                                args.cache.cache_V
                                    [(args.batch.prompt_at(batch_no).prompt_id() *
                                      model_planner::partition::attn_cache_KV_parts) +
                                     attn_cache_V_idx],
                                heads_per_group,
                                kv_head % kv_heads_per_cache_part,
                                v_tiles,
                                shard_cores,
                                local_core,
                                b * heads_per_group,
                                partial_row);

                        for (std::size_t stride = 1; stride < shard_cores; stride <<= 1)
                        {
                            if ((local_core % (2 * stride)) != 0)
                            {
                                accum_notify(thread_sync[tid], gen);
                                break;
                            }
                            const auto pair_local = local_core + stride;
                            if (pair_local >= shard_cores) { continue; }
                            const auto pair_tid = shard_base + pair_local;

                            accum_wait_until(thread_sync[pair_tid], gen);

                            if (pair_local < v_tiles)
                            {
                                for (std::size_t hg = 0; hg < heads_per_group; ++hg)
                                {
                                    kernel::accumulate(
                                        partial_view.ith_row(partial_row + hg),
                                        args.buf.QkTV_partial_buffers[pair_tid].view().ith_row(
                                            partial_row + hg));
                                }
                            }
                        }

                        if (local_core == 0)
                        {
                            for (std::size_t hg = 0; hg < heads_per_group; ++hg)
                            {
                                fp32_to_bf16(
                                    partial_view.ith_row(partial_row + hg),
                                    args.buf.QkTV_out[0]
                                        .tile(0, out_head_base + hg)
                                        .ith_row(batch_no));
                            }
                            accum_notify(thread_sync[tid], gen);
                        }
                    }
                }
            }

        } // namespace

        auto gqa_softmax::forward_next_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            configs::batch_config& batch) -> std::expected<void, status::error>
        {
            auto seq_no = batch.prompt_at(0).sequence_number();
            for (std::size_t i = 1; i < batch.total_requests(); ++i)
            {
                seq_no = std::max(seq_no, batch.prompt_at(i).sequence_number());
            }
            auto partition_size = model_planner::partition::core_tiling::sz_cache_k_col_tile;
            auto update_size    = ((seq_no / partition_size) + 1) * partition_size;
            for (std::size_t i = 0; i < (*m_kv_cache).cache_K.size(); ++i)
            {
                (*m_kv_cache)
                    .cache_K[i]
                    .update_column_size(update_size, (*m_kv_cache).cache_K[0].tile_cols());
                (*m_kv_cache)
                    .cache_V[i]
                    .update_row_size(update_size, (*m_kv_cache).cache_V[0].tile_rows());
            }
            for (auto& QKT_out : (*m_buffer).QKT_out_vec)
            {
                QKT_out.update_column_size(update_size);
            }
            for (auto& QKT_out : (*m_buffer).QKT_out_intermediate_vec)
            {
                QKT_out.update_column_size(update_size);
            }

            const bool qkv_per_node =
                !(*m_weights).weight_q_per_node.empty(); // Set by env KAI_QKV_PER_NODE=1

            // enabled using KAI_QKV_SUBHEAD (default on; get_env_size returns an
            // error for an unset variable instead of its default_value, so the
            // default must be applied with value_or here)
            static const bool qkv_subhead = []
            {
                const auto v = get_env_size("KAI_QKV_SUBHEAD", 1);
                return v.value_or(1) != 0 && simd::dispatch::kHasAmxBf16;
            }();
            const bool use_qkv_subhead = qkv_per_node && qkv_subhead;
            if (use_qkv_subhead)
            {
                static bool logged = false;
                if (!logged)
                {
                    logged = true;

                    std::println(
                        "[INFO] KAI_QKV_SUBHEAD active: decode QKV heads sliced across each "
                        "node's cores (owner core re-applies RoPE + cache writes)");
                }
            }
            // One flag per core: a partner slice raises its own flag once its
            // columns are converted into the output tile; the head's owner waits on
            // its partners before RoPE / cache finalization.
            std::vector<accum_sync_flag> qkv_sync(use_qkv_subhead ? model_planner::max_threads : 0);

            static const bool kv_windowed = []
            {
                const bool on = get_env_size("KAI_OPT_L2", 0).value_or(0) != 0;
                if (on) { std::println("[INFO] KAI_OPT_L2 active"); }
                return on;
            }();

            const auto total_requests  = batch.total_requests();
            const auto heads_per_group = model_planner::partition::heads_per_node /
                                         model_planner::partition::kv_heads_per_node;
            const auto requests_per_pass_cap =
                (*m_buffer).QKT_out_vec[0].capacity_row() / heads_per_group;
            if (requests_per_pass_cap == 0)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "QKT score buffers are too small for one row per head of a group");
            }
            const auto passes = ceil_divide(total_requests, requests_per_pass_cap);
            const auto requests_per_pass =
                passes != 0 ? ceil_divide(total_requests, passes) : std::size_t{ 1 };
            if (auto check = grouped_pass_capacity_check(*m_buffer, requests_per_pass); !check)
            {
                return check;
            }

            gqa_detail::kv_windows_t windows;
            gqa_detail::kv_win_tiles_t window_tiles;
            if (kv_windowed) {}

            const grouped_pass_args attn_args{
                .buf          = *m_buffer,
                .cache        = *m_kv_cache,
                .batch        = batch,
                .hw           = m_hw_config,
                .num_kv_heads = m_config.num_kv_heads(),
                .dk_scale     = 1.0F / std::sqrt(static_cast<float>(m_config.dk())),
                .qkv_per_node = qkv_per_node,
            };

            std::vector<accum_sync_flag> attn_sync(passes * model_planner::max_threads);

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid               = static_cast<std::size_t>(omp_get_thread_num());
                auto attn_cache_kv_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

                if (qkv_per_node)
                {
                    // Per numa OKV groups. Each vertical tile represents 1 head.
                    auto qkv_idx     = model_planner::get_attn_qkv_per_node_idx(m_hw_config, tid);
                    auto total_cores = m_hw_config.cores_per_numa();
                    auto local_tid   = tid % total_cores;

                    const auto kv_tiles = (*m_weights).weight_k_per_node[qkv_idx].vertical_tiles();
                    const auto q_tiles  = (*m_weights).weight_q_per_node[qkv_idx].vertical_tiles();

                    // Row-tile of the cache part where this node's KV heads start.
                    // Several nodes can share one cache part, and each contributes
                    // kv_tiles heads -- so the offset counts HEAD TILES, not nodes.
                    // (They coincide only at one KV head per node, which is why the
                    // node-counting version survived on 4-KV-head models.)
                    const auto nodes_per_cache_part = model_planner::partition::nodes /
                                                      model_planner::partition::attn_cache_KV_parts;
                    auto cache_tile_offset = (qkv_idx % nodes_per_cache_part) * kv_tiles;

                    const auto total_qkv_tiles = (2 * kv_tiles) + q_tiles;

                    if (use_qkv_subhead && total_qkv_tiles <= total_cores)
                    {
                        // The size of tile_cols==dk
                        const auto tile_cols = (*m_weights).weight_k_per_node[qkv_idx].tile_cols();
                        // Split heads further based on cores available.
                        // Eg: If total_qkv_tiles<2*cores,then split the heads by 2.
                        std::size_t head_slice_count = 1;
                        while (((head_slice_count * 2) * total_qkv_tiles) <= total_cores &&
                               ((tile_cols / (head_slice_count * 2)) % 16) == 0)
                        {
                            head_slice_count *= 2;
                        }
                        const auto slice_cols = tile_cols / head_slice_count;

                        if (local_tid < (total_qkv_tiles * head_slice_count))
                        {
                            const auto head_id       = local_tid / head_slice_count;
                            const auto head_slice_id = local_tid % head_slice_count;
                            const auto col_begin     = head_slice_id * slice_cols;

                            if (head_id < kv_tiles)
                            {
                                auto xwk_state =
                                    kernel::kv_cache::next_token_project_head_slice_batch_qwen3(
                                        (*m_buffer).K_out[qkv_idx],
                                        (*m_buffer).K_out_intermediate[qkv_idx],
                                        input_x[0],
                                        (*m_weights).weight_k_per_node[qkv_idx],
                                        head_id,
                                        col_begin,
                                        slice_cols,
                                        batch);
                            }
                            else if (head_id < (2 * kv_tiles))
                            {
                                auto xwv_state =
                                    kernel::kv_cache::next_token_project_head_slice_batch_qwen3(
                                        (*m_buffer).V_out[qkv_idx],
                                        (*m_buffer).V_out_intermediate[qkv_idx],
                                        input_x[0],
                                        (*m_weights).weight_v_per_node[qkv_idx],
                                        head_id - kv_tiles,
                                        col_begin,
                                        slice_cols,
                                        batch);
                            }
                            else
                            {
                                auto xwq_state =
                                    kernel::kv_cache::next_token_project_head_slice_batch_qwen3(
                                        (*m_buffer).Q_out[qkv_idx],
                                        (*m_buffer).Q_out_intermediate[qkv_idx],
                                        input_x[0],
                                        (*m_weights).weight_q_per_node[qkv_idx],
                                        head_id - (2 * kv_tiles),
                                        col_begin,
                                        slice_cols,
                                        batch);
                            }

                            if (head_slice_id != 0) { accum_notify(qkv_sync[tid], ACC_DONE); }
                            else
                            {
                                const auto unit_first =
                                    (tid - local_tid) + (head_id * head_slice_count);
                                for (std::size_t p = 1; p < head_slice_count; ++p)
                                {
                                    accum_wait_while(qkv_sync[unit_first + p], ACC_PENDING);
                                }
                                if (head_id < kv_tiles)
                                {
                                    auto fin =
                                        kernel::kv_cache::next_token_finalize_cache_K_batch_qwen3(
                                            (*m_buffer).K_out[qkv_idx],
                                            m_rope,
                                            (*m_weights).k_norm,
                                            m_config.rms_norm_eps(),
                                            (*m_kv_cache).cache_K,
                                            head_id,
                                            attn_cache_kv_idx,
                                            batch,
                                            cache_tile_offset);
                                }
                                else if (head_id < (2 * kv_tiles))
                                {
                                    auto fin = kernel::kv_cache::next_token_finalize_cache_V_batch(
                                        (*m_buffer).V_out[qkv_idx],
                                        (*m_kv_cache).cache_V,
                                        head_id - kv_tiles,
                                        attn_cache_kv_idx,
                                        batch,
                                        cache_tile_offset);
                                }
                                else
                                {
                                    auto fin =
                                        kernel::kv_cache::next_token_finalize_rope_batch_qwen3(
                                            (*m_buffer).Q_out[qkv_idx],
                                            m_rope,
                                            (*m_weights).q_norm,
                                            m_config.rms_norm_eps(),
                                            head_id - (2 * kv_tiles),
                                            batch);
                                }
                            }
                        }
                    }
                    else
                    {
#pragma warning("does not support if K+V>=24 per head")
                        // One core computes either K,V or Q head tiles;
                        const auto kv_tiles =
                            (*m_weights).weight_k_per_node[qkv_idx].vertical_tiles();

                        const std::size_t total_kplusv = 2 * kv_tiles;
                        const std::size_t k_per_node   = kv_tiles;

                        auto group_cores =
                            total_kplusv + (*m_weights).weight_q_per_node[qkv_idx].vertical_tiles();
                        auto num_groups = 1;
                        auto group      = local_tid / group_cores;
                        auto group_tid  = local_tid % group_cores;

                        auto total_reqs  = batch.total_requests();
                        auto group_rows  = (total_reqs + num_groups - 1) / num_groups;
                        auto batch_begin = group * group_rows;
                        auto batch_end   = std::min(total_reqs, batch_begin + group_rows);

                        if (group < num_groups && batch_begin < batch_end)
                        {
                            if (group_tid < k_per_node)
                            {
                                auto xwk_state = kernel::kv_cache::
                                    next_token_compute_and_update_cache_K_batch_qwen3(
                                        (*m_buffer).K_out[qkv_idx],
                                        (*m_buffer).K_out_intermediate[qkv_idx],
                                        input_x[0],
                                        (*m_weights).weight_k_per_node[qkv_idx],
                                        m_rope,
                                        (*m_weights).k_norm,
                                        m_config.rms_norm_eps(),
                                        (*m_kv_cache).cache_K,
                                        k_per_node,
                                        group_tid,
                                        attn_cache_kv_idx,
                                        batch,
                                        cache_tile_offset,
                                        batch_begin,
                                        batch_end);
                            }
                            else if (group_tid < (2 * k_per_node))
                            {
                                auto xwv_state = kernel::kv_cache::
                                    next_token_compute_and_update_cache_V_batch_qwen3(
                                        (*m_buffer).V_out[qkv_idx],
                                        (*m_buffer).V_out_intermediate[qkv_idx],
                                        input_x[0],
                                        (*m_weights).weight_v_per_node[qkv_idx],
                                        (*m_kv_cache).cache_V,
                                        k_per_node,
                                        group_tid - k_per_node,
                                        attn_cache_kv_idx,
                                        batch,
                                        cache_tile_offset,
                                        batch_begin,
                                        batch_end);
                            }
                            else
                            {
                                auto xwq_state =
                                    kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_norm_rope_batch(
                                        (*m_buffer).Q_out[qkv_idx],
                                        (*m_buffer).Q_out_intermediate[qkv_idx],
                                        input_x[0],
                                        (*m_weights).weight_q_per_node[qkv_idx],
                                        m_rope,
                                        (*m_weights).q_norm,
                                        m_config.rms_norm_eps(),
                                        group_cores - (2 * k_per_node),
                                        group_tid - (2 * k_per_node),
                                        batch,
                                        batch_begin,
                                        batch_end);
                            }
                        }
                    }
                }
                else
                {
                    auto attn_wkv_idx = model_planner::get_attn_wkv_idx(m_hw_config, tid);
                    auto attn_wq_idx  = model_planner::get_attn_wq_idx(m_hw_config, tid);

                    auto total_cores   = m_hw_config.cores_per_socket();
                    auto local_tid     = tid % total_cores;
                    auto cores_per_ops = total_cores / 3;

                    auto kv_tile_base =
                        attn_wkv_idx * (*m_buffer).K_out[attn_wkv_idx].vertical_tiles();
                    auto kv_heads_per_cache_part =
                        m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                    auto cache_part_base = kv_tile_base / kv_heads_per_cache_part;
                    auto cache_tile_off  = kv_tile_base % kv_heads_per_cache_part;

                    if (local_tid < cores_per_ops)
                    {
                        auto xwk_state =
                            kernel::kv_cache::next_token_compute_and_update_cache_K_batch_qwen3(
                                (*m_buffer).K_out[attn_wkv_idx],
                                (*m_buffer).K_out_intermediate[attn_wkv_idx],
                                input_x[0],
                                (*m_weights).weight_k[attn_wkv_idx],
                                m_rope,
                                (*m_weights).k_norm,
                                m_config.rms_norm_eps(),
                                (*m_kv_cache).cache_K,
                                cores_per_ops,
                                local_tid % cores_per_ops,
                                cache_part_base,
                                batch,
                                cache_tile_off);
                    }
                    else if (local_tid < (cores_per_ops * 2))
                    {
                        auto xwv_state =
                            kernel::kv_cache::next_token_compute_and_update_cache_V_batch_qwen3(
                                (*m_buffer).V_out[attn_wkv_idx],
                                (*m_buffer).V_out_intermediate[attn_wkv_idx],
                                input_x[0],
                                (*m_weights).weight_v[attn_wkv_idx],
                                (*m_kv_cache).cache_V,
                                cores_per_ops,
                                local_tid % cores_per_ops,
                                cache_part_base,
                                batch,
                                cache_tile_off);
                    }
                    // utilize all the cores as q heads can be more for larger models
                    {
                        auto xwq_state =
                            kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_norm_rope_batch(
                                (*m_buffer).Q_out[attn_wq_idx],
                                (*m_buffer).Q_out_intermediate[attn_wq_idx],
                                input_x[0],
                                (*m_weights).weight_q[attn_wq_idx],
                                m_rope,
                                (*m_weights).q_norm,
                                m_config.rms_norm_eps(),
                                m_hw_config.cores_per_socket(),
                                local_tid,
                                batch);
                    }
                }

#pragma omp barrier

                for (std::size_t pass_no = 0, pass_first = 0; pass_first < total_requests;
                     pass_first += requests_per_pass, ++pass_no)
                {
                    const auto pass_requests =
                        std::min(requests_per_pass, total_requests - pass_first);
                    auto* pass_sync = attn_sync.data() + (pass_no * model_planner::max_threads);
                    if (kv_windowed) {}

                    {
                        grouped_pass_worker(attn_args, pass_first, pass_requests, pass_sync);
                    }
                }

#pragma omp barrier

                {
                    auto local_tid   = tid % m_hw_config.cores_per_socket();
                    auto attn_wo_idx = model_planner::get_attn_wo_idx(m_hw_config, tid);
                    auto total_cores = m_hw_config.cores_per_socket();

                    auto wo_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging(
                        output_x[0].view(),
                        (*m_buffer).wo_out_intermediate[attn_wo_idx].view(),
                        (*m_buffer).QkTV_out[0].view(),
                        (*m_weights).weight_o[attn_wo_idx].view(),
                        (attn_wo_idx * (*m_weights).weight_o[0].cols()),
                        total_cores,
                        local_tid);
                }
            }

            return {};
        }

        auto gqa_softmax::resize_for_next_token_generation(std::size_t rows)
            -> std::expected<void, status::error>
        {
            if (auto first_error =
                    status::check_error(m_buffer->resize_for_next_token_generation(rows)))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto gqa_softmax::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error((*m_buffer).reset()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto gqa_softmax::reset_kv_cache() -> std::expected<void, status::error>
        {
            for (std::size_t i = 0; i < (*m_kv_cache).cache_K.size(); ++i)
            {
                if (auto first_error = status::check_error(
                        (*m_kv_cache)
                            .cache_K[i]
                            .update_column_size(
                                model_planner::partition::node_tiling::sz_cache_k_col_tile,
                                model_planner::partition::core_tiling::sz_cache_k_col_tile),
                        (*m_kv_cache)
                            .cache_V[i]
                            .update_row_size(
                                model_planner::partition::node_tiling::sz_cache_k_col_tile,
                                model_planner::partition::core_tiling::sz_cache_k_col_tile)))
                {
                    return first_error->propagate();
                }
                std::ranges::fill((*m_kv_cache).cache_K[i].data(), 0);
                std::ranges::fill((*m_kv_cache).cache_V[i].data(), 0);
            }

            return {};
        }

    } // namespace component
} // namespace qk_norm