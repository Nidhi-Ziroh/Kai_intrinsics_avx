#include "gqa_softmax_act.hpp"

#include "components/attention/gqa/grouped_pass_detail.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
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

// =================================================================================================
// gqa_softmax: grouped-query attention with a causal softmax and a Q/K/V bias.
//
// Used by the Qwen2.5, Llama-3.x and Phi-4 decoders; models without a bias - pass zero biases.
// gqa_qwen3/gqa_softmax_act.cpp is a standalone copy of this file with QK-norm in place of the
// bias, so a structural fix made here usually has to be ported there too.
//
// Entry points
//   forward_parallel_batch       prefill of a packed batch of prompts; the only prefill path
//                                that computes anything
//   forward_next_parallel        decode, exactly one request (GEMV kernels)
//   forward_next_parallel_batch  decode, one new token for each of N requests (GEMM kernels)
//
// Work split. Example: the 96-core layout, Qwen2.5-7B (28 Q heads, 4 KV heads, dk 128).
//   2 sockets x 2 NUMA nodes x 24 cores. Socket s owns Q heads [14s, 14s + 14) and KV heads
//   {2s, 2s + 1}. model_planner::partition::heads_per_node and kv_heads_per_node (14 and 2) are
//   per SOCKET, despite the name. The Q/K/V/O weights are split per socket (weight_*[s]).
//   Prefill also splits the token stream into two "x windows", and node n computes window n % 2
//   for its socket's heads, so each (socket, window) pair gets its own NUMA node. Many
//   expressions below hardcode that layout: `node / 2` means socket and `node % 2` means window.
//   Both still hold for single-node layouts (node == 0), but not for a machine with one NUMA
//   node per socket.
//
// Index helpers
//   model_planner::get_*_idx(hw, tid) returns the entry of a buffer or weight vector that lives
//   on the NUMA node of thread tid. The tables are in the model's partition header, e.g.
//   model_qwen_25_1_7b.hpp::i_xeon_96c. Threads are assumed pinned, so thread tid runs on core
//   tid, and hw.get_node_id(tid) = tid / cores_per_numa.
//
// KV cache (kv_cache.cpp)
//   cache_K/V[slot * attn_cache_KV_parts + part]. Each part holds
//   kv_heads_per_cache_part = num_kv_heads / attn_cache_KV_parts heads, as one dk-wide row tile
//   of K (stored transposed, dk x seq) and one dk-wide column tile of V (seq x dk), both in the
//   packed B layout the GEMM kernels read. One sequence tile is core_tiling::sz_cache_k_col_tile
//   positions. The logical width grows to cover the longest sequence (update_*_size); the
//   capacity is KAI_CACHE_KV_SZ.
//   Slot: prefill writes to prompt.partition_id(), the fixed per-prompt KV slot that the runtime
//   assigns. Every decode path, both here and in the kv_cache_gemm kernels, uses
//   prompt.prompt_id() instead. The two agree only while callers number prompts 0..N-1 in
//   submission order, which every current caller does. LATENT BUG: a caller-chosen id (e.g.
//   1001) indexes past the end of cache_K, and a permuted order decodes each request against
//   another prompt's cache.
//
// Invariants every path relies on
//   * core_tiling::sz_x_row_M == core_tiling::sz_cache_k_col_tile (both come from KAI_X_SZ), so
//     one Q/K row tile of the token stream is exactly one key tile of the cache.
//   * Each prompt starts on a key-tile boundary of the packed stream (the runtime pads every
//     prompt to max(32, sz_cache_k_col_tile)), and prefill_offset is a multiple of a key tile.
//   * Cache V rows past a request's current position are zero. reset_kv_cache() zero-fills the
//     cache, and prefill zeroes pad rows. Decode multiplies whole V tiles against a score row
//     whose tail past `len` holds stale probabilities, so this keeps that tail's contribution 0.
//
// =================================================================================================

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
        // RoPE table covers every position a prompt can reach: prompt buffer plus KV capacity.
        // get_env_size returns an error (not its default) for an unset variable, so both
        // variables MUST be set: an unset one makes this `*` dereference an error value.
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

    // No-op, kept only for the interface. Prefill must go through forward_parallel_batch.
    [[deprecated("use parallel batch")]]
    auto gqa_softmax::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        return {};
    }

    // Prefill. Stages (each one is an OMP region or a serial block; the implicit barrier at the
    // end of a region is what orders consecutive stages):
    //   0. Split the packed, tile-padded token stream into x windows.
    //   1. Tile maps: which prompt owns each Q row tile, and that tile's prompt-local position
    //      (used for RoPE, the causal mask and cache placement).
    //   2. Q/K/V projection (+ bias, + RoPE on Q and K) of the node's window.
    //   3. Zero pad rows, then copy each prompt's K/V tiles into its cache slot.
    //   4. S = Q.K^T per head, against the cache (so a chunk also sees earlier chunks).
    //   5. P = causal softmax(S / sqrt(dk)), fp32 -> bf16.
    //   6. O = P.V per head.
    //   7. output_x = O.W_o, each socket writing its half of the output columns.
    auto gqa_softmax::forward_parallel_batch(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        const utils::bitmask& mask,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        // Stage 0: the packed stream (mask.size() tokens, every prompt padded to a key-tile
        // boundary) is split into input_x_parts x windows. Window 0 gets half the tokens
        // rounded up to whole row tiles and window 1 the rest; with one part, window 0 is the
        // whole stream. Tile counts use k_partition, which equals sz_x_row_M (see the header
        // invariants), so ceil(tokens_per_part / k) is exactly window 0's tile count.
        auto total_padded_tokens  = mask.size();
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(total_padded_tokens, x_partition);
        auto tokens_at_first_part = std::min(
            total_padded_tokens,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1) { tokens_at_last_part = total_padded_tokens - tokens_at_first_part; }

        auto k_partition               = model_planner::partition::core_tiling::sz_cache_k_col_tile;
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

        // Stage 1: one tile map per x window. Prompts are concatenated, and each one spans one
        // or more key tiles. An entry describes one Q row tile that holds real tokens of prompt
        // p: its row tile inside the window (tile_index), p's batch position (prompt), and the
        // prompt-local position of its first token, prefill_offset included (sequence_number).
        // Entries are ordered by prompt, then by tile; pad-only tiles get no entry.
        // Exactly two windows are hardcoded here (std::array<..., 2>, `w < 2`, `node % 2`), so
        // a layout needs input_x_parts <= 2.
#pragma message("Supports only 96 cores currently")
        std::array<std::vector<kernel::kv_cache::tile_prompt>, 2> window_tile_map;

        std::array<std::vector<std::size_t>, 2> window_rope_positions;
        std::vector<std::size_t> prompt_key_tiles(batch.total_requests());

        const auto num_prompts                       = batch.total_requests();
        const std::array<std::size_t, 2> window_size = { active_tile_in_first_part,
                                                         active_tile_in_last_part };

        // Per prompt: first key tile in the packed stream, key tiles of real tokens in this
        // call, and prompt_key_tiles_acc = key tiles the prompt attends to, including the
        // tiles earlier chunks already put in the cache (prefill_offset).
        std::vector<std::size_t> prompt_tile_start(num_prompts);
        std::vector<std::size_t> prompt_prefill_offset(num_prompts);
        std::vector<std::size_t> prompt_key_tiles_acc(num_prompts);
        for (std::size_t p = 0; p < num_prompts; ++p)
        {
            auto& prompt_meta        = batch.prompt_at(p);
            prompt_tile_start[p]     = prompt_meta.start_index() / k_partition;
            prompt_key_tiles[p]      = ceil_divide(prompt_meta.input_size(), k_partition);
            prompt_prefill_offset[p] = prompt_meta.prefill_offset();
            prompt_key_tiles_acc[p] =
                ceil_divide(prompt_meta.prefill_offset() + prompt_meta.input_size(), k_partition);
        }

        for (std::size_t w = 0; w < 2; ++w)
        {
            const auto window_begin = w * active_tile_in_first_part;
            const auto window_end   = window_begin + window_size[w];

            // offset[p] = index of prompt p's first entry in this window (a prefix sum over the
            // prompts' tiles clipped to the window), so the parallel fill below needs no sync.
            std::vector<std::size_t> offset(num_prompts + 1, 0);
            for (std::size_t p = 0; p < num_prompts; ++p)
            {
                const auto begin = std::max(prompt_tile_start[p], window_begin);
                const auto end   = std::min(prompt_tile_start[p] + prompt_key_tiles[p], window_end);
                offset[p + 1]    = offset[p] + (end > begin ? end - begin : 0);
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

        // Stage 2: projections. All cores of a node work on the node's window
        // (input_x[input_x_idx]) against the socket's weights, each kernel splitting its output
        // tiles over the node's cores. Results go to the node's own K_out/V_out/Q_out part.
        // RoPE takes the per-tile positions from stage 1, so every prompt starts at its own
        // position 0 (+ prefill_offset). Only the window's actual_tiles row tiles are computed.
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

            auto xwk_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope_batch(
                (*m_buffer).K_out[attn_out_KV_idx],
                (*m_buffer).K_out_intermediate[attn_out_KV_idx],
                input_x[input_x_idx],
                (*m_weights).weight_k[attn_wk_idx],
                (*m_weights).bias_k_fp32.value()[attn_wk_idx],
                m_rope,
                rope_positions,
                actual_tiles,
                m_hw_config.cores_per_numa(),
                local_tid);

            auto xwv_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias(
                (*m_buffer).V_out[attn_out_KV_idx],
                (*m_buffer).V_out_intermediate[attn_out_KV_idx],
                input_x[input_x_idx],
                (*m_weights).weight_v[attn_wk_idx],
                (*m_weights).bias_v_fp32.value()[attn_wk_idx],
                actual_tiles,
                m_hw_config.cores_per_numa(),
                local_tid);

            auto attn_wq_idx    = model_planner::get_attn_wq_idx(m_hw_config, tid);
            auto attn_out_Q_idx = model_planner::get_attn_out_Q_idx(m_hw_config, tid);

            auto xwq_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope_batch(
                (*m_buffer).Q_out[attn_out_Q_idx],
                (*m_buffer).Q_out_intermediate[attn_out_Q_idx],
                input_x[input_x_idx],
                (*m_weights).weight_q[attn_wq_idx],
                (*m_weights).bias_q_fp32.value()[attn_wq_idx],
                m_rope,
                rope_positions,
                actual_tiles, // Input on each partion of x
                m_hw_config.cores_per_numa(),
                local_tid);
        }

        // Stage 3 (serial, one thread): for every node's window and every prompt that
        // overlaps it,
        //   a) zero the pad rows of the prompt's last tile in K_out/V_out/Q_out. The bias makes
        //      them non-zero. Zeroing V is load-bearing: decode multiplies whole V tiles against
        //      score rows whose tail past `len` is stale (see the header invariants), so a
        //      non-zero pad V row would leak into later tokens. Pad K and Q rows only feed
        //      scores that no real token reads.
        //   b) copy the prompt's K tiles (transposed) and V tiles into its cache slot, starting
        //      at cache tile (first tile - prompt start) + prefill_offset / k.
        // K_out/V_out/Q_out are indexed by node here, which assumes attn_out_KV_idx and
        // attn_out_Q_idx are the identity (true on 96c). pack_b has no OMP inside, so this
        // stage's cost grows with prompt length x KV heads on a single core.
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
                auto tile_end   = tile_start + ceil_divide(prompt_meta.input_size(), k_partition);

                auto begin = std::max(tile_start, window_begin);
                auto end   = std::min(tile_end, window_end);
                if (begin >= end) { continue; }

                // Sets pad rows of the prompt's last active tile to zeros; Populated due to bias;
                auto actual_rows =
                    prompt_meta.input_size() % model_planner::partition::core_tiling::sz_x_row_M;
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
                            (last_active_tile_K.rows() - actual_rows) * last_active_tile_K.cols() *
                                2);
                        std::memset(
                            last_active_tile_V.data_handle() +
                                (actual_rows * last_active_tile_V.cols()),
                            0,
                            (last_active_tile_V.rows() - actual_rows) * last_active_tile_V.cols() *
                                2);
                    }
                    for (int n = 0; n < (*m_buffer).Q_out[0].vertical_tiles(); ++n)
                    {
                        auto last_active_tile_Q = (*m_buffer).Q_out[node].tile(local_last, n);

                        std::memset(
                            last_active_tile_Q.data().data() +
                                (actual_rows * last_active_tile_Q.cols()),
                            0,
                            (last_active_tile_Q.rows() - actual_rows) * last_active_tile_Q.cols() *
                                2);
                    }
                }

                auto src_tile_start = begin - window_begin; // tile within K_out[node]

                // Truncating division: relies on prefill_offset being a whole number of tiles.
                auto cache_tile_start =
                    (begin - tile_start) + (prompt_meta.prefill_offset() / k_partition);

                // K_out[node] holds one dk-wide column tile per KV head of the node's socket.
                // Global KV head -> (cache part, row tile inside the part).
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

        // Stage 4: S = Q.K^T. Only the first cores_per_head * heads_per_node cores of each node
        // take part (14 on Qwen2.5-7B 96c). Every one of them walks all of the socket's Q
        // heads, and for each head the kernel splits that head's causal (row tile, key tile)
        // pairs over the qkt_cores participants. Keys are read from the cache (stage 3), so a
        // chunk also attends to earlier chunks of its prompt. fp32 scores go to
        // QkT_out_intermediate[get_attn_out_QKT_idx(...)], i.e. node * heads_per_node + h on
        // 96c, one score tile per Q row tile, columns = prompt-local key positions.
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id        = m_hw_config.get_node_id(tid);
            auto local_core_tid = tid % m_hw_config.cores_per_numa();
            if (local_core_tid < (model_planner::partition::cores_per_head *
                                  model_planner::partition::heads_per_node))
            {
                // cores_per_head, head_core_id and the head_index / attn_QKT_out_idx computed
                // before the loop are unused (both are recomputed per head inside it); the
                // qwen3 copy of this file dropped them.
                auto total_heads_per_node    = model_planner::partition::heads_per_node;
                auto total_kv_heads_per_node = model_planner::partition::kv_heads_per_node;
                auto cores_per_head          = model_planner::partition::cores_per_head;
                auto head_core_id            = local_core_tid % cores_per_head;

                auto head_index = model_planner::partition::gqa_head_id_for_core[tid];

                auto attn_QKT_out_idx =
                    model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);
                auto attn_Q_idx = model_planner::get_attn_out_Q_idx(m_hw_config, tid);

                const auto& tile_map = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];

                // cache_K_views[g][p]: the cache part holding the socket's local KV head g for
                // prompt p. The kernel picks the prompt's view from each tile-map entry.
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
                    model_planner::partition::cores_per_head *
                        model_planner::partition::heads_per_node);
                // h = the head's Q tile inside Q_out; heads [g * heads_per_group, (g + 1) *
                // heads_per_group) share local KV head g.
                for (int h = 0; h < total_heads_per_node; h++)
                {
                    head_index = ((node_id / 2) * total_heads_per_node) + h;
                    auto heads_per_group =
                        total_heads_per_node / model_planner::partition::kv_heads_per_node;
                    auto local_kv = h / heads_per_group;
                    auto kv_head  = ((node_id / 2) * total_kv_heads_per_node) + local_kv;
                    attn_QKT_out_idx =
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

        // Stage 5: causal softmax, fp32 -> bf16 (QkT_out). All cores of a node take the node's
        // (head, row tile) pairs round-robin. Row i of tile tm is query position seq + i, with
        // seq = tile_map[tm].sequence_number, and it sees keys [0, seq + i]. Masked columns
        // are zeroed only up to the causal edge rounded up to a key tile (valid_cols), which is
        // as far as stage 6 reads. head_id = node * heads_per_node + h matches
        // get_attn_out_QKT_idx only when input_x_parts == 2 or there is a single node.
        //
        // BUG: tile_map[tm] assumes entry tm describes window row tile tm. That holds
        // only if the prompts cover the window with no pad-only tiles. The runtime pads prompts
        // to max(32, k), so with KAI_X_SZ < 32 a short prompt leaves a pad-only tile. Every
        // later prompt in the window then gets another tile's causal offset (wrong output), and
        // tm can run past tile_map.size() (out-of-bounds read). The same happens if a chunk of
        // pure padding (input_size 0, empty map) ever reaches here. Stages 4 and 6 are safe:
        // they iterate the entries and use entry.tile_index. Fix: iterate the tile-map entries
        // here too, or build a dense row tile -> entry table.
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
            for (std::size_t w = local_tid; w < tiles_in_node; w += m_hw_config.cores_per_numa())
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

        // Stage 6: O = P.V. The core -> (Q head, KV head) mapping comes from
        // gqa_head_id_for_core / gqa_kv_head_id_for_core; 1000 marks an idle core, which the
        // guard below already excludes. The head's (row tile, V tile) pairs are split across
        // its cores_per_head cores (split-K). Each core writes fp32 partial sums, one slot per
        // row tile, into its own QkTV_partial_buffers[tid], which is zeroed first because a core
        // may get no pair for a row tile its siblings do. A binary-tree reduction folds the
        // partials into the head's first core (head_core_id 0), which converts them to bf16 in
        // QkTV_out[window].tile(tm, global head). With cores_per_head == 1 (Qwen2.5-7B 96c)
        // the tree loop does nothing. thread_sync is fresh per call, so every flag starts at
        // ACC_PENDING.
        std::vector<accum_sync_flag> thread_sync(model_planner::max_threads);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id        = m_hw_config.get_node_id(tid);
            auto local_core_tid = tid % m_hw_config.cores_per_numa();
            if (local_core_tid < (model_planner::partition::cores_per_head *
                                  model_planner::partition::heads_per_node))
            {
                auto cores_per_head = model_planner::partition::cores_per_head;
                auto head_core_id   = local_core_tid % cores_per_head;

                auto head_index    = model_planner::partition::gqa_head_id_for_core[tid];
                auto kv_head_index = model_planner::partition::gqa_kv_head_id_for_core[tid];

                auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                auto attn_cache_V_idx    = kv_head_index / kv_heads_per_cache_part;
                auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                auto attn_out_QKTV_idx = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);

                auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();
                std::ranges::fill(partial_view.data().begin(), partial_view.data().end(), 0);

                auto attn_QKT_out_idx =
                    model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);

                const auto& tile_map = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];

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

                // One partial slot = one row tile of output rows (tile_rows x dk floats).
                auto actual_tiles = (node_id % x_partition) != 0 ? active_tile_in_last_part
                                                                 : active_tile_in_first_part;
                auto slot         = cache_V_views[0].tile_rows() * partial_view.cols();
                auto active       = actual_tiles * slot;
                auto group_base   = tid - head_core_id;
                // Binary tree over the head's cores. At stride s, a core whose id is a multiple
                // of 2s adds partner id + s. Any other core has already summed its subtree, so it
                // publishes that and stops. The root (id 0) never publishes: nobody waits on it.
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
                            (*m_buffer).QkTV_out[attn_out_QKTV_idx].tile(tm, head_index).data());
                    }
                }
            }
        }

        // Stage 7: output_x[window] = QkTV_out[window] . W_o. W_o is split by OUTPUT columns
        // per socket (weight_o[s]: all heads in, columns [s * cols, (s + 1) * cols) out), so
        // no cross-socket sum is needed: each node writes its socket's column half of its
        // window, at merging_ptr. This needs every head of QkTV_out (both sockets), which the
        // end of stage 6's region guarantees.
        // Perf note (unmeasured): this overload multiplies every QkTV_out row tile
        // (KAI_BUFFER_IN_SZ / 2 rows after reset()), not just the window's actual_tiles. The
        // kernel's actual_tiles overload exists but is not used here.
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

    // Decode for a single request (batch size 1). seq_no is the new token's position. Steps:
    //   1. Grow the logical width of the caches and score buffers to cover seq_no.
    //   2. Per socket, the cores split into thirds: K (GEMV + bias + RoPE, appended to the
    //      cache), V (GEMV + bias, appended) and Q (GEMV + bias + RoPE).
    //   3. Scores: cores_per_head_next cores per Q head (gqa_next_head_id_for_core), each
    //      taking a share of the key tiles.
    //   4. Softmax per head over [0, seq_no]: scale, softmax, bf16.
    //   5. P.V: the same cores split the V tiles, then tree-reduce into the head's first core,
    //      which writes QkTV_out[0].tile(0, head).
    //   6. output_x[0] = QkTV_out[0] . W_o, with W_o split by output columns per socket.
    // The cache slot is prompt_id(), not partition_id(); see the header.
    auto gqa_softmax::forward_next_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        auto seq_no = batch.prompt_at(0).sequence_number();

        // Step 1. Round up to whole key tiles. Every slot's slab is resized, not just this
        // request's. The resize results are ignored: at capacity (KAI_CACHE_KV_SZ) the size just
        // stays put, and only the runtime's validate_kv_cache clamp keeps seq_no below that.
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
        for (auto& QKT_out : (*m_buffer).QKT_out_vec) { QKT_out.update_column_size(update_size); }
        for (auto& QKT_out : (*m_buffer).QKT_out_intermediate_vec)
        {
            QKT_out.update_column_size(update_size);
        }
        // Step 2. K_out/V_out/Q_out are indexed by SOCKET here (attn_wkv_idx / attn_wq_idx are
        // 0 or 1), not by node as in prefill. Socket 1 therefore writes parts allocated on socket
        // 0's node 1. The rows are single, so the cost is small, but it is cross-socket traffic.
        // K/V: the kernel maps the socket's KV head tn to global head attn_wkv_idx * tiles + tn,
        // then to (cache part, row tile), and appends the row at seq_no.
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
                auto xwk_state = kernel::kv_cache::next_token_compute_and_update_cache_K(
                    (*m_buffer).K_out[attn_wkv_idx],
                    (*m_buffer).K_out_intermediate[attn_wkv_idx],
                    input_x[0],
                    (*m_weights).weight_k[attn_wkv_idx],
                    (*m_weights).bias_k_fp32.value()[attn_wkv_idx],
                    m_rope,
                    seq_no,
                    (*m_kv_cache).cache_K,
                    batch.prompt_at(0).prompt_id() * model_planner::partition::attn_cache_KV_parts,
                    attn_wkv_idx * (*m_buffer).K_out[attn_wkv_idx].vertical_tiles(),
                    cores_per_ops,
                    local_tid % cores_per_ops);
            }
            else if (local_tid < (cores_per_ops * 2))
            {
                auto xwv_state = kernel::kv_cache::next_token_compute_and_update_cache_V(
                    (*m_buffer).V_out[attn_wkv_idx],
                    (*m_buffer).V_out_intermediate[attn_wkv_idx],
                    input_x[0],
                    (*m_weights).weight_v[attn_wkv_idx],
                    (*m_weights).bias_v_fp32.value()[attn_wkv_idx],
                    seq_no,
                    (*m_kv_cache).cache_V,
                    batch.prompt_at(0).prompt_id() * model_planner::partition::attn_cache_KV_parts,
                    attn_wkv_idx * (*m_buffer).V_out[attn_wkv_idx].vertical_tiles(),
                    cores_per_ops,
                    local_tid % cores_per_ops);
            }
            else if (local_tid < (cores_per_ops * 3))
            {
                auto xwq_state = kernel::gemm_parallel::gemv_parallel_tm_rm_tm_bias_rope(
                    (*m_buffer).Q_out[attn_wq_idx],
                    (*m_buffer).Q_out_intermediate[attn_wq_idx],
                    input_x[0],
                    (*m_weights).weight_q[attn_wq_idx],
                    (*m_weights).bias_q_fp32.value()[attn_wq_idx],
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
            if (local_core_tid < (model_planner::partition::cores_per_head_next *
                                  model_planner::partition::heads_per_node))
            {
                auto total_heads_per_node = model_planner::partition::heads_per_node;
                auto cores_per_head       = model_planner::partition::cores_per_head_next;
                auto head_core_id         = local_core_tid % cores_per_head;
                auto head_index       = model_planner::partition::gqa_next_head_id_for_core[tid];
                auto kv_head_index    = model_planner::partition::gqa_next_kv_head_id_for_core[tid];
                auto local_head_index = head_index % model_planner::partition::heads_per_node;

                auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                auto attn_cache_K_idx    = kv_head_index / kv_heads_per_cache_part;
                auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                auto attn_wq_idx = model_planner::get_attn_wq_idx(m_hw_config, tid);

                // Step 3: this core's share of head head_index's key tiles (whole tiles, so
                // columns past seq_no are computed too; step 4 ignores them). The score row is
                // QKT_out_intermediate_vec[global head]. Entries 14..27 (socket 1's heads on 96c)
                // are allocated on node 1, i.e. on socket 0: cross-socket traffic again.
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

        // Step 4: scale, softmax and bf16 over [0, seq_no] only. Columns past seq_no in
        // QKT_out_vec keep stale values from earlier steps or conversations (reset() does not
        // clear them); step 5 reads them, and the zero V rows there cancel them (header).
#pragma omp parallel for num_threads(model_planner::max_threads)
        for (std::size_t head_index = 0; head_index < m_config.num_heads(); ++head_index)
        {
            div_by_root_dk(
                (*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(0, seq_no + 1),
                m_config.dk());
            apply_softmax((*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(
                0,
                seq_no + 1)); // this is equal to the input_size params in batch

            fp32_to_bf16(
                (*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(0, seq_no + 1),
                (*m_buffer).QKT_out_vec[head_index].ith_row(0).subspan(0, seq_no + 1));
        }

        std::vector<accum_sync_flag> thread_sync(model_planner::max_threads);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id        = m_hw_config.get_node_id(tid);
            auto local_core_tid = tid % m_hw_config.cores_per_socket();
            if (local_core_tid < (model_planner::partition::cores_per_head_next *
                                  model_planner::partition::heads_per_node))
            {
                auto total_heads_per_node = model_planner::partition::heads_per_node;
                auto cores_per_head       = model_planner::partition::cores_per_head_next;
                auto head_core_id         = local_core_tid % cores_per_head;
                auto head_index       = model_planner::partition::gqa_next_head_id_for_core[tid];
                auto kv_head_index    = model_planner::partition::gqa_next_kv_head_id_for_core[tid];
                auto local_head_index = head_index % model_planner::partition::heads_per_node;

                auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                auto attn_cache_V_idx    = kv_head_index / kv_heads_per_cache_part;
                auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                auto attn_QKTV_idx = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);

                // Step 5. The kernel writes its first V tile and accumulates the rest into this
                // core's 1-row partial buffer, so the buffer needs no zeroing. It fills only the
                // partial buffer: the write to QkTV_out happens below, on the root core.
                // (reset() restores the partial buffers' row count before the next prefill.)
                (*m_buffer).QkTV_partial_buffers[tid].update_row_size(1);
                auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();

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

                    // With fewer V tiles than cores, get_gemm_block_indices gives tile i to core
                    // i, so a core >= tiles (and its whole subtree) did no work and its buffer
                    // is stale: skip it. The count is read from slot 0's slab, but every slab
                    // is resized together (step 1), so it equals this request's.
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

        // Step 6: each socket's cores compute that socket's column half of output_x[0] from all
        // heads of QkTV_out[0] (complete once step 5's region has ended).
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

        // One attention pass of batched decode, for requests [pass_first, pass_first +
        // pass_requests). Every thread of the enclosing parallel region must call it the same
        // number of times, because it contains orphaned `omp barrier`s.
        //
        // Geometry (get_grouped_pass_values). A pool is the set of cores sharing one Q_out part:
        // a socket, or a NUMA node under KAI_QKV_PER_NODE. The pool's KV heads are dealt out to
        // shards of shard_cores cores, heads_per_shard KV heads each. A KV head and its
        // heads_per_group Q heads form ONE GEMM whose M dimension is the group's Q rows, so each
        // K/V tile is streamed once per group rather than once per Q head. Qwen2.5-7B 96c,
        // per socket: pool = socket (48 cores), split into 2 shards of 24 (one NUMA node per KV
        // head), with 7 Q heads per group.
        //
        // Phase 1  S = Q.K^T. The pass's (request, key tile) pairs are flattened and split
        //          evenly over the shard's cores; each core runs its slice for every KV head of
        //          the shard. Score row b * heads_per_group + hg = request b, Q head hg of the
        //          group.
        // Phase 2  softmax(S * dk_scale) over [0, len) of each score row, fp32 -> bf16.
        // Phase 3  O = P.V. Every shard core takes a share of each request's V tiles; a tree
        //          reduction per (head group, request) item then folds the partials into the
        //          shard root (local_core 0), which writes bf16 rows of QkTV_out[0].
        // Barriers separate the phases. None is needed after phase 3: the next pass's phase 1
        // writes the fp32 score buffer, which phase 3 does not read, and the next pass's first
        // barrier comes before anything that phase 3 reads is overwritten.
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

            // seq_tiles[b] = key/value tiles covering request b's len = sequence_number + 1
            // positions. Whole tiles are processed, so columns [len, tile end) are computed too.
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

            // This core's slice [flat_begin, flat_end) of the flattened (request, tile) list.
            const auto flat_div   = flat_total / shard_cores;
            const auto flat_rem   = flat_total % shard_cores;
            const auto flat_begin = (local_core * flat_div) + std::min(local_core, flat_rem);
            const auto flat_end   = flat_begin + flat_div + (local_core < flat_rem ? 1 : 0);

            // Phase 1. g = the group's index within the pool, which is also its first Q head tile
            // (g * heads_per_group) in Q_out[q_part]. The score buffer is either the node's own
            // (score_local) or one per KV head; see grouped_pass_geom::score_part_of.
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
                        auto S_state =
                            kernel::kv_cache::gemm_parallel_tm_tm_tm_cache_k_batch_grouped_tiles(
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

            // Phase 2: score rows dealt round-robin over the shard's cores. Only [0, len) is
            // written; the bf16 tail up to the tile end keeps whatever an earlier step left there
            // (possibly another request's row), and phase 3 relies on the zero V rows beyond len
            // to cancel it (header invariant).
            for (std::size_t hs = 0; hs < heads_per_shard; ++hs)
            {
                const auto score_part = score_part_of((shard_idx * heads_per_shard) + hs);
                for (std::size_t row = local_core; row < group_rows; row += shard_cores)
                {
                    const auto len = args.batch.prompt_at(pass_first + (row / heads_per_group))
                                         .sequence_number() +
                                     1;
                    kernel::softmax_scale_to_bf16_libm(
                        args.buf.QKT_out_intermediate_vec[score_part].ith_row(row).subspan(0, len),
                        args.buf.QKT_out_vec[score_part].ith_row(row).subspan(0, len),
                        dk_scale,
                        len);
                }
            }

#pragma omp barrier

            // Phase 3. Each (head group hs, request b) is one item. Items are numbered per shard
            // (item = hs * pass_requests + b, gen = item + 1), and an item's partial rows live in
            // slot item % n_slots of every core's partial buffer. When items outnumber slots, a
            // core reusing a slot first waits until the shard root has finished item - n_slots.
            // The root finishes an item only after the whole tree has consumed that item's
            // partials, so the slot is then free on every core. Keep the numbering per shard
            // (hs, not the pool-wide g): with g, every shard after the first would wait on a
            // generation its own root never publishes, a deadlock once slots run short. Flags are
            // fresh for every pass (the caller hands each pass its own slice of attn_sync).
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
                        accum_wait_until(thread_sync[shard_base], gen - static_cast<int>(n_slots));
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

                    // Same binary tree as prefill, with generation flags instead of DONE: a core
                    // publishes `gen` once its subtree holds this item's sum.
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

                        // Cores >= v_tiles got no V tile for this item (get_gemm_block_indices
                        // gives tile i to core i when tiles < cores), so their slot still holds
                        // an older item's partial: skip them. A core that does get tiles
                        // overwrites the slot with its first tile (acc = false), so reused
                        // slots need no re-zeroing.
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

                    // Root: write request batch_no's row of each global Q head of the group, then
                    // publish gen. That both ends this item and frees its slot (see above).
                    if (local_core == 0)
                    {
                        for (std::size_t hg = 0; hg < heads_per_group; ++hg)
                        {
                            fp32_to_bf16(
                                partial_view.ith_row(partial_row + hg),
                                args.buf.QkTV_out[0].tile(0, out_head_base + hg).ith_row(batch_no));
                        }
                        accum_notify(thread_sync[tid], gen);
                    }
                }
            }
        }

    } // namespace

    // Batched decode: one new token per request; row r of input_x[0] is request r. Flow:
    //   1. (serial) Grow cache/score widths to the longest request, pick the projection
    //      variant, and split the requests into passes that fit the score buffers.
    //   2. Q/K/V projection, RoPE and cache append, in one of three variants:
    //        a. KAI_QKV_PER_NODE + KAI_QKV_SUBHEAD: per NUMA node, each head's projection is
    //           sliced by output columns over a power-of-two number of cores; the slice-0
    //           core waits for its siblings, then applies RoPE / writes the cache.
    //        b. KAI_QKV_PER_NODE: per NUMA node, one core per K head, one per V head, and
    //           q_tiles cores sharing Q.
    //        c. default: per socket, cores [0, c/3) do K and [c/3, 2c/3) do V, then ALL of the
    //           socket's cores (including the K/V cores, once done) share Q.
    //      On this branch a and b never run: weights.cpp always refuses the per-node split
    //      (see qkv_per_node below), so variant c is the only live path.
    //   3. barrier; the attention passes (grouped_pass_worker). KAI_OPT_L2 (windowed
    //      attention) is stubbed out on this branch: it only prints its [INFO] line.
    //   4. barrier; output_x[0] = QkTV_out[0] . W_o, split by output columns per socket.
    // Steps 2-4 run inside ONE parallel region. Cache slot = prompt_id(); see the header.
    auto gqa_softmax::forward_next_parallel_batch(
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        // Step 1. Same resize as forward_next_parallel, sized by the longest request.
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
        for (auto& QKT_out : (*m_buffer).QKT_out_vec) { QKT_out.update_column_size(update_size); }
        for (auto& QKT_out : (*m_buffer).QKT_out_intermediate_vec)
        {
            QKT_out.update_column_size(update_size);
        }

        // The per-node weights exist only if KAI_QKV_PER_NODE=1 was accepted at weight load.
        // On this branch it never is: in gqa_weights::build_qkv_per_node_split the
        // `if (!kHasAmxBf16)` guard is commented out, so its "[WARN] KAI_QKV_PER_NODE ignored
        // ... requires the AMX-BF16 weight layout" block runs unconditionally, even on AMX
        // machines. weight_q_per_node stays empty and qkv_per_node is always false.
        // The env-driven flags below are function-local statics: read once per process.
        const bool qkv_per_node =
            !(*m_weights).weight_q_per_node.empty(); // Set by env KAI_QKV_PER_NODE=1

        // enabled using KAI_QKV_SUBHEAD (default on; get_env_size returns an
        // error for an unset variable instead of its default_value, so the
        // default must be applied with value_or here)
        // No AMX check here, but next_token_project_head_slice_batch offsets into the weight
        // by AMX packed sub-tiles (32 x 16), so on a non-AMX build this variant would read
        // the wrong weights. It is unreachable today only because qkv_per_node is false.
        static const bool qkv_subhead = []
        {
            const auto v = get_env_size("KAI_QKV_SUBHEAD", 1);
            return v.value_or(1) != 0;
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

        // Passes: a request needs heads_per_group rows of a score buffer, so one pass holds at
        // most capacity_row / heads_per_group requests (128 / 7 = 18 on Qwen2.5-7B). The requests
        // are then spread evenly over the minimum number of passes.
        const auto total_requests = batch.total_requests();
        const auto heads_per_group =
            model_planner::partition::heads_per_node / model_planner::partition::kv_heads_per_node;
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

        // KAI_OPT_L2 stub: gqa_softmax_act_l2.cpp (compute_kv_windows and the windowed worker)
        // does not exist on this branch, so windows / window_tiles stay empty and unused.
        gqa_detail::kv_windows_t windows;
        gqa_detail::kv_win_tiles_t window_tiles;
        if (kv_windowed)
        { // OPT_L2}
        }
        const grouped_pass_args attn_args{
            .buf          = *m_buffer,
            .cache        = *m_kv_cache,
            .batch        = batch,
            .hw           = m_hw_config,
            .num_kv_heads = m_config.num_kv_heads(),
            .dk_scale     = 1.0F / std::sqrt(static_cast<float>(m_config.dk())),
            .qkv_per_node = qkv_per_node,
        };

        // One flag per thread per pass: generation numbers restart at 1 in every pass.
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
                const auto total_qkv_tiles = (2 * kv_tiles) + q_tiles;

                // Row tile of the cache part where this node's KV heads start. Several nodes can
                // share one cache part, each contributing kv_tiles heads, so the offset counts
                // HEAD TILES, not nodes. (The two coincide at one KV head per node, which is how a
                // node-counting version once survived on 4-KV-head models.)
                const auto nodes_per_cache_part =
                    model_planner::partition::nodes / model_planner::partition::attn_cache_KV_parts;
                auto cache_tile_offset = (qkv_idx % nodes_per_cache_part) * kv_tiles;

                // Variant a. Core layout inside the node: head h (K heads, then V, then Q) is
                // cores [h * head_slice_count, (h + 1) * head_slice_count); the core with slice
                // id s projects output columns [s * slice_cols, (s + 1) * slice_cols) of that
                // head. The loop doubles the slice count while the node has enough cores and
                // slices stay multiples of 16 columns (AMX packed sub-tiles).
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
                            auto xwk_state = kernel::kv_cache::next_token_project_head_slice_batch(
                                (*m_buffer).K_out[qkv_idx],
                                (*m_buffer).K_out_intermediate[qkv_idx],
                                input_x[0],
                                (*m_weights).weight_k_per_node[qkv_idx],
                                (*m_weights).bias_k_per_node_fp32[qkv_idx],
                                head_id,
                                col_begin,
                                slice_cols,
                                batch);
                        }
                        else if (head_id < (2 * kv_tiles))
                        {
                            auto xwv_state = kernel::kv_cache::next_token_project_head_slice_batch(
                                (*m_buffer).V_out[qkv_idx],
                                (*m_buffer).V_out_intermediate[qkv_idx],
                                input_x[0],
                                (*m_weights).weight_v_per_node[qkv_idx],
                                (*m_weights).bias_v_per_node_fp32[qkv_idx],
                                head_id - kv_tiles,
                                col_begin,
                                slice_cols,
                                batch);
                        }
                        else
                        {
                            auto xwq_state = kernel::kv_cache::next_token_project_head_slice_batch(
                                (*m_buffer).Q_out[qkv_idx],
                                (*m_buffer).Q_out_intermediate[qkv_idx],
                                input_x[0],
                                (*m_weights).weight_q_per_node[qkv_idx],
                                (*m_weights).bias_q_per_node_fp32[qkv_idx],
                                head_id - (2 * kv_tiles),
                                col_begin,
                                slice_cols,
                                batch);
                        }

                        // Slices 1..n publish; slice 0 owns the head. RoPE needs the whole
                        // head row, so the owner waits for every sibling slice before the
                        // RoPE / cache write (release/acquire on the flags makes the siblings'
                        // column writes visible).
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
                                auto fin = kernel::kv_cache::next_token_finalize_cache_K_batch(
                                    (*m_buffer).K_out[qkv_idx],
                                    m_rope,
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
                                auto fin = kernel::kv_cache::next_token_finalize_rope_batch(
                                    (*m_buffer).Q_out[qkv_idx],
                                    m_rope,
                                    head_id - (2 * kv_tiles),
                                    batch);
                            }
                        }
                    }
                }
                else
                {
#pragma warning("does not support if K+V>=24 per head")
                    // Variant b. The pragma above is MSVC syntax; GCC/icpx ignore it, so this limit
                    // is never reported at build time. Limit: group_cores = 2 * kv_tiles + q_tiles
                    // must be <= cores_per_numa. Otherwise the Q kernel is told it has more cores
                    // than actually run (local_tid < cores_per_numa), and its last Q heads are
                    // never projected. (9 on Qwen2.5-7B.) num_groups is 1, so the batch_begin /
                    // batch_end slicing is a leftover from an earlier two-group split.
                    // One core computes either K,V or Q head tiles;
                    const auto kv_tiles = (*m_weights).weight_k_per_node[qkv_idx].vertical_tiles();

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
                            auto xwk_state =
                                kernel::kv_cache::next_token_compute_and_update_cache_K_batch(
                                    (*m_buffer).K_out[qkv_idx],
                                    (*m_buffer).K_out_intermediate[qkv_idx],
                                    input_x[0],
                                    (*m_weights).weight_k_per_node[qkv_idx],
                                    (*m_weights).bias_k_per_node_fp32[qkv_idx],
                                    m_rope,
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
                            auto xwv_state =
                                kernel::kv_cache::next_token_compute_and_update_cache_V_batch(
                                    (*m_buffer).V_out[qkv_idx],
                                    (*m_buffer).V_out_intermediate[qkv_idx],
                                    input_x[0],
                                    (*m_weights).weight_v_per_node[qkv_idx],
                                    (*m_weights).bias_v_per_node_fp32[qkv_idx],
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
                                kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope_batch(
                                    (*m_buffer).Q_out[qkv_idx],
                                    (*m_buffer).Q_out_intermediate[qkv_idx],
                                    input_x[0],
                                    (*m_weights).weight_q_per_node[qkv_idx],
                                    (*m_weights).bias_q_per_node_fp32[qkv_idx],
                                    m_rope,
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
                // Variant c (per socket). kv_tile_base = the socket's first global KV head;
                // cache_part_base / cache_tile_off = its (cache part, row tile). The kernels
                // spill the socket's later heads into the following parts / tiles.
                auto attn_wkv_idx = model_planner::get_attn_wkv_idx(m_hw_config, tid);
                auto attn_wq_idx  = model_planner::get_attn_wq_idx(m_hw_config, tid);

                auto total_cores   = m_hw_config.cores_per_socket();
                auto local_tid     = tid % total_cores;
                auto cores_per_ops = total_cores / 3;

                auto kv_tile_base = attn_wkv_idx * (*m_buffer).K_out[attn_wkv_idx].vertical_tiles();
                auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                auto cache_part_base = kv_tile_base / kv_heads_per_cache_part;
                auto cache_tile_off  = kv_tile_base % kv_heads_per_cache_part;

                if (local_tid < cores_per_ops)
                {
                    auto xwk_state = kernel::kv_cache::next_token_compute_and_update_cache_K_batch(
                        (*m_buffer).K_out[attn_wkv_idx],
                        (*m_buffer).K_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_k[attn_wkv_idx],
                        (*m_weights).bias_k_fp32.value()[attn_wkv_idx],
                        m_rope,
                        (*m_kv_cache).cache_K,
                        cores_per_ops,
                        local_tid % cores_per_ops,
                        cache_part_base,
                        batch,
                        cache_tile_off);
                }
                else if (local_tid < (cores_per_ops * 2))
                {
                    auto xwv_state = kernel::kv_cache::next_token_compute_and_update_cache_V_batch(
                        (*m_buffer).V_out[attn_wkv_idx],
                        (*m_buffer).V_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_v[attn_wkv_idx],
                        (*m_weights).bias_v_fp32.value()[attn_wkv_idx],
                        (*m_kv_cache).cache_V,
                        cores_per_ops,
                        local_tid % cores_per_ops,
                        cache_part_base,
                        batch,
                        cache_tile_off);
                }
                // utilize all the cores as q heads can be more for larger models
                {
                    auto xwq_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope_batch(
                        (*m_buffer).Q_out[attn_wq_idx],
                        (*m_buffer).Q_out_intermediate[attn_wq_idx],
                        input_x[0],
                        (*m_weights).weight_q[attn_wq_idx],
                        (*m_weights).bias_q_fp32.value()[attn_wq_idx],
                        m_rope,
                        m_hw_config.cores_per_socket(),
                        local_tid,
                        batch);
                }
            }

            // Step 3: every Q row and every cache append of this step must be complete before any
            // core reads them.
#pragma omp barrier

            for (std::size_t pass_no = 0, pass_first = 0; pass_first < total_requests;
                 pass_first += requests_per_pass, ++pass_no)
            {
                const auto pass_requests = std::min(requests_per_pass, total_requests - pass_first);
                auto* pass_sync = attn_sync.data() + (pass_no * model_planner::max_threads);
                // Windowed attention is stubbed out (see above), and there is no `else` here:
                // the full-cache grouped pass runs for every pass whatever KAI_OPT_L2 says.
                if (kv_windowed)
                {
                    // OPT L2
                }

                {
                    grouped_pass_worker(attn_args, pass_first, pass_requests, pass_sync);
                }
            }

            // Step 4: W_o reads every head of QkTV_out[0], written by shard roots of both sockets.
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

    // Shrinks every slab back to its prefill width and zero-fills its whole storage (data()
    // spans the capacity, not just the logical size). The decode "V rows past the current
    // position are zero" invariant (see the header) depends on this running between
    // conversations.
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
