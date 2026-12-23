#include "gqa_gemma4.hpp"

#include "components/attention/gqa_gemma4/weights.hpp"
#include "components/attention/gqa_qwen3/grouped_pass_detail.hpp"
#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rms/qk_norm.hpp"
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
#include "core/utils/conversions.hpp"
#include "core/utils/logger.hpp"
#include "core/utils/utils.hpp"
#include "models/gemma4_e4b_it/npy_dump.hpp"
#include "omp.h"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace qk_norm::component::gemma4_import {
    using namespace gqa_detail;
}

namespace component {
    namespace {
        namespace gd = qk_norm::component::gemma4_import;

        template <class R, class... A>
        auto fn_args(R (*)(A...)) -> std::tuple<A...>;

        using v_kernel_args =
            decltype(fn_args(&kernel::kv_cache::next_token_compute_and_update_cache_V_qwen3));
        using tiled_view      = std::tuple_element_t<0, v_kernel_args>; // tiled_matrix
        using tiled_view_fp32 = std::tuple_element_t<1, v_kernel_args>; // tiled_matrix_fp32

        auto next_token_compute_and_update_cache_V_vnorm(
            tiled_view c_mat,
            tiled_view_fp32 c_buff_mat,
            tiled_view a_mat,
            tiled_view b_mat,
            const std::vector<__bf16>& v_norm_ones,
            const float rms_norm_eps,
            std::size_t sequence_number,
            std::vector<tiled::row_row_major_numa_bf16>& cache_V,
            std::size_t cache_part_base,
            std::size_t kv_tile_base,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result =
                model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
            if (!result) { return std::unexpected(result.error()); }

            const auto cache_tiles_per_part =
                cache_V[cache_part_base].cols() / cache_V[cache_part_base].tile_cols();
            for (auto& index_pair : std::move(result).value())
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto c_buff_tile = c_buff_mat.tile(tm, tn);
                auto c_tile      = c_mat.tile(tm, tn);
                for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
                {
                    auto a_tile = a_mat.tile(tm, tk);
                    auto b_tile = b_mat.tile(tk, tn);
                    try
                    {
                        simd::dispatch::gemv_bf16(
                            c_buff_tile.data_handle(),
                            a_tile.data_handle(),
                            b_tile.data_handle(),
                            a_tile.cols(),
                            b_tile.cols(),
                            a_tile.capacity_col(),
                            b_tile.capacity_col(),
                            c_buff_tile.capacity_col(),
                            tk > 0);
                    }
                    catch (std::exception& e)
                    {
                        return status::error::construct(status::error_code::invalid_operation, e.what());
                    }
                }
                fp32_to_bf16(c_buff_tile.data(), c_tile.data());

                auto [rows, cols] = c_tile.dims();
                apply_qk_norm(rows, cols, c_tile.data_handle(), v_norm_ones, rms_norm_eps);

                const auto kv_tile = kv_tile_base + tn;
                auto cacheV_view   = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_V[cache_part_base + (kv_tile / cache_tiles_per_part)]
                };
                kernel::update_row(cacheV_view, c_tile.ith_row(0), sequence_number, kv_tile % cache_tiles_per_part);
            }
            return {};
        }

        // ---- debug dumps (KAI_DUMP_DIR set; layer from KAI_DUMP_LAYER, default 0) ----
        auto dump_layer_index() -> std::size_t
        {
            const char* v = std::getenv("KAI_DUMP_LAYER");
            return v ? static_cast<std::size_t>(std::strtoul(v, nullptr, 10)) : 0;
        }

        void dump_split(
            std::size_t layer,
            const char* step,
            const std::vector<tiled::row_row_major_numa_bf16>& bufs,
            std::size_t num_tokens,
            std::size_t tokens_at_first_part)
        {
            if (!debug_dump::enabled() || layer != dump_layer_index() || bufs.empty()) { return; }

            const std::size_t xparts     = model_planner::partition::input_x_parts;
            const std::size_t groups     = (bufs.size() + xparts - 1) / xparts;
            const std::size_t cols_per   = bufs[0].cols();
            const std::size_t total_cols = groups * cols_per;

            std::vector<float> out(num_tokens * total_cols, 0.0F);
            for (std::size_t b = 0; b < bufs.size(); ++b)
            {
                const std::size_t half  = b % xparts;
                const std::size_t group = b / xparts;
                const std::size_t row0  = half * tokens_at_first_part;
                if (row0 >= num_tokens) { continue; }
                const std::size_t rows = std::min(tokens_at_first_part, num_tokens - row0);
                for (std::size_t r = 0; r < rows; ++r)
                {
                    for (std::size_t c = 0; c < cols_per; ++c)
                    {
                        out[(row0 + r) * total_cols + group * cols_per + c] = static_cast<float>(bufs[b][r, c]);
                    }
                }
            }
            char name[96];
            std::snprintf(name, sizeof(name), "%s/layer_%02zu.attn.%s.npy", debug_dump::dir().c_str(), layer, step);
            debug_dump::write_npy(name, out, { num_tokens, total_cols });
        }
    } // namespace

    gqa_gemma4::gqa_gemma4(
        configs::model_config model_config,
        operations::rope rope,
        std::shared_ptr<buffer::gqa_buffer> buffer,
        std::unique_ptr<weights::gqa_weights_gemma4> weights,
        std::shared_ptr<cache_type> kv_cache,
        bool computes_kv,
        std::optional<std::size_t> window)
        : m_config{ std::move(model_config) },
          m_rope{ std::move(rope) },
          m_buffer{ std::move(buffer) },
          m_weights{ std::move(weights) },
          m_kv_cache{ std::move(kv_cache) },
          m_hw_config{ configs::hardware_config::construct() },
          m_computes_kv{ computes_kv },
          m_window{ window },
          m_v_norm_ones(m_config.dk(), static_cast<__bf16>(1.0F))
    {
    }

    auto gqa_gemma4::construct(
        const configs::model_config& model_config,
        const configs::rope_config& rope_config,
        std::shared_ptr<buffer::gqa_buffer> buffer,
        std::unique_ptr<weights::gqa_weights_gemma4>& weights,
        std::shared_ptr<cache_type> kv_cache,
        bool computes_kv,
        std::optional<std::size_t> sliding_window) -> gqa_gemma4
    {
        auto rope = operations::rope::construct(
            model_config,
            rope_config,
            *get_env_size("KAI_BUFFER_IN_SZ", 128) + *get_env_size("KAI_CACHE_KV_SZ", 128));
        return gqa_gemma4(
            model_config.clone(),
            std::move(*rope),
            std::move(buffer),
            std::move(weights),
            std::move(kv_cache),
            computes_kv,
            sliding_window);
    }

    // =========================================================================== prefill
    // Follows qk_norm::component::gqa_softmax::forward_parallel_batch with a single,
    // unpadded prompt: total tokens = batch.prompt_at(0).input_size().
    auto gqa_gemma4::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        const auto total_tokens   = batch.prompt_at(0).input_size();
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(total_tokens, x_partition);
        auto tokens_at_first_part = std::min(
            total_tokens,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1) { tokens_at_last_part = total_tokens - tokens_at_first_part; }

        auto k_partition = model_planner::partition::core_tiling::sz_cache_k_col_tile;
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

        // TODO(gemma4): the batched prefill softmax has no sliding-window variant. Identical
        // to full causal while the prompt fits in the window (512); warn if it does not.
        if (m_window && total_tokens > *m_window)
        {
            LOG_WARN("gqa_gemma4: prompt of {} tokens exceeds sliding window {}; prefill masks "
                     "causally only", total_tokens, *m_window);
        }


        std::array<std::vector<kernel::kv_cache::tile_prompt>, 2> window_tile_map;
        std::array<std::vector<std::size_t>, 2> window_rope_positions;
        const auto num_prompts = batch.total_requests();
        std::vector<std::size_t> prompt_key_tiles(num_prompts);
        const std::array<std::size_t, 2> window_size = { active_tile_in_first_part, active_tile_in_last_part };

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

            std::vector<std::size_t> offset(num_prompts + 1, 0);
            for (std::size_t p = 0; p < num_prompts; ++p)
            {
                const auto begin = std::max(prompt_tile_start[p], window_begin);
                const auto end   = std::min(prompt_tile_start[p] + prompt_key_tiles[p], window_end);
                offset[p + 1]    = offset[p] + (end > begin ? end - begin : 0);
            }
            window_tile_map[w].resize(offset[num_prompts]);
            window_rope_positions[w].resize(offset[num_prompts]);

            for (std::size_t p = 0; p < num_prompts; ++p)
            {
                const auto tile_start = prompt_tile_start[p];
                const auto begin      = std::max(tile_start, window_begin);
                const auto end        = std::min(tile_start + prompt_key_tiles[p], window_end);
                auto idx              = offset[p];
                auto prompt_local_pos = (begin - tile_start) * k_partition + prompt_prefill_offset[p];
                for (auto t = begin; t < end; ++t, ++idx, prompt_local_pos += k_partition)
                {
                    window_tile_map[w][idx]       = { .tile_index      = t - window_begin,
                                                      .prompt          = p,
                                                      .sequence_number = prompt_local_pos };
                    window_rope_positions[w][idx] = prompt_local_pos;
                }
            }
        }

        // ---- Q / K / V projections (K, V only for layers that own their cache) ----
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid          = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid    = tid % m_hw_config.cores_per_numa();
            auto node_id      = m_hw_config.get_node_id(tid);
            auto actual_tiles = active_tile_in_first_part;
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto input_x_idx = model_planner::get_input_x_idx(m_hw_config, tid);
            const auto& rope_positions = window_rope_positions[(node_id % x_partition) != 0 ? 1 : 0];

            if (m_computes_kv)
            {
                auto attn_wk_idx     = model_planner::get_attn_wkv_idx(m_hw_config, tid);
                auto attn_out_KV_idx = model_planner::get_attn_out_KV_idx(m_hw_config, tid);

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
            }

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
                actual_tiles,
                m_hw_config.cores_per_numa(),
                local_tid,
                rope_positions);
        }

        // ---- GEMMA4: V-norm, before V is packed into the cache. Tiles are one head wide
        // (core_tiling::sz_wkv_col_tile == dk), so this normalises per head. ----
        if (m_computes_kv)
        {
            for (std::size_t node = 0; node < (*m_buffer).V_out.size(); ++node)
            {
                const auto tiles = (node % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;
                for (std::size_t tm = 0; tm < tiles; ++tm)
                {
                    for (std::size_t n = 0; n < (*m_buffer).V_out[node].vertical_tiles(); ++n)
                    {
                        auto v_tile       = (*m_buffer).V_out[node].tile(tm, n);
                        auto [rows, cols] = v_tile.dims();
                        apply_qk_norm(rows, cols, v_tile.data_handle(), m_v_norm_ones, m_config.rms_norm_eps());
                    }
                }
            }
        }


        auto kv_parts = model_planner::get_attn_cache_KV_node_ids().size();
        for (std::size_t node = 0; node < model_planner::partition::nodes; node++)
        {
            auto window_begin = (node % 2) * active_tile_in_first_part;
            auto window_end =
                window_begin + ((node % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part);

            for (std::size_t p = 0; p < batch.total_requests(); ++p)
            {
                auto& prompt_meta = batch.prompt_at(p);
                auto tile_start   = prompt_meta.start_index() / k_partition;
                auto tile_end     = tile_start + ceil_divide(prompt_meta.input_size(), k_partition);
                auto begin        = std::max(tile_start, window_begin);
                auto end          = std::min(tile_end, window_end);
                if (begin >= end) { continue; }

                auto actual_rows = prompt_meta.input_size() % model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0 && end == tile_end)
                {
                    auto local_last = (tile_end - 1) - window_begin;
                    if (m_computes_kv)
                    {
                        for (std::size_t n = 0; n < (*m_buffer).K_out[0].vertical_tiles(); ++n)
                        {
                            auto tK = (*m_buffer).K_out[node].tile(local_last, n);
                            auto tV = (*m_buffer).V_out[node].tile(local_last, n);
                            std::memset(tK.data().data() + (actual_rows * tK.cols()), 0, (tK.rows() - actual_rows) * tK.cols() * 2);
                            std::memset(tV.data_handle() + (actual_rows * tV.cols()), 0, (tV.rows() - actual_rows) * tV.cols() * 2);
                        }
                    }
                    for (std::size_t n = 0; n < (*m_buffer).Q_out[0].vertical_tiles(); ++n)
                    {
                        auto tQ = (*m_buffer).Q_out[node].tile(local_last, n);
                        std::memset(tQ.data().data() + (actual_rows * tQ.cols()), 0, (tQ.rows() - actual_rows) * tQ.cols() * 2);
                    }
                }

                if (!m_computes_kv) { continue; } // KV-shared: the producer layer filled the cache

                auto src_tile_start   = begin - window_begin;
                auto cache_tile_start = (begin - tile_start) + (prompt_meta.prefill_offset() / k_partition);
                const auto head_tiles = (*m_buffer).K_out[node].vertical_tiles();
                const auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                for (std::size_t hc = 0; hc < head_tiles; ++hc)
                {
                    const auto kv_head   = ((node / 2) * head_tiles) + hc;
                    const auto cache_idx = (prompt_meta.partition_id() * kv_parts) + (kv_head / kv_heads_per_cache_part);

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

        if (m_computes_kv)
        {
            dump_split(m_layer_index, "K", (*m_buffer).K_out, total_tokens, tokens_at_first_part); // k_norm + RoPE
            dump_split(m_layer_index, "V", (*m_buffer).V_out, total_tokens, tokens_at_first_part); // after V-norm
        }
        dump_split(m_layer_index, "Q", (*m_buffer).Q_out, total_tokens, tokens_at_first_part); // q_norm + RoPE

        // ---- Q.K^T (same as Qwen3) ----
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id        = m_hw_config.get_node_id(tid);
            auto local_core_tid = tid % m_hw_config.cores_per_numa();
            if (local_core_tid < model_planner::partition::active_cores_per_node())
            {
                auto total_heads_per_node    = model_planner::partition::heads_per_node;
                auto total_kv_heads_per_node = model_planner::partition::kv_heads_per_node;
                auto attn_Q_idx              = model_planner::get_attn_out_Q_idx(m_hw_config, tid);
                const auto& tile_map         = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];

                const auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                std::vector<std::vector<kernel::kv_cache::tiled_matrix>> cache_K_views(total_kv_heads_per_node);
                for (std::size_t g = 0; g < total_kv_heads_per_node; ++g)
                {
                    const auto kv_head = ((node_id / 2) * total_kv_heads_per_node) + g;
                    cache_K_views[g].reserve(batch.total_requests());
                    for (std::size_t p = 0; p < batch.total_requests(); ++p)
                    {
                        cache_K_views[g].emplace_back(
                            (*m_kv_cache).cache_K[(batch.prompt_at(p).partition_id() * kv_parts) +
                                                  (kv_head / kv_heads_per_cache_part)]);
                    }
                }

                const auto qkt_cores = std::min<std::size_t>(
                    m_hw_config.cores_per_numa(), model_planner::partition::active_cores_per_node());
                for (std::size_t h = 0; h < total_heads_per_node; h++)
                {
                    auto head_index      = ((node_id / 2) * total_heads_per_node) + h;
                    auto heads_per_group = total_heads_per_node / model_planner::partition::kv_heads_per_node;
                    auto local_kv        = h / heads_per_group;
                    auto kv_head         = ((node_id / 2) * total_kv_heads_per_node) + local_kv;
                    auto attn_QKT_out_idx = model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);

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

        // ---- mask + softmax. GEMMA4: scale 1.0 (Qwen3 uses 1/sqrt(dk)). ----
        const float dk_scale = 1.0F;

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
                    ceil_divide(tile_map[tm].sequence_number + score.rows(), k_partition) * k_partition);

                kernel::fused_causal_mask_softmax_scale_to_bf16_batch(
                    score,
                    m_buffer->QkT_out[head_id].tile(tm, 0),
                    dk_scale,
                    score.rows(),
                    tile_map[tm].sequence_number,
                    valid_cols);
            }
        }

        // ---- scores . V with tree reduction (same as Qwen3) ----
        std::vector<gd::accum_sync_flag> thread_sync(model_planner::max_threads);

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
                auto partial_view      = (*m_buffer).QkTV_partial_buffers[tid].view();
                const auto& tile_map   = window_tile_map[(node_id % x_partition) != 0 ? 1 : 0];
                auto actual_tiles =
                    (node_id % x_partition) != 0 ? active_tile_in_last_part : active_tile_in_first_part;

                for (std::size_t head_slot = 0; head_slot < heads_per_core; ++head_slot)
                {
                    auto map_index     = (tid * heads_per_core) + head_slot;
                    auto head_index    = model_planner::partition::gqa_head_id_for_core[map_index];
                    auto kv_head_index = model_planner::partition::gqa_kv_head_id_for_core[map_index];

                    auto attn_cache_V_idx    = kv_head_index / kv_heads_per_cache_part;
                    auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                    std::ranges::fill(partial_view.data().begin(), partial_view.data().end(), 0);

                    auto attn_QKT_out_idx = model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);

                    std::vector<kernel::kv_cache::tiled_matrix> cache_V_views;
                    cache_V_views.reserve(batch.total_requests());
                    for (std::size_t p = 0; p < batch.total_requests(); ++p)
                    {
                        cache_V_views.emplace_back(
                            (*m_kv_cache).cache_V[(batch.prompt_at(p).partition_id() * kv_parts) + attn_cache_V_idx]);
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
                            gd::accum_notify(thread_sync[tid], gd::ACC_DONE);
                            break;
                        }
                        auto pair_head_core_id = head_core_id + stride;
                        if (pair_head_core_id >= cores_per_head) { continue; }

                        auto pair_tid = group_base + pair_head_core_id;
                        gd::accum_wait_while(thread_sync[pair_tid], gd::ACC_PENDING);
                        kernel::accumulate(
                            partial_view.data().subspan(0, active),
                            (*m_buffer).QkTV_partial_buffers[pair_tid].view().data().subspan(0, active));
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
        }

        dump_split(m_layer_index, "QkTV", (*m_buffer).QkTV_out, total_tokens, tokens_at_first_part);

        // ---- o_proj ----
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

    // ============================================================================ decode
    // Follows qk_norm::component::gqa_softmax::forward_next_parallel.
    auto gqa_gemma4::forward_next_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        auto seq_no         = batch.prompt_at(0).sequence_number();
        auto partition_size = model_planner::partition::core_tiling::sz_cache_k_col_tile;
        auto update_size    = ((seq_no / partition_size) + 1) * partition_size;
        for (std::size_t i = 0; i < (*m_kv_cache).cache_K.size(); ++i)
        {
            (*m_kv_cache).cache_K[i].update_column_size(update_size, (*m_kv_cache).cache_K[0].tile_cols());
            (*m_kv_cache).cache_V[i].update_row_size(update_size, (*m_kv_cache).cache_V[0].tile_rows());
        }
        for (auto& QKT_out : (*m_buffer).QKT_out_vec) { QKT_out.update_column_size(update_size); }
        for (auto& QKT_out : (*m_buffer).QKT_out_intermediate_vec) { QKT_out.update_column_size(update_size); }

        // ---- projections: socket split in thirds K | V | Q (KV-shared layers: Q only) ----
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
                if (m_computes_kv)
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
                        batch.prompt_at(0).prompt_id() * model_planner::partition::attn_cache_KV_parts,
                        attn_wkv_idx * (*m_buffer).K_out[attn_wkv_idx].vertical_tiles(),
                        cores_per_ops,
                        local_tid % cores_per_ops);
                }
            }
            else if (local_tid < (cores_per_ops * 2))
            {
                if (m_computes_kv)
                {
                    auto xwv_state = next_token_compute_and_update_cache_V_vnorm(
                        (*m_buffer).V_out[attn_wkv_idx],
                        (*m_buffer).V_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_v[attn_wkv_idx],
                        m_v_norm_ones,
                        m_config.rms_norm_eps(),
                        seq_no,
                        (*m_kv_cache).cache_V,
                        batch.prompt_at(0).prompt_id() * model_planner::partition::attn_cache_KV_parts,
                        attn_wkv_idx * (*m_buffer).V_out[attn_wkv_idx].vertical_tiles(),
                        cores_per_ops,
                        local_tid % cores_per_ops);
                }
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

        // ---- scores ----
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto local_core_tid = tid % m_hw_config.cores_per_socket();
            if (local_core_tid < model_planner::partition::active_cores_per_node_next())
            {
                auto cores_per_head = model_planner::partition::cores_per_head_next;
                auto heads_per_core = model_planner::partition::heads_per_core_next;
                auto head_core_id   = local_core_tid % cores_per_head;
                auto kv_heads_per_cache_part =
                    m_config.num_kv_heads() / model_planner::partition::attn_cache_KV_parts;
                auto attn_wq_idx = model_planner::get_attn_wq_idx(m_hw_config, tid);

                for (std::size_t head_slot = 0; head_slot < heads_per_core; ++head_slot)
                {
                    auto map_index        = (tid * heads_per_core) + head_slot;
                    auto head_index       = model_planner::partition::gqa_next_head_id_for_core[map_index];
                    auto kv_head_index    = model_planner::partition::gqa_next_kv_head_id_for_core[map_index];
                    auto local_head_index = head_index % model_planner::partition::heads_per_node;
                    auto attn_cache_K_idx    = kv_head_index / kv_heads_per_cache_part;
                    auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                    auto S_state = kernel::kv_cache::gemv_parallel_tm_tm_tm_cache_k(
                        (*m_buffer).QKT_out_intermediate_vec[head_index],
                        (*m_buffer).Q_out[attn_wq_idx],
                        (*m_kv_cache).cache_K[(batch.prompt_at(0).prompt_id() *
                                               model_planner::partition::attn_cache_KV_parts) +
                                              attn_cache_K_idx],
                        local_head_index,
                        local_kv_head_index,
                        cores_per_head,
                        head_core_id);
                }
            }
        }

        // ---- softmax. GEMMA4: scale 1.0 (no div_by_root_dk); sliding layers see only the
        // last `window` positions. ----
        const std::size_t end   = seq_no + 1;
        const std::size_t start = (m_window && end > *m_window) ? end - *m_window : 0;
#pragma omp parallel for num_threads(model_planner::max_threads)
        for (std::size_t head_index = 0; head_index < m_config.num_heads(); ++head_index)
        {
            auto row = (*m_buffer).QKT_out_intermediate_vec[head_index].ith_row(0).subspan(0, end);
            apply_softmax(row.subspan(start, end - start));
            if (start > 0) { std::fill(row.begin(), row.begin() + start, 0.0F); }
            fp32_to_bf16(row, (*m_buffer).QKT_out_vec[head_index].ith_row(0).subspan(0, end));
        }

        // ---- scores . V with tree reduction (same as Qwen3) ----
        std::vector<gd::accum_sync_flag> thread_sync(model_planner::max_threads);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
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

                for (std::size_t head_slot = 0; head_slot < heads_per_core; ++head_slot)
                {
                    auto map_index     = (tid * heads_per_core) + head_slot;
                    auto head_index    = model_planner::partition::gqa_next_head_id_for_core[map_index];
                    auto kv_head_index = model_planner::partition::gqa_next_kv_head_id_for_core[map_index];
                    auto attn_cache_V_idx    = kv_head_index / kv_heads_per_cache_part;
                    auto local_kv_head_index = kv_head_index % kv_heads_per_cache_part;

                    auto xwq_state = kernel::kv_cache::gemv_parallel_tm_tm_tm_cache_v_partial_accumulate(
                        (*m_buffer).QkTV_out[0],
                        partial_view,
                        (*m_buffer).QKT_out_vec[head_index],
                        (*m_kv_cache).cache_V[(batch.prompt_at(0).prompt_id() *
                                               model_planner::partition::attn_cache_KV_parts) +
                                              attn_cache_V_idx],
                        head_index,
                        local_kv_head_index,
                        cores_per_head,
                        head_core_id,
                        nullptr,
                        nullptr);

                    auto group_base = tid - head_core_id;
                    for (std::size_t stride = 1; stride < cores_per_head; stride <<= 1)
                    {
                        if ((head_core_id % (2 * stride)) != 0)
                        {
                            gd::accum_notify(thread_sync[tid], gd::ACC_DONE);
                            break;
                        }
                        auto pair_head_core_id = head_core_id + stride;
                        if (pair_head_core_id >= cores_per_head) { continue; }
                        auto pair_tid = group_base + pair_head_core_id;
                        gd::accum_wait_while(thread_sync[pair_tid], gd::ACC_PENDING);
                        if (pair_head_core_id < (*m_kv_cache).cache_V[attn_cache_V_idx].horizontal_tiles())
                        {
                            kernel::accumulate(
                                partial_view.data(), (*m_buffer).QkTV_partial_buffers[pair_tid].view().data());
                        }
                    }

                    if (head_core_id == 0)
                    {
                        fp32_to_bf16(partial_view.data(), (*m_buffer).QkTV_out[0].tile(0, head_index).data());
                    }
                }
            }
        }

        // ---- o_proj ----
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid         = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid   = tid % m_hw_config.cores_per_socket();
            auto attn_wo_idx = model_planner::get_attn_wo_idx(m_hw_config, tid);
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

    auto gqa_gemma4::resize_for_next_token_generation() -> std::expected<void, status::error>
    {
        if (auto e = status::check_error(m_buffer->resize_for_next_token_generation())) { return e->propagate(); }
        return {};
    }

    auto gqa_gemma4::reset() -> std::expected<void, status::error>
    {
        if (auto e = status::check_error((*m_buffer).reset())) { return e->propagate(); }
        return {};
    }

    auto gqa_gemma4::reset_kv_cache() -> std::expected<void, status::error>
    {
        if (!m_computes_kv) { return {}; } // the producer layer owns and resets this cache

        for (std::size_t i = 0; i < (*m_kv_cache).cache_K.size(); ++i)
        {
            if (auto e = status::check_error(
                    (*m_kv_cache).cache_K[i].update_column_size(
                        model_planner::partition::node_tiling::sz_cache_k_col_tile,
                        model_planner::partition::core_tiling::sz_cache_k_col_tile),
                    (*m_kv_cache).cache_V[i].update_row_size(
                        model_planner::partition::node_tiling::sz_cache_k_col_tile,
                        model_planner::partition::core_tiling::sz_cache_k_col_tile)))
            {
                return e->propagate();
            }
            std::ranges::fill((*m_kv_cache).cache_K[i].data(), 0);
            std::ranges::fill((*m_kv_cache).cache_V[i].data(), 0);
        }
        return {};
    }
} // namespace component