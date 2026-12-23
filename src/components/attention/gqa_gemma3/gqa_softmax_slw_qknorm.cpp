#include "gqa_softmax_slw_qknorm.hpp"

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa_gemma3/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rms/qk_norm.hpp"
#include "components/rope/rope.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/fusion.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/kernel/kv_cache_gemm.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "omp.h"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <utility>
#include <vector>

namespace component {

    gqa_softmax_slw_qknorm::gqa_softmax_slw_qknorm(
        configs::model_config model_config,
        operations::rope rope,
        std::shared_ptr<buffer::gqa_buffer> buffer,
        std::unique_ptr<weights::gqa_weights_qknorm> weights,
        std::unique_ptr<component::kv_cache> KV_cache,
        std::size_t window)
        : m_config{ std::move(model_config) },
          m_rope{ std::move(rope) },
          m_buffer{ std::move(buffer) },
          m_weights{ std::move(weights) },
          m_kv_cache{ std::move(KV_cache) },
          m_hw_config{ configs::hardware_config::construct() },
          m_window(window)
    {
    }

    auto gqa_softmax_slw_qknorm::construct(
        const configs::model_config& model_config,
        const configs::rope_config& rope_config,
        std::shared_ptr<buffer::gqa_buffer> buffer,
        std::unique_ptr<weights::gqa_weights_qknorm>& weights,
        std::unique_ptr<component::kv_cache>& kv_cache,
        std::size_t sliding_window) -> gqa_softmax_slw_qknorm
    {
        auto rope = operations::rope::construct(
            model_config,
            rope_config,
            *get_env_size("KAI_BUFFER_IN_SZ", 128) + *get_env_size("KAI_CACHE_KV_SZ", 128));
        return gqa_softmax_slw_qknorm(
            model_config.clone(),
            std::move(*rope),
            std::move(buffer),
            std::move(weights),
            std::move(kv_cache),
            sliding_window);
    }

    auto gqa_softmax_slw_qknorm::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(batch.prompt_at(0).input_size(), x_partition);
        auto tokens_at_first_part = std::min(
            batch.prompt_at(0).input_size(),
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1)
        {
            tokens_at_last_part = batch.prompt_at(0).input_size() - tokens_at_first_part;
        }

        auto k_partition = model_planner::partition::core_tiling::sz_cache_k_col_tile;
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);
        auto T                         = (model_planner::max_threads == 24) ? 24 : 48;

#pragma message("needs optimization for 96")
#pragma omp parallel num_threads(T)
        {
            auto tid          = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid    = tid % m_hw_config.cores_per_numa();
            auto node_id      = m_hw_config.get_node_id(tid);
            auto actual_tiles = active_tile_in_first_part;
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto input_x_idx     = model_planner::get_input_x_idx(m_hw_config, tid);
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
                input_x_idx * tokens_at_first_part, // Input on each partion of x
                actual_tiles,
                m_hw_config.cores_per_numa(),
                local_tid);

            auto xwv_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_qwen3(
                (*m_buffer).V_out[attn_out_KV_idx],
                (*m_buffer).V_out_intermediate[attn_out_KV_idx],
                input_x[input_x_idx],
                (*m_weights).weight_v[attn_wk_idx],
                actual_tiles,
                m_hw_config.cores_per_numa(),
                local_tid);
        }

        for (std::size_t node = 0; node < model_planner::partition::attn_out_KV_parts; node++)
        {
            auto tiles_to_copy =
                (node % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;

            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            {
                auto actual_rows = (node % 2) == 0
                                       ? tokens_at_first_part %
                                             model_planner::partition::core_tiling::sz_x_row_M
                                       : tokens_at_last_part %
                                             model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0)
                {
                    for (int n = 0; n < (*m_buffer).K_out[0].vertical_tiles(); ++n)
                    {
                        auto last_active_tile_K =
                            (*m_buffer).K_out[node].tile(tiles_to_copy - 1, n);
                        auto last_active_tile_V =
                            (*m_buffer).V_out[node].tile(tiles_to_copy - 1, n);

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
                }
            }
            auto tiles_to_jump = active_tile_in_first_part;
            amx::rhs::matrix_view<value_type, row_major, row_major>{
                (*m_buffer).K_out[node].view()
            }
                .transpose_and_align(
                    (*m_kv_cache).cache_K[node / 2],
                    (node % 2) * tiles_to_jump,
                    tiles_to_copy);

            amx::rhs::matrix_view<value_type, row_major, row_major>{
                (*m_buffer).V_out[node].view()
            }
                .align(
                    (*m_kv_cache).cache_V[node / 2],
                    (node % 2) * tiles_to_jump,
                    tiles_to_copy);
        }
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid          = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid    = tid % m_hw_config.cores_per_numa();
            auto node_id      = m_hw_config.get_node_id(tid);
            auto actual_tiles = active_tile_in_first_part;
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto input_x_idx    = model_planner::get_input_x_idx(m_hw_config, tid);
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
                input_x_idx * tokens_at_first_part, // Input on each partion of x
                actual_tiles,
                m_hw_config.cores_per_numa(),
                local_tid);
        }
        for (std::size_t node = 0; node < model_planner::partition::nodes; node++)
        {
            auto tiles_to_copy =
                (node % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;

            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            {
                auto actual_rows = (node % 2) == 0
                                       ? tokens_at_first_part %
                                             model_planner::partition::core_tiling::sz_x_row_M
                                       : tokens_at_last_part %
                                             model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0)
                {
                    auto last_active_tile_Q =
                        (*m_buffer).Q_out[node].tile(tiles_to_copy - 1, 0);

                    std::memset(
                        last_active_tile_Q.data().data() +
                            (actual_rows * last_active_tile_Q.cols()),
                        0,
                        (last_active_tile_Q.rows() - actual_rows) * last_active_tile_Q.cols() *
                            2);
                }
            }
        }
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id        = m_hw_config.get_node_id(tid);
            auto local_core_tid = tid % m_hw_config.cores_per_numa();
            if (local_core_tid < (model_planner::partition::cores_per_head *
                                  model_planner::partition::heads_per_node))
            {
                auto total_heads_per_node    = model_planner::partition::heads_per_node;
                auto total_kv_heads_per_node = model_planner::partition::kv_heads_per_node;
                auto cores_per_head          = model_planner::partition::cores_per_head;
                auto head_core_id            = local_core_tid % cores_per_head;

                auto head_index    = model_planner::partition::gqa_head_id_for_core[tid];
                auto kv_head_index = model_planner::partition::gqa_kv_head_id_for_core[tid];

                auto local_head_index    = head_index % total_heads_per_node;
                auto local_kv_head_index = kv_head_index % total_kv_heads_per_node;

                auto attn_QKT_out_idx =
                    model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);
                auto attn_Q_idx       = model_planner::get_attn_out_Q_idx(m_hw_config, tid);
                auto attn_cache_K_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

                auto actual_tiles = active_tile_in_first_part;
                if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

                auto xwq_state = kernel::kv_cache::gemm_parallel_rm_tm_tm_cache_k(
                    (*m_buffer).QkT_out[attn_QKT_out_idx],
                    (*m_buffer).QkT_out_intermediate[attn_QKT_out_idx],
                    (*m_buffer).Q_out[attn_Q_idx],
                    (*m_kv_cache).cache_K[attn_cache_K_idx],
                    local_head_index,
                    local_kv_head_index,
                    cores_per_head,
                    head_core_id,
                    actual_tiles);
            }
        }

#pragma omp parallel for collapse(2)
        for (std::size_t node_id = 0; node_id < model_planner::partition::nodes; ++node_id)
        {
            auto row_to_apply_fused = tokens_at_first_part;
            auto actual_tiles       = active_tile_in_first_part;
            if ((node_id % x_partition) != 0)
            {
                row_to_apply_fused = tokens_at_last_part;
                actual_tiles       = active_tile_in_last_part;
            }

            for (std::size_t h_id = 0; h_id < model_planner::partition::heads_per_node; ++h_id)
            {
                auto head_id = (node_id * model_planner::partition::heads_per_node) + h_id;
                for (std::size_t tm = 0; tm < actual_tiles; ++tm)
                {
                    auto score = m_buffer->QkT_out[head_id].tile(tm, 0);
                    if (tm == actual_tiles - 1) { row_to_apply_fused -= (tm * score.rows()); }
                    div_by_root_dk(score, m_config.dk());
                    kernel::fused_sliding_window_causal_mask_softmax(
                        score,
                        row_to_apply_fused,
                        (((node_id % 2) * active_tile_in_first_part) + tm) * score.rows(),
                        m_window);
                }
            }
        }

        for (std::size_t i = 0; i < (*m_buffer).QkTV_out.size(); ++i)
        {
            for (std::size_t ht = 0; ht < (*m_buffer).QkTV_out[0].horizontal_tiles(); ++ht)
            {
                for (std::size_t h = 0; h < m_config.num_heads(); ++h)
                {
                    std::ranges::fill(
                        (*m_buffer).QkTV_out[i].tile(ht, h).data().begin(),
                        (*m_buffer).QkTV_out[i].tile(ht, h).data().end(),
                        0);
                }
            }
        }

        // Per-head locks: threads within a head serialize accumulation,
        // threads across different heads never wait on each other.
        omp_lock_t
            head_locks[model_planner::max_threads]; // NOLINT(cppcoreguidelines-avoid-c-arrays)
        for (std::size_t h = 0; h < m_config.num_heads(); ++h)
        {
            omp_init_lock(&head_locks[h]);
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        // for (int tid = 0; tid < model_planner::max_threads; ++tid)
        {
            auto tid            = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id        = m_hw_config.get_node_id(tid);
            auto local_core_tid = tid % m_hw_config.cores_per_numa();
            if (local_core_tid < (model_planner::partition::cores_per_head *
                                  model_planner::partition::heads_per_node))
            {
                auto total_heads_per_node    = model_planner::partition::heads_per_node;
                auto total_kv_heads_per_node = model_planner::partition::kv_heads_per_node;
                auto cores_per_head          = model_planner::partition::cores_per_head;
                auto head_core_id            = local_core_tid % cores_per_head;

                auto head_index    = model_planner::partition::gqa_head_id_for_core[tid];
                auto kv_head_index = model_planner::partition::gqa_kv_head_id_for_core[tid];

                auto local_head_index    = head_index % total_heads_per_node;
                auto local_kv_head_index = kv_head_index % total_kv_heads_per_node;

                auto attn_cache_V_idx  = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);
                auto attn_out_QKTV_idx = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);

                auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();
                std::ranges::fill(partial_view.data().begin(), partial_view.data().end(), 0);

                auto attn_QKT_out_idx =
                    model_planner::get_attn_out_QKT_idx(m_hw_config, tid, head_index);

                auto actual_tiles = active_tile_in_first_part;
                if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

                auto xwq_state =
                    kernel::kv_cache::gemm_parallel_tm_tm_tm_cache_v_partial_accumulate(
                        (*m_buffer).QkTV_out[attn_out_QKTV_idx],
                        partial_view,
                        (*m_buffer).QkT_out[attn_QKT_out_idx],
                        (*m_kv_cache).cache_V[attn_cache_V_idx],
                        head_index,
                        local_head_index,
                        local_kv_head_index,
                        cores_per_head,
                        head_core_id,
                        head_locks,
                        actual_tiles);
            }
        }

        // Convert accumulated fp32 → bf16.
        for (std::size_t h = 0; h < m_config.num_heads(); ++h)
        {
            omp_destroy_lock(&head_locks[h]);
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

    auto gqa_softmax_slw_qknorm::forward_next_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        configs::batch_config& batch) -> std::expected<void, status::error>
    {
        auto seq_no         = batch.prompt_at(0).sequence_number();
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
        auto T = (model_planner::max_threads == 24) ? 24 : 48;

#pragma message("needs optimization for 96")
#pragma omp parallel num_threads(T)
        {
            auto tid               = static_cast<std::size_t>(omp_get_thread_num());
            auto attn_wkv_idx      = model_planner::get_attn_wkv_idx(m_hw_config, tid);
            auto attn_wq_idx       = model_planner::get_attn_wq_idx(m_hw_config, tid);
            auto attn_out_kv       = model_planner::get_attn_out_KV_idx(m_hw_config, tid);
            auto attn_cache_kv_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

            auto total_cores   = m_hw_config.cores_per_socket();
            auto local_tid     = tid % total_cores;
            auto cores_per_ops = total_cores / 2;
            if (local_tid < cores_per_ops)
            {
                auto xwk_state =
                    kernel::kv_cache::next_token_compute_and_update_cache_K_with_QKnorm(
                        (*m_buffer).K_out[attn_wkv_idx],
                        (*m_buffer).K_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_k[attn_wkv_idx],
                        (*m_weights).k_norm,
                        m_config.rms_norm_eps(),
                        m_rope,
                        seq_no,
                        (*m_kv_cache).cache_K[attn_cache_kv_idx],
                        cores_per_ops,
                        local_tid % cores_per_ops);
            }
            else if (local_tid < (cores_per_ops * 2))
            {
                auto xwv_state =
                    kernel::kv_cache::next_token_compute_and_update_cache_V_with_QKnorm(
                        (*m_buffer).V_out[attn_out_kv],
                        (*m_buffer).V_out_intermediate[attn_out_kv],
                        input_x[0],
                        (*m_weights).weight_v[attn_wkv_idx],
                        seq_no,
                        (*m_kv_cache).cache_V[attn_cache_kv_idx],
                        cores_per_ops,
                        local_tid % cores_per_ops);
            }
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        {

            auto tid               = static_cast<std::size_t>(omp_get_thread_num());
            auto attn_wkv_idx      = model_planner::get_attn_wkv_idx(m_hw_config, tid);
            auto attn_wq_idx       = model_planner::get_attn_wq_idx(m_hw_config, tid);
            auto attn_cache_kv_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

            auto total_cores   = m_hw_config.cores_per_socket();
            auto local_tid     = tid % total_cores;
            auto cores_per_ops = total_cores / 1;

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
            auto tid                  = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id              = m_hw_config.get_node_id(tid);
            auto local_core_tid       = tid % m_hw_config.cores_per_socket();
            auto total_heads_per_node = model_planner::partition::heads_per_node;
            auto cores_per_head       = model_planner::partition::cores_per_head_next;
            auto head_core_id         = local_core_tid % cores_per_head;
            auto head_index       = model_planner::partition::gqa_next_head_id_for_core[tid];
            auto kv_head_index    = model_planner::partition::gqa_next_kv_head_id_for_core[tid];
            auto local_head_index = head_index % model_planner::partition::heads_per_node;
            auto local_kv_head_index =
                kv_head_index % model_planner::partition::kv_heads_per_node;

            auto attn_wq_idx      = model_planner::get_attn_wq_idx(m_hw_config, tid);
            auto attn_cache_K_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

            auto S_state = kernel::kv_cache::gemv_parallel_tm_tm_tm_cache_k(
                (*m_buffer).QKT_out_vec[head_index],
                (*m_buffer).QKT_out_intermediate_vec[head_index],
                (*m_buffer).Q_out[attn_wq_idx],
                (*m_kv_cache).cache_K[attn_cache_K_idx],
                local_head_index,
                local_kv_head_index,
                cores_per_head,
                head_core_id);
        }

        const std::size_t window = m_window;

#pragma omp parallel for
        for (std::size_t head_index = 0; head_index < m_config.num_heads(); ++head_index)
        {
            const std::size_t end   = seq_no + 1;
            const std::size_t start = (end > window) ? (end - window) : 0;
            const std::size_t len   = end - start;

            auto full_row = (*m_buffer).QKT_out_vec[head_index].ith_row(0).subspan(0, end);
            div_by_root_dk(full_row, m_config.dk());
            apply_softmax(full_row.subspan(start, len));

            if (start > 0)
            {
                std::fill(full_row.begin(), full_row.begin() + start, static_cast<__bf16>(0));
            }
        }

#pragma omp parallel for
        for (std::size_t h = 0; h < m_config.num_heads(); ++h)
        {
            memset(
                (*m_buffer).QkTV_out[0].tile(0, h).data_handle(),
                0,
                (*m_buffer).QkTV_out[0].tile(0, h).data_size() * sizeof(__bf16));
        }

        // Per-head locks: threads within a head serialize accumulation,
        // threads across different heads never wait on each other.
        omp_lock_t head_locks[model_planner::max_threads];
        bool initialized[m_config.num_heads()];

        // NOLINT(cppcoreguidelines - avoid - c - arrays)
        // #pragma omp parallel for
        for (std::size_t h = 0; h < m_config.num_heads(); ++h)
        {
            omp_init_lock(&head_locks[h]);
            initialized[h] = false;
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        // for (int tid = 0; tid < model_planner::max_threads; ++tid)
        {
            auto tid                  = static_cast<std::size_t>(omp_get_thread_num());
            auto node_id              = m_hw_config.get_node_id(tid);
            auto local_core_tid       = tid % m_hw_config.cores_per_socket();
            auto total_heads_per_node = model_planner::partition::heads_per_node;
            auto cores_per_head       = model_planner::partition::cores_per_head_next;
            auto head_core_id         = local_core_tid % cores_per_head;
            auto head_index       = model_planner::partition::gqa_next_head_id_for_core[tid];
            auto kv_head_index    = model_planner::partition::gqa_next_kv_head_id_for_core[tid];
            auto local_head_index = head_index % model_planner::partition::heads_per_node;
            auto local_kv_head_index =
                kv_head_index % model_planner::partition::kv_heads_per_node;

            auto attn_QKTV_idx    = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);
            auto attn_cache_V_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

            // Each thread computes its partial score x cache_V slice
            // into a private fp32 buffer (no contention).
            (*m_buffer).QkTV_partial_buffers[tid].update_row_size(1);
            auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();
            memset(partial_view.data().data(), 0, partial_view.data().size() * sizeof(float));

            // This function call gives segmentation fault for qwen3 for 24 cores for
            // head_index == 10000
            // if (head_index < 16)
            if (head_index < m_config.num_heads())
            {
                // if (head_index != 10000)
                auto xwq_state =
                    kernel::kv_cache::gemv_parallel_tm_tm_tm_cache_v_partial_accumulate(
                        (*m_buffer).QkTV_out[0],
                        partial_view,
                        (*m_buffer).QKT_out_vec[head_index],
                        (*m_kv_cache).cache_V[attn_cache_V_idx],
                        head_index,
                        local_kv_head_index,
                        cores_per_head,
                        head_core_id,
                        head_locks,
                        initialized);
            }
        }

        // Convert accumulated fp32 → bf16.
        for (std::size_t h = 0; h < m_config.num_heads(); ++h)
        {
            omp_destroy_lock(&head_locks[h]);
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

    auto gqa_softmax_slw_qknorm::resize_for_next_token_generation()
        -> std::expected<void, status::error>
    {
        if (auto first_error =
                status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto gqa_softmax_slw_qknorm::reset() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error((*m_buffer).reset()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto gqa_softmax_slw_qknorm::reset_kv_cache() -> std::expected<void, status::error>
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
