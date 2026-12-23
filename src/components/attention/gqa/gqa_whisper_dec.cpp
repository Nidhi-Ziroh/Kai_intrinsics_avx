#include "gqa_whisper_dec.hpp"

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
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
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/multiplication/mat_mat.hpp"
#include "core/utils/conversions.hpp"
#include "core/utils/utils.hpp"
#include "omp.h"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <fstream>
#include <ios>
#include <memory>
#include <print>
#include <utility>
#include <vector>

namespace component {

    gqa_whisper_dec::gqa_whisper_dec(
        configs::model_config model_config,
        std::shared_ptr<buffer::gqa_buffer> buffer,
        std::unique_ptr<weights::gqa_weights> weights,
        std::unique_ptr<component::kv_cache> KV_cache)
        : m_config{ std::move(model_config) },
          m_buffer{ std::move(buffer) },
          m_weights{ std::move(weights) },
          m_kv_cache{ std::move(KV_cache) },
          m_hw_config{ configs::hardware_config::construct() }
    {
    }

    auto gqa_whisper_dec::forward_next_parallel(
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

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid               = static_cast<std::size_t>(omp_get_thread_num());
            auto attn_wkv_idx      = model_planner::get_attn_wkv_idx(m_hw_config, tid);
            auto attn_wq_idx       = model_planner::get_attn_wq_idx(m_hw_config, tid);
            auto attn_cache_kv_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

            auto total_cores   = m_hw_config.cores_per_socket();
            auto local_tid     = tid % total_cores;
            auto cores_per_ops = total_cores / 3;
            if (local_tid < cores_per_ops)
            {
                auto xwk_state =
                    kernel::kv_cache::next_token_compute_and_update_cache_K_no_rope(
                        (*m_buffer).K_out[attn_wkv_idx],
                        (*m_buffer).K_out_intermediate[attn_wkv_idx],
                        input_x[0],
                        (*m_weights).weight_k[attn_wkv_idx],
                        (*m_weights).bias_k_fp32.value()[attn_wkv_idx],
                        seq_no,
                        (*m_kv_cache).cache_K[attn_cache_kv_idx],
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
                    (*m_kv_cache).cache_V[attn_cache_kv_idx],
                    cores_per_ops,
                    local_tid % cores_per_ops);
            }
            else if (local_tid < (cores_per_ops * 3))
            {
                auto xwq_state = kernel::gemm_parallel::gemv_parallel_tm_rm_tm_bias(
                    (*m_buffer).Q_out[attn_wq_idx],
                    (*m_buffer).Q_out_intermediate[attn_wq_idx],
                    input_x[0],
                    (*m_weights).weight_q[attn_wq_idx],
                    (*m_weights).bias_q_fp32.value()[attn_wq_idx],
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
            auto head_index    = model_planner::partition::gqa_next_head_id_for_core[tid];
            auto kv_head_index = model_planner::partition::gqa_next_kv_head_id_for_core[tid];
            if (local_core_tid < (model_planner::partition::cores_per_head_next *
                                  model_planner::partition::heads_per_node))
            {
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
        }

#pragma omp parallel for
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
            auto head_index    = model_planner::partition::gqa_next_head_id_for_core[tid];
            auto kv_head_index = model_planner::partition::gqa_next_kv_head_id_for_core[tid];
            if (local_core_tid < (model_planner::partition::cores_per_head_next *
                                  model_planner::partition::heads_per_node))
            {
                auto local_head_index = head_index % model_planner::partition::heads_per_node;
                auto local_kv_head_index =
                    kv_head_index % model_planner::partition::kv_heads_per_node;

                auto attn_QKTV_idx    = model_planner::get_attn_out_QKTV_idx(m_hw_config, tid);
                auto attn_cache_V_idx = model_planner::get_attn_cache_KV_idx(m_hw_config, tid);

                // Each thread computes its partial score x cache_V slice
                // into a private fp32 buffer (no contention).
                (*m_buffer).QkTV_partial_buffers[tid].update_row_size(1);
                auto partial_view = (*m_buffer).QkTV_partial_buffers[tid].view();
                memset(
                    partial_view.data().data(),
                    0,
                    partial_view.data().size() * sizeof(float));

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

            auto wo_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging_bias(
                output_x[0].view(),
                (*m_buffer).wo_out_intermediate[attn_wo_idx].view(),
                (*m_buffer).QkTV_out[0].view(),
                (*m_weights).weight_o[attn_wo_idx].view(),
                (*m_weights).bias_o_fp32.value()[attn_wo_idx].view(),
                (attn_wo_idx * (*m_weights).weight_o[0].cols()),
                total_cores,
                local_tid);
        }

        return {};
    }

    auto gqa_whisper_dec::resize_for_next_token_generation() -> std::expected<void, status::error>
    {
        if (auto first_error =
                status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto gqa_whisper_dec::reset() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error((*m_buffer).reset()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto gqa_whisper_dec::reset_kv_cache() -> std::expected<void, status::error>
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
