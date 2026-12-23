#include "gqa_whisper_enc.hpp"

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <utility>
#include <vector>

namespace component {

    gqa_softmax_whisper_enc::gqa_softmax_whisper_enc(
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

    auto gqa_softmax_whisper_enc::forward_parallel(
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

        auto k_partition = model_planner::partition::core_tiling::sz_cache_k_col_tile; // 64
        auto tile_in_each_part = input_x[0].rows() / k_partition; // Need to be divisible
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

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

            auto xwk_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias(
                (*m_buffer).K_out[attn_out_KV_idx],
                (*m_buffer).K_out_intermediate[attn_out_KV_idx],
                input_x[input_x_idx],
                (*m_weights).weight_k[attn_wk_idx],
                (*m_weights).bias_k_fp32.value()[attn_wk_idx],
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
        }

        for (std::size_t node = 0; node < model_planner::partition::nodes; node++)
        {
            auto tiles_to_copy =
                (node % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;
            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            for (std::size_t i = 0; i < m_buffer->K_out[0].vertical_tiles(); ++i)
            {
                auto actual_rows = (node % 2) == 0
                                       ? tokens_at_first_part %
                                             model_planner::partition::core_tiling::sz_x_row_M
                                       : tokens_at_last_part %
                                             model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0)
                {
                    auto last_active_tile_K =
                        (*m_buffer).K_out[node].tile(tiles_to_copy - 1, i);
                    auto last_active_tile_V =
                        (*m_buffer).V_out[node].tile(tiles_to_copy - 1, i);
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

                    for (std::size_t tile = tiles_to_copy; tile < tile_in_each_part; ++tile)
                    {
                        auto active_tile = (*m_buffer).K_out[node].tile(tile, i);
                        std::memset(
                            active_tile.data().data(),
                            0,
                            active_tile.data().size() * sizeof(__bf16));

                        active_tile = (*m_buffer).V_out[node].tile(tile, i);
                        std::memset(
                            active_tile.data().data(),
                            0,
                            active_tile.data().size() * sizeof(__bf16));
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

            auto xwq_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias(
                (*m_buffer).Q_out[attn_out_Q_idx],
                (*m_buffer).Q_out_intermediate[attn_out_Q_idx],
                input_x[input_x_idx],
                (*m_weights).weight_q[attn_wq_idx],
                (*m_weights).bias_q_fp32.value()[attn_wq_idx],
                actual_tiles, // Input on each partion of x
                m_hw_config.cores_per_numa(),
                local_tid);
        }

        for (std::size_t node = 0; node < model_planner::partition::nodes; node++)
        {
            auto tiles_to_copy =
                (node % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;

            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            for (std::size_t i = 0; i < m_buffer->Q_out[0].vertical_tiles(); ++i)
            {
                auto actual_rows = (node % 2) == 0
                                       ? tokens_at_first_part %
                                             model_planner::partition::core_tiling::sz_x_row_M
                                       : tokens_at_last_part %
                                             model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0)
                {
                    auto last_active_tile_Q =
                        (*m_buffer).Q_out[node].tile(tiles_to_copy - 1, i);

                    std::memset(
                        last_active_tile_Q.data().data() +
                            (actual_rows * last_active_tile_Q.cols()),
                        0,
                        (last_active_tile_Q.rows() - actual_rows) * last_active_tile_Q.cols() *
                            2);

                    for (std::size_t tile = tiles_to_copy; tile < tile_in_each_part; ++tile)
                    {
                        auto active_tile = (*m_buffer).Q_out[node].tile(tile, i);
                        std::memset(
                            active_tile.data().data(),
                            0,
                            active_tile.data().size() * sizeof(__bf16));
                    }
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

                auto head_index       = model_planner::partition::gqa_head_id_for_core[tid];
                auto kv_head_index    = model_planner::partition::gqa_kv_head_id_for_core[tid];
                auto local_head_index = head_index % total_heads_per_node;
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
                auto QkT_out_horizontal_tiles = m_buffer->QkT_out[0].horizontal_tiles();
                for (std::size_t tm = 0; tm < actual_tiles; ++tm)
                {
                    auto score = m_buffer->QkT_out[head_id].tile(tm, 0);
                    if (tm == actual_tiles - 1) { row_to_apply_fused -= (tm * score.rows()); }
                    div_by_root_dk(score, m_config.dk());
                    kernel::fused_softmax(score, row_to_apply_fused, score.cols());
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

        //! Floating point is not associative, due to which accumulation can have variance in
        //! output.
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

                auto head_index       = model_planner::partition::gqa_head_id_for_core[tid];
                auto kv_head_index    = model_planner::partition::gqa_kv_head_id_for_core[tid];
                auto local_head_index = head_index % total_heads_per_node;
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
            auto wo_state          = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging_bias(
                output_x[attn_out_QKTV_idx].view(),
                (*m_buffer).wo_out_intermediate[attn_out_wo_idx].view(),
                (*m_buffer).QkTV_out[attn_out_QKTV_idx].view(),
                (*m_weights).weight_o[attn_wo_idx].view(),
                (*m_weights).bias_o_fp32.value()[attn_wo_idx].view(),
                (attn_wo_idx * (*m_weights).weight_o[0].cols()),
                m_hw_config.cores_per_numa(),
                local_tid);
        }

        for (std::size_t part = 0; part < model_planner::partition::input_x_parts; part++)
        {
            auto tiles_to_copy =
                (part % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;

            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            for (std::size_t i = 0; i < output_x[0].vertical_tiles(); ++i)
            {
                auto actual_rows = (part % 2) == 0
                                       ? tokens_at_first_part %
                                             model_planner::partition::core_tiling::sz_x_row_M
                                       : tokens_at_last_part %
                                             model_planner::partition::core_tiling::sz_x_row_M;

                if (actual_rows > 0)
                {
                    auto last_active_tile_Q = output_x[part].tile(tiles_to_copy - 1, i);

                    std::memset(
                        last_active_tile_Q.data().data() +
                            (actual_rows * last_active_tile_Q.cols()),
                        0,
                        (last_active_tile_Q.rows() - actual_rows) * last_active_tile_Q.cols() *
                            2);

                    for (std::size_t tile = tiles_to_copy; tile < tile_in_each_part; ++tile)
                    {
                        auto active_tile = output_x[part].tile(tile, i);
                        std::memset(
                            active_tile.data().data(),
                            0,
                            active_tile.data().size() * sizeof(__bf16));
                    }
                }
            }
        }

        return {};
    }

    auto gqa_softmax_whisper_enc::p_merge_output(
        std::vector<tiled::row_row_major_numa_bf16>& input_vec,
        std::vector<tiled::row_row_major_numa_bf16>& output_x) -> void
    {
        using config = model_planner::partition;

        const auto tile_rows  = config::core_tiling::sz_x_row_M;
        const auto block_rows = config::node_tiling::sz_x_row_M;
        const auto block_cols = config::node_tiling::sz_wo_col_tile;

        for (int i = 0; i < model_planner::partition::attn_out_wo_parts; ++i)
        {
            const auto row_offset = (i % 2);

            auto dest = output_x[row_offset].tile(0, 0);

            const auto col_offset = (i / 2) * block_cols;

            for (int ht = 0; ht < input_vec[i].horizontal_tiles(); ++ht)
            {
                auto src_tile = input_vec[i].tile(ht, 0);

                for (int r = 0; r < tile_rows; ++r)
                {
                    std::memcpy(
                        dest.ith_row((ht * tile_rows) + r).data() + col_offset,
                        src_tile.ith_row(r).data(),
                        src_tile.ith_row(r).size() * 2);
                }
            }
        }
    }

    auto gqa_softmax_whisper_enc::resize_for_next_token_generation() -> std::expected<void, status::error>
    {
        if (auto first_error =
                status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto gqa_softmax_whisper_enc::reset() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error((*m_buffer).reset()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto gqa_softmax_whisper_enc::reset_kv_cache() -> std::expected<void, status::error>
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
