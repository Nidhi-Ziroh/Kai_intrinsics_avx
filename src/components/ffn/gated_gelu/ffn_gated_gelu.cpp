#include "ffn_gated_gelu.hpp"
#include "components/config/batch.hpp"
#include "components/ffn/ffn_l1_flag.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/fusion.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <omp.h>
#include <vector>

namespace component {

    auto ffn_gated_gelu::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        configs::batch_config& batch) noexcept -> std::expected<void, status::error>
    {
        const std::size_t total_cores = model_planner::max_threads;
        auto x_partition              = model_planner::partition::input_x_parts;
        auto core_x_partition         = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part          = ceil_divide(batch.prompt_at(0).input_size(), x_partition);
        auto tokens_at_first_part     = std::min(
            batch.prompt_at(0).input_size(),
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1)
        {
            tokens_at_last_part = batch.prompt_at(0).input_size() - tokens_at_first_part;
        }

        auto k_partition               = model_planner::partition::core_tiling::sz_cache_k_col_tile;
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

        std::expected<void, status::error> result = {};
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid = static_cast<std::size_t>(omp_get_thread_num());

            auto local_tid = tid % m_hw_config.cores_per_numa();

            auto input_x_idx     = model_planner::get_input_x_idx(m_hw_config, tid);
            auto ffn_w1_idx      = model_planner::get_ffn_w1_idx(m_hw_config, tid);
            auto ffn_w2_idx      = model_planner::get_ffn_w2_idx(m_hw_config, tid);
            auto ffn_out_xw1_idx = model_planner::get_ffn_out_xw1_idx(m_hw_config, tid);
            auto ffn_out_xw2_idx = model_planner::get_ffn_out_xw2_idx(m_hw_config, tid);
            auto ffn_out_o1_idx  = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);

            auto actual_tiles = active_tile_in_first_part;
            auto node_id      = m_hw_config.get_node_id(tid);
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto xw1_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
                (*m_buffer).xw1_out[ffn_out_xw1_idx].view(),
                (*m_buffer).xw1_out_intermediate[ffn_out_xw1_idx].view(),
                input_x[input_x_idx].view(),
                (*m_weights).w1[ffn_w1_idx].view(),
                m_hw_config.cores_per_numa(),
                local_tid,
                actual_tiles);
            auto xw2_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
                (*m_buffer).xw2_out[ffn_out_xw2_idx].view(),
                (*m_buffer).xw2_out_intermediate[ffn_out_xw2_idx].view(),
                input_x[input_x_idx].view(),
                (*m_weights).w2[ffn_w2_idx].view(),
                m_hw_config.cores_per_numa(),
                local_tid,
                actual_tiles);

            if (auto err = status::check_error(xw1_state, xw2_state)) { result = err->propagate(); }

            kernel::fused_gated_gelu_elementwise_multiply_parallel_merging(
                (*m_buffer).xw1_out_intermediate[ffn_out_xw1_idx].view(),
                (*m_buffer).xw2_out_intermediate[ffn_out_xw2_idx].view(),
                (*m_buffer).o1_out[ffn_out_o1_idx].view(),
                m_hw_config.cores_per_numa(),
                local_tid,
                ffn_out_xw1_idx / 2,
                (*m_weights).w1[ffn_w1_idx].vertical_tiles(),
                model_planner::partition::core_tiling::sz_w1_col_tile,
                actual_tiles);
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_numa();

            auto ffn_w3_idx      = model_planner::get_ffn_w3_idx(m_hw_config, tid);
            auto ffn_out_xw3_idx = model_planner::get_ffn_out_w3_idx(m_hw_config, tid);
            auto ffn_out_o1_idx  = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);

            auto actual_tiles = active_tile_in_first_part;
            auto node_id      = m_hw_config.get_node_id(tid);
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto xw3_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging(
                output_x[ffn_out_o1_idx].view(),
                (*m_buffer).xw3_out_intermediate[ffn_out_xw3_idx].view(),
                (*m_buffer).o1_out[ffn_out_o1_idx].view(),
                (*m_weights).w3[ffn_w3_idx].view(),
                (ffn_w3_idx * (*m_weights).w3[0].cols()),
                m_hw_config.cores_per_numa(),
                local_tid,
                actual_tiles);

            if (auto err = status::check_error(xw3_state)) { result = err->propagate(); }
        }
        return result;
    }

    auto ffn_gated_gelu::forward_next_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
        -> std::expected<void, status::error>
    {
        const std::size_t total_cores = model_planner::max_threads;

        std::expected<void, status::error> result = {};
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_socket();

            auto total_cores = m_hw_config.cores_per_socket();

            auto ffn_w1_idx      = model_planner::get_ffn_w1_idx(m_hw_config, tid);
            auto ffn_w2_idx      = model_planner::get_ffn_w2_idx(m_hw_config, tid);
            auto ffn_out_xw1_idx = model_planner::get_ffn_out_xw1_idx(m_hw_config, tid);
            auto ffn_out_xw2_idx = model_planner::get_ffn_out_xw2_idx(m_hw_config, tid);
            auto ffn_out_o1_idx  = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);

            auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                (*m_buffer).xw1_out[ffn_w1_idx].view(),
                (*m_buffer).xw1_out_intermediate[ffn_w1_idx].view(),
                input_x[0].view(),
                (*m_weights).w1[ffn_w1_idx].view(),
                total_cores,
                local_tid);

            auto xw2_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                (*m_buffer).xw2_out[ffn_w2_idx].view(),
                (*m_buffer).xw2_out_intermediate[ffn_w2_idx].view(),
                input_x[0].view(),
                (*m_weights).w2[ffn_w2_idx].view(),
                total_cores,
                local_tid);

            if (auto err = status::check_error(xw1_state, xw2_state)) { result = err->propagate(); }

            kernel::fused_gated_gelu_elementwise_multiply_parallel_merging(
                (*m_buffer).xw1_out_intermediate[ffn_w2_idx].view(),
                (*m_buffer).xw2_out_intermediate[ffn_w2_idx].view(),
                (*m_buffer).o1_out[0].view(),
                total_cores,
                local_tid,
                ffn_w2_idx,
                (*m_weights).w1[ffn_w1_idx].vertical_tiles(),
                model_planner::partition::core_tiling::sz_w1_col_tile,
                1);
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_socket();

            auto total_cores = m_hw_config.cores_per_socket();

            auto ffn_w3_idx      = model_planner::get_ffn_w3_idx(m_hw_config, tid);
            auto ffn_out_xw3_idx = model_planner::get_ffn_out_w3_idx(m_hw_config, tid);
            auto ffn_out_o1_idx  = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);
            auto xw3_state       = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging(
                output_x[0].view(),
                (*m_buffer).xw3_out_intermediate[ffn_w3_idx].view(),
                (*m_buffer).o1_out[0].view(),
                (*m_weights).w3[ffn_w3_idx].view(),
                (ffn_w3_idx * (*m_weights).w3[0].cols()),
                total_cores,
                local_tid);

            if (auto err = status::check_error(xw3_state)) { result = err->propagate(); }
        }

        return result;
    }

    auto ffn_gated_gelu::forward_next_parallel_optimized(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
        -> std::expected<void, status::error>
    {
        if (ffn_l1_enabled()) {}
        return forward_next_parallel_single_region(output_x, input_x);
    }

    auto ffn_gated_gelu::forward_next_parallel_single_region(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
        -> std::expected<void, status::error>
    {
        std::expected<void, status::error> result = {};
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_socket();

            auto total_cores = m_hw_config.cores_per_socket();

            auto ffn_w1_idx = model_planner::get_ffn_w1_idx(m_hw_config, tid);
            auto ffn_w2_idx = model_planner::get_ffn_w2_idx(m_hw_config, tid);

            auto xw1_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                (*m_buffer).xw1_out[ffn_w1_idx].view(),
                (*m_buffer).xw1_out_intermediate[ffn_w1_idx].view(),
                input_x[0].view(),
                (*m_weights).w1[ffn_w1_idx].view(),
                total_cores,
                local_tid);

            auto xw2_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                (*m_buffer).xw2_out[ffn_w2_idx].view(),
                (*m_buffer).xw2_out_intermediate[ffn_w2_idx].view(),
                input_x[0].view(),
                (*m_weights).w2[ffn_w2_idx].view(),
                total_cores,
                local_tid);

            if (auto err = status::check_error(xw1_state, xw2_state)) { result = err->propagate(); }

            kernel::fused_gated_gelu_elementwise_multiply_parallel_merging(
                (*m_buffer).xw1_out_intermediate[ffn_w2_idx].view(),
                (*m_buffer).xw2_out_intermediate[ffn_w2_idx].view(),
                (*m_buffer).o1_out[0].view(),
                total_cores,
                local_tid,
                ffn_w2_idx,
                (*m_weights).w1[ffn_w1_idx].vertical_tiles(),
                model_planner::partition::core_tiling::sz_w1_col_tile,
                1);

#pragma omp barrier

            auto ffn_w3_idx = model_planner::get_ffn_w3_idx(m_hw_config, tid);

            auto xw3_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging(
                output_x[0].view(),
                (*m_buffer).xw3_out_intermediate[ffn_w3_idx].view(),
                (*m_buffer).o1_out[0].view(),
                (*m_weights).w3[ffn_w3_idx].view(),
                (ffn_w3_idx * (*m_weights).w3[0].cols()),
                total_cores,
                local_tid);

            if (auto err = status::check_error(xw3_state)) { result = err->propagate(); }
        }

        return result;
    }

    auto ffn_gated_gelu::resize_for_next_token_generation() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto ffn_gated_gelu::reset() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error((*m_buffer).reset()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto ffn_gated_gelu::p_merge_output_next(
        std::vector<tiled::row_row_major_numa_bf16>& input_vec,
        std::vector<tiled::row_row_major_numa_bf16>& output_x) -> void
    {
        using config = model_planner::partition;

        const auto block_cols = config::node_tiling::sz_w3_col_tile;

        auto dest = output_x[0].tile(0, 0);

        for (int i = 0; i < config::ffn_out_w3_out_parts; i += 2)
        {
            const auto col_offset = (i / 2) * block_cols;
            auto src_tile         = input_vec[i].tile(0, 0);

            std::memcpy(
                dest.ith_row(0).data() + col_offset,
                src_tile.ith_row(0).data(),
                src_tile.ith_row(0).size() * 2);
        }
    }

    auto ffn_gated_gelu::p_merge_output(
        std::vector<tiled::row_row_major_numa_bf16>& input_vec,
        std::vector<tiled::row_row_major_numa_bf16>& output_x) -> void
    {
        using config = model_planner::partition;

        const auto tile_rows  = config::core_tiling::sz_x_row_M;
        const auto block_rows = config::node_tiling::sz_x_row_M;
        const auto block_cols = config::node_tiling::sz_w3_col_tile;

        for (int i = 0; i < config::ffn_out_w3_out_parts; ++i)
        {
            const auto row_offset = (i % 2);
            auto dest             = output_x[row_offset].tile(0, 0);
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

} // namespace component
