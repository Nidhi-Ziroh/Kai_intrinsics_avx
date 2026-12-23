#include "ffn_gelu.hpp"
#include "components/config/batch.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <omp.h>
#include <vector>

namespace component {

    auto ffn_gelu::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x,
        configs::batch_config& batch) noexcept -> std::expected<void, status::error>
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
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

        const std::size_t total_cores = model_planner::max_threads;

        std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_numa();

            auto input_x_idx     = model_planner::get_input_x_idx(m_hw_config, tid);
            auto ffn_w1_idx      = model_planner::get_ffn_w1_idx(m_hw_config, tid);
            auto ffn_out_xw1_idx = model_planner::get_ffn_out_xw1_idx(m_hw_config, tid);
            auto o1_idx          = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);

            auto actual_tiles = active_tile_in_first_part;
            auto node_id      = m_hw_config.get_node_id(tid);
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto xw1_state = kernel::gemm_parallel::gemm_bias_gelu_parallel_rm_rm_tm(
                (*m_buffer).o1_out[o1_idx].view(),
                (*m_buffer).xw1_out_intermediate[ffn_out_xw1_idx].view(),
                input_x[input_x_idx].view(),
                (*m_weights).w1[ffn_w1_idx].view(),
                (*m_weights).bias_w1_fp32.value()[ffn_w1_idx],
                m_hw_config.cores_per_numa(),
                local_tid,
                ffn_out_xw1_idx / 2,
                actual_tiles);

            if (auto err = status::check_error(xw1_state)) { result = err->propagate(); }
        }

        for (std::size_t part = 0; part < model_planner::partition::input_x_parts; part++)
        {
            auto tiles_to_copy =
                (part % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;

            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            for (std::size_t i = 0; i < m_buffer->o1_out[0].vertical_tiles(); ++i)
            {
                auto actual_rows =
                    (part % 2) == 0
                        ? tokens_at_first_part % model_planner::partition::core_tiling::sz_x_row_M
                        : tokens_at_last_part % model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0)
                {
                    auto last_active_tile_Q = (*m_buffer).o1_out[part].tile(tiles_to_copy - 1, i);

                    std::memset(
                        last_active_tile_Q.data().data() +
                            (actual_rows * last_active_tile_Q.cols()),
                        0,
                        (last_active_tile_Q.rows() - actual_rows) * last_active_tile_Q.cols() * 2);
                }
            }
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_numa();

            auto w2_idx   = model_planner::get_ffn_w2_idx(m_hw_config, tid);
            auto out_idx  = model_planner::get_ffn_out_w3_idx(m_hw_config, tid);
            auto o1_idx   = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);
            auto bias_idx = model_planner::get_ffn_w2_idx(m_hw_config, tid);

            auto actual_tiles = active_tile_in_first_part;
            auto node_id      = m_hw_config.get_node_id(tid);
            if ((node_id % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }

            auto xw2_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging_bias(
                output_x[o1_idx].view(),
                (*m_buffer).xw2_out_intermediate[out_idx].view(),
                (*m_buffer).o1_out[o1_idx].view(),
                (*m_weights).w2[w2_idx].view(),
                (*m_weights).bias_w2_fp32.value()[w2_idx],
                (w2_idx * (*m_weights).w2[0].cols()),
                m_hw_config.cores_per_numa(),
                local_tid,
                actual_tiles);

            if (auto err = status::check_error(xw2_state)) { result = err->propagate(); }
        }

        for (std::size_t part = 0; part < model_planner::partition::input_x_parts; part++)
        {
            auto tiles_to_copy =
                (part % 2 == 0) ? active_tile_in_first_part : active_tile_in_last_part;

            // Sets unused rows withing the tile partition to zeros; Populated due to bias;
            for (std::size_t i = 0; i < output_x[0].vertical_tiles(); ++i)
            {
                auto actual_rows =
                    (part % 2) == 0
                        ? tokens_at_first_part % model_planner::partition::core_tiling::sz_x_row_M
                        : tokens_at_last_part % model_planner::partition::core_tiling::sz_x_row_M;
                if (actual_rows > 0)
                {
                    auto last_active_tile_Q = output_x[part].tile(tiles_to_copy - 1, i);

                    std::memset(
                        last_active_tile_Q.data().data() +
                            (actual_rows * last_active_tile_Q.cols()),
                        0,
                        (last_active_tile_Q.rows() - actual_rows) * last_active_tile_Q.cols() * 2);
                }
            }
        }

        return result;
    }

    auto ffn_gelu::forward_next_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
        -> std::expected<void, status::error>
    {
        const std::size_t total_cores = model_planner::max_threads;

        std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_numa();

            auto input_x_idx     = model_planner::get_input_x_idx(m_hw_config, tid);
            auto ffn_w1_idx      = model_planner::get_ffn_w1_idx(m_hw_config, tid);
            auto ffn_out_xw1_idx = model_planner::get_ffn_out_xw1_idx(m_hw_config, tid);
            auto o1_idx          = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);

            auto xw1_state = kernel::gemm_parallel::gemv_bias_gelu_parallel_rm_rm_tm(
                (*m_buffer).o1_out[o1_idx].view(),
                (*m_buffer).xw1_out_intermediate[ffn_out_xw1_idx].view(),
                input_x[input_x_idx].view(),
                (*m_weights).w1[ffn_w1_idx].view(),
                (*m_weights).bias_w1_fp32.value()[ffn_w1_idx],
                m_hw_config.cores_per_numa(),
                local_tid,
                ffn_out_xw1_idx / 2);

            if (auto err = status::check_error(xw1_state)) { result = err->propagate(); }
        }

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % m_hw_config.cores_per_numa();

            auto w2_idx  = model_planner::get_ffn_w2_idx(m_hw_config, tid);
            auto out_idx = model_planner::get_ffn_out_w3_idx(m_hw_config, tid);
            auto o1_idx  = model_planner::get_ffn_out_o1_idx(m_hw_config, tid);

            auto xw2_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging_bias(
                output_x[o1_idx].view(),
                (*m_buffer).xw2_out_intermediate[out_idx].view(),
                (*m_buffer).o1_out[o1_idx].view(),
                (*m_weights).w2[w2_idx].view(),
                (*m_weights).bias_w2_fp32.value()[w2_idx],
                (w2_idx * (*m_weights).w2[0].cols()),
                m_hw_config.cores_per_numa(),
                local_tid);

            if (auto err = status::check_error(xw2_state)) { result = err->propagate(); }
        }

        return result;
    }

    auto ffn_gelu::resize_for_next_token_generation() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto ffn_gelu::reset() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error(m_buffer.get()->reset()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto ffn_gelu::p_merge_output_next(
        std::vector<tiled::matrix<value_type, row_major, row_major>>& input_vec,
        std::vector<tiled::matrix<value_type, row_major, row_major>>& output_x,
        std::size_t rows_to_process) -> void
    {
        using config = model_planner::partition;

        const auto block_cols = config::node_tiling::sz_w3_col_tile;

        auto dest = output_x[0].tile(0, 0);

        for (int i = 0; i < config::ffn_out_w3_out_parts; i += 2)
        {
            const auto col_offset = (i / 2) * block_cols;
            auto src_tile         = input_vec[i].tile(0, 0);

            if (rows_to_process == 0) { break; }

            std::memcpy(
                dest.ith_row(0).data() + col_offset,
                src_tile.ith_row(0).data(),
                src_tile.ith_row(0).size() * 2);
        }
    }

    auto ffn_gelu::p_merge_output(
        std::vector<tiled::row_row_major_numa_bf16>& input_vec,
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::size_t rows_to_process) -> void
    {
        using config = model_planner::partition;

        const auto tile_rows  = config::core_tiling::sz_x_row_M;
        const auto block_rows = config::node_tiling::sz_x_row_M;
        const auto block_cols = config::node_tiling::sz_w3_col_tile;

        auto dest = output_x[0].tile(0, 0);

        for (int i = 0; i < config::ffn_out_w3_out_parts; ++i)
        {
            const auto row_offset = (i % 2) * block_rows;
            const auto col_offset = (i / 2) * block_cols;

            for (int ht = 0; ht < input_vec[i].horizontal_tiles(); ++ht)
            {
                auto src_tile = input_vec[i].tile(ht, 0);

                for (int r = 0; r < tile_rows; ++r)
                {
                    const std::size_t global_row = row_offset + (ht * tile_rows) + r;

                    if (global_row >= rows_to_process) { break; }

                    std::memcpy(
                        dest.ith_row(global_row).data() + col_offset,
                        src_tile.ith_row(r).data(),
                        src_tile.ith_row(r).size() * 2);
                }
            }
        }
    }

} // namespace component
