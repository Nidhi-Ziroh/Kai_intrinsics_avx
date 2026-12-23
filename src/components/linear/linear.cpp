#include "linear.hpp"

#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "optimizer/model_planner.hpp"
#include "weights.hpp"

#include <cstddef>
#include <expected>
#include <omp.h>
#include <vector>

namespace component {

    auto linear::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
        -> std::expected<void, status::error>
    {
        const std::size_t cores_per_numa = m_hw_config.cores_per_numa();
        const std::size_t actual_rows    = input_x[0].rows();
        const std::size_t tile_rows      = model_planner::partition::core_tiling::sz_x_row_M;
        const std::size_t actual_tiles   = (actual_rows + tile_rows - 1) / tile_rows;

        std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid       = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid = tid % cores_per_numa;
            auto numa_node = m_hw_config.get_node_id(tid);

            auto input_x_idx = model_planner::get_input_x_idx(m_hw_config, tid);
            auto weight_idx  = input_x_idx;
            auto bias_idx    = input_x_idx;

            auto output_idx = input_x_idx;

            auto merging_offset =
                input_x_idx * (model_planner::partition::node_tiling::sz_x_col_N / 2);

            if (input_x_idx >= input_x.size() || weight_idx >= (*m_weights).weight.size() ||
                output_idx >= output_x.size())
            {
#pragma omp critical
                if (!result)
                {
                    result = status::error::construct(
                        status::error_code::invalid_arguments,
                        "Partition index out of bounds");
                }
            }

            auto linear_state = kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias(
                output_x[input_x_idx].view(),
                (*m_buffer).linear_out_intermediate[input_x_idx].view(),
                input_x[input_x_idx].view(),
                (*m_weights).weight[0].view(),
                (*m_weights).bias_fp32[0].view(),
                actual_tiles,
                cores_per_numa,
                local_tid);

            if (auto err = status::check_error(linear_state))
            {
#pragma omp critical
                if (!result) { result = err->propagate(); }
            }
        }

        return result;
    }

    auto linear::forward_next_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& output_x,
        std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
        -> std::expected<void, status::error>
    {
        if (auto err = status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return err->propagate();
        }

        const std::size_t cores_per_numa = m_hw_config.cores_per_numa();

        std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid         = static_cast<std::size_t>(omp_get_thread_num());
            auto local_tid   = tid % cores_per_numa;
            auto input_x_idx = model_planner::get_input_x_idx(m_hw_config, tid);

            auto linear_state = kernel::gemm_parallel::gemv_parallel_tm_rm_tm_bias(
                output_x[input_x_idx].view(),
                (*m_buffer).linear_out_intermediate[input_x_idx].view(),
                input_x[0].view(),
                (*m_weights).weight[0].view(),
                (*m_weights).bias_fp32[0].view(),
                cores_per_numa,
                local_tid);

            if (auto err = status::check_error(linear_state))
            {
#pragma omp critical
                if (!result) { result = err->propagate(); }
            }
        }

        return result;
    }

    auto linear::resize_for_next_token_generation() -> std::expected<void, status::error>
    {
        if (auto first_error =
                status::check_error(m_buffer->resize_for_next_token_generation()))
        {
            return first_error->propagate();
        }
        return {};
    }

    auto linear::reset() -> std::expected<void, status::error>
    {
        if (auto first_error = status::check_error((*m_buffer).reset()))
        {
            return first_error->propagate();
        }
        return {};
    }

} // namespace component
