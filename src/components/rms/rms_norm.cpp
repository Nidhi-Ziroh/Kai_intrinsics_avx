#include "rms_norm.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "core/kernel/normalization.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/span_vector.hpp"
#include "core/utils/bitmask.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <omp.h>
#include <span>
#include <vector>

using value_type = component::rms_norm::value_type;

auto component::rms_norm::forward_parallel(
    std::vector<tiled::row_row_major_numa_bf16>& output_x,
    std::vector<tiled::row_row_major_numa_bf16>& input_x,
    configs::batch_config& batch) noexcept -> void
{
    const std::size_t total_cores = model_planner::max_threads;

    const auto num_row_elements          = m_config.vector_dim();
    const auto one_over_num_row_elements = 1.0F / static_cast<float>(num_row_elements);

    const auto max_threads = model_planner::max_threads;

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

#pragma omp parallel num_threads(max_threads)
    {
        auto tid         = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid   = tid % m_hw_config.cores_per_socket();
        auto input_x_idx = model_planner::get_input_rms_out_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto actual_rows = (input_x_idx == model_planner::partition::input_x_parts - 1)
                               ? tokens_at_last_part
                               : tokens_at_first_part;
        auto row_indices = model_planner::get_rms_row_indices(actual_rows, local_tid, total_cores);
        auto num_rows_to_process = row_indices->size();
        auto start_row_index     = num_rows_to_process > 0 ? row_indices->front() : -1;

        for (std::size_t i = 0; i < num_rows_to_process; ++i)
        {
            const auto row_index = start_row_index + i;
            auto row = input_x[input_x_idx].ith_row(row_index).chunk(0); // Tiled matrix with 1 tile
            auto result_row =
                output_x[input_x_idx].ith_row(row_index).chunk(0); // Tiled matrix with 1 tile

            kernel::rms_norm_bf16(
                row,
                m_gamma_array,
                m_config.rms_norm_eps(),
                one_over_num_row_elements,
                result_row);
        }
    }
}

auto component::rms_norm::forward_parallel_batch(
    std::vector<tiled::row_row_major_numa_bf16>& output_x,
    std::vector<tiled::row_row_major_numa_bf16>& input_x,
    const utils::bitmask& mask) noexcept -> void
{
    const std::size_t total_cores = model_planner::max_threads;

    const auto num_row_elements          = m_config.vector_dim();
    const auto one_over_num_row_elements = 1.0F / static_cast<float>(num_row_elements);

    const auto max_threads = model_planner::max_threads;

    auto total_padded_tokens  = mask.size();
    auto x_partition          = model_planner::partition::input_x_parts;
    auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part      = ceil_divide(total_padded_tokens, x_partition);
    auto tokens_at_first_part = std::min(
        total_padded_tokens,
        core_x_partition * ceil_divide(tokens_per_part, core_x_partition));

    std::size_t tokens_at_last_part = tokens_at_first_part;
    if (x_partition > 1) { tokens_at_last_part = total_padded_tokens - tokens_at_first_part; }

#pragma omp parallel num_threads(max_threads)
    {
        auto tid         = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid   = tid % m_hw_config.cores_per_socket();
        auto input_x_idx = model_planner::get_input_rms_out_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto actual_rows = (input_x_idx == model_planner::partition::input_x_parts - 1)
                               ? tokens_at_last_part
                               : tokens_at_first_part;

        // Part i starts tokens_at_first_part * i into the padded token stream;
        // with a single partition this is 0 (part 0 is also the last part).
        auto idx_offset  = input_x_idx * tokens_at_first_part;
        auto row_indices = model_planner::get_rms_row_indices(actual_rows, local_tid, total_cores);
        auto num_rows_to_process = row_indices->size();
        auto start_row_index     = num_rows_to_process > 0 ? row_indices->front() : -1;
        for (std::size_t i = 0; i < num_rows_to_process; ++i)
        {
            const auto row_index = start_row_index + i;
            const auto mask_idx  = row_index + idx_offset;
            if (mask.test(mask_idx))
            {
                auto row =
                    input_x[input_x_idx].ith_row(row_index).chunk(0); // Tiled matrix with 1 tile
                auto result_row =
                    output_x[input_x_idx].ith_row(row_index).chunk(0); // Tiled matrix with 1 tile

                kernel::rms_norm_bf16(
                    row,
                    m_gamma_array,
                    m_config.rms_norm_eps(),
                    one_over_num_row_elements,
                    result_row);
            }
        }
    }
}

auto component::rms_norm::forward_next_parallel(
    tiled::matrix_view<value_type, row_major, row_major> x_output,
    tiled::matrix_view<value_type, row_major, row_major> x_input) const noexcept -> void
{
    const auto num_row_elements          = m_config.vector_dim();
    const auto one_over_num_row_elements = 1.0F / static_cast<float>(num_row_elements);

    auto row        = x_input.ith_row(0).chunk(0);  // Tiled matrix with 1 tile
    auto result_row = x_output.ith_row(0).chunk(0); // Tiled matrix with 1 tile

    kernel::rms_norm_bf16(
        row,
        m_gamma_array,
        m_config.rms_norm_eps(),
        one_over_num_row_elements,
        result_row);
}

auto component::rms_norm::forward_next_batch(
    std::vector<tiled::row_row_major_numa_bf16>& output_x,
    std::vector<tiled::row_row_major_numa_bf16>& input_x,
    configs::batch_config& batch) noexcept -> void
{
    const std::size_t total_cores = model_planner::max_threads;

    const auto num_row_elements          = m_config.vector_dim();
    const auto one_over_num_row_elements = 1.0F / static_cast<float>(num_row_elements);

    const auto max_threads = model_planner::max_threads;

#pragma omp parallel num_threads(max_threads)
    {
        auto tid         = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid   = tid % m_hw_config.cores_per_socket();
        auto input_x_idx = model_planner::get_input_rms_out_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto actual_rows = batch.total_requests();
        auto row_indices = model_planner::get_rms_row_indices(actual_rows, local_tid, total_cores);
        auto num_rows_to_process = row_indices->size();
        auto start_row_index     = num_rows_to_process > 0 ? row_indices->front() : -1;

        for (std::size_t i = 0; i < num_rows_to_process; ++i)
        {
            const auto row_index = start_row_index + i;
            auto row = input_x[input_x_idx].ith_row(row_index).chunk(0); // Tiled matrix with 1 tile
            auto result_row =
                output_x[input_x_idx].ith_row(row_index).chunk(0); // Tiled matrix with 1 tile

            kernel::rms_norm_bf16(
                row,
                m_gamma_array,
                m_config.rms_norm_eps(),
                one_over_num_row_elements,
                result_row);
        }
    }
}