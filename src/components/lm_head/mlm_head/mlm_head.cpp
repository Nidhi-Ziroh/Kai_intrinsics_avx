#include "mlm_head.hpp"
#include "components/config/batch.hpp"
#include "components/lm_head/mlm_head/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"

#include "core/simd/dispatcher.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <limits>
#include <omp.h>
#include <optional>
#include <utility>
#include <vector>

namespace component {

    auto mlm_head::construct(
        weights::mlm_head_weights weights,
        buffer::lm_head_buffer result_buffer,
        configs::hardware_config hw_config) noexcept -> std::expected<mlm_head, status::error>
    {
        for (std::size_t idx = 0; idx < result_buffer.m_output_bf16.size(); ++idx)
        {
            std::ranges::fill(
                result_buffer.m_output_bf16[idx].data(),
                simd::dispatch::default_bf16_ops::scalar_to_bf16(0.0F));
            std::ranges::fill(result_buffer.m_output_fp32[idx].data(), 0.0F);
        }

        return mlm_head{ std::move(weights), std::move(result_buffer), hw_config };
    }

    auto mlm_head::forward_parallel(
        std::vector<tiled::row_row_major_numa_bf16>& hidden,
        const std::vector<std::size_t>& mask_positions,
        configs::batch_config& batch) noexcept -> std::optional<std::vector<std::size_t>>
    {
        if (mask_positions.empty()) { return std::nullopt; }

        auto x_partition = model_planner::partition::input_x_parts;

        auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;

        auto tokens_size = batch.prompt_at(0).input_size();

        auto tokens_per_part = ceil_divide(tokens_size, x_partition);

        auto tokens_in_first_part = std::min(
            tokens_size,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));

        auto tokens_in_last_part = tokens_in_first_part;

        if (x_partition > 1) { tokens_in_last_part = tokens_size - tokens_in_first_part; }

        std::vector<std::size_t> outputs;

        outputs.reserve(mask_positions.size());

        for (auto mask_pos : mask_positions)
        {
            auto input_x_idx = (x_partition > 1 && mask_pos >= tokens_in_first_part) ? 1 : 0;

            auto local_row = input_x_idx == 0 ? mask_pos : mask_pos - tokens_in_first_part;

            auto mask_input_ = tiled::row_row_major_numa_bf16::construct(
                1,
                hidden[input_x_idx].cols(),
                1,
                hidden[input_x_idx].cols(),
                hidden[input_x_idx].node_id());

            if (!mask_input_) { return std::nullopt; }

            auto mask_input = std::move(*mask_input_);

            auto src_row = hidden[input_x_idx].view().ith_row(local_row);

            auto dst_row = mask_input.view().ith_row(0);

            for (std::size_t idx = 0; idx < hidden[input_x_idx].cols(); ++idx)
            {
                dst_row[idx] = src_row[idx];
            }

            std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid         = static_cast<std::size_t>(omp_get_thread_num());
                auto local_tid   = tid % m_hw_config.cores_per_socket();
                auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
                auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
                auto total_cores = m_hw_config.cores_per_socket();

                auto state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                    m_result_buffer.m_output_bf16[logit_idx].view(),
                    m_result_buffer.m_output_fp32[logit_idx].view(),
                    mask_input.view(),
                    m_weights.m_weight[lm_w1_idx].view(),
                    total_cores,
                    local_tid);

                if (auto err = status::check_error(state)) { result = err->propagate(); }
            }

            if (!result.has_value()) { return std::nullopt; }

            for (std::size_t idx = 0; idx < m_result_buffer.m_output_bf16.size(); ++idx)
            {
                auto output_view = m_result_buffer.m_output_bf16[idx].view();
                auto fp32_view   = m_result_buffer.m_output_fp32[idx].view();
                auto bias_view   = m_weights.m_bias[idx].view().ith_row(0);

                for (std::size_t col = 0; col < output_view.cols(); ++col)
                {
                    float val = fp32_view.ith_row(0)[col];
                    val += simd::dispatch::default_bf16_ops::scalar_to_float(bias_view[col]);
                    output_view.ith_row(0)[col] =
                        simd::dispatch::default_bf16_ops::scalar_to_bf16(val);
                }
            }

            auto merged = p_merge();

            auto merged_row = merged.view().ith_row(0);

            auto token = select_next_token(merged.view(), 1);

            if (!token.has_value()) { return std::nullopt; }

            outputs.push_back(*token);
        }

        return outputs;
    }

    auto mlm_head::get_logits(
        std::vector<tiled::row_row_major_numa_bf16>& hidden,
        const std::vector<std::size_t>& mask_positions,
        configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
    {
        if (mask_positions.empty())
        {
            auto empty = basic::matrix<float, row_major>::construct(0, 0);
            return std::move(*empty);
        }

        auto x_partition      = model_planner::partition::input_x_parts;
        auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;

        auto tokens_size = batch.prompt_at(0).input_size();

        auto tokens_per_part = ceil_divide(tokens_size, x_partition);

        auto tokens_in_first_part = std::min(
            tokens_size,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));

        std::size_t vocab_size = 0;

        for (auto cols : m_weights.m_actual_cols) { vocab_size += cols; }

        std::vector<float> all_logits;

        all_logits.reserve(mask_positions.size() * vocab_size);

        for (auto mask_pos : mask_positions)
        {
            m_result_buffer.clear_buffer();

            auto input_x_idx = (x_partition > 1 && mask_pos >= tokens_in_first_part) ? 1 : 0;

            auto local_row = (input_x_idx == 0) ? mask_pos : mask_pos - tokens_in_first_part;

            auto mask_input_ = tiled::row_row_major_numa_bf16::construct(
                1,
                hidden[input_x_idx].cols(),
                1,
                hidden[input_x_idx].cols(),
                hidden[input_x_idx].node_id());

            auto mask_input = std::move(*mask_input_);

            auto src_row = hidden[input_x_idx].view().ith_row(local_row);
            auto dst_row = mask_input.view().ith_row(0);

            for (std::size_t idx = 0; idx < hidden[input_x_idx].cols(); ++idx)
            {
                dst_row[idx] = src_row[idx];
            }

            std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
            {
                auto tid         = static_cast<std::size_t>(omp_get_thread_num());
                auto local_tid   = tid % m_hw_config.cores_per_socket();
                auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
                auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
                auto total_cores = m_hw_config.cores_per_socket();

                auto state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
                    m_result_buffer.m_output_bf16[logit_idx].view(),
                    m_result_buffer.m_output_fp32[logit_idx].view(),
                    mask_input.view(),
                    m_weights.m_weight[lm_w1_idx].view(),
                    total_cores,
                    local_tid);

                if (auto err = status::check_error(state)) { result = err->propagate(); }
            }

            for (std::size_t idx = 0; idx < m_result_buffer.m_output_bf16.size(); ++idx)
            {
                auto fp32_view = m_result_buffer.m_output_fp32[idx].view();
                auto bias_view = m_weights.m_bias[idx].view().ith_row(0);

                for (std::size_t col = 0; col < m_weights.m_actual_cols[idx]; ++col)
                {
                    fp32_view.ith_row(0)[col] +=
                        simd::dispatch::default_bf16_ops::scalar_to_float(bias_view[col]);
                }
            }

            auto merged = p_merge_fp32();

            auto row = merged.view().ith_row(0);

            float max_val       = row[0];
            std::size_t max_idx = 0;

            for (std::size_t idx = 1; idx < row.size(); ++idx)
            {
                if (row[idx] > max_val)
                {
                    max_val = row[idx];
                    max_idx = idx;
                }
            }

            all_logits.insert(all_logits.end(), merged.data().begin(), merged.data().end());
        }

        auto logits_matrix = basic::matrix<float, row_major>::construct_from(
            all_logits,
            mask_positions.size(),
            vocab_size);

        auto view = logits_matrix->view();

        for (std::size_t row_idx = 0; row_idx < logits_matrix->rows(); ++row_idx)
        {
            auto row_view = view.ith_row(row_idx);

            float max_val       = row_view[0];
            std::size_t max_idx = 0;

            for (std::size_t col_idx = 1; col_idx < row_view.size(); ++col_idx)
            {
                if (row_view[col_idx] > max_val)
                {
                    max_val = row_view[col_idx];
                    max_idx = col_idx;
                }
            }
        }

        return std::move(*logits_matrix);
    }

    auto mlm_head::p_merge() -> tiled::matrix<__bf16, row_major, row_major>
    {
        const std::size_t vec_size = m_result_buffer.m_output_bf16.size();

        std::size_t out_len = 0;

        for (auto cols : m_weights.m_actual_cols) { out_len += cols; }

        std::vector<__bf16> output(out_len);

        std::size_t offset = 0;

        for (std::size_t idx = 0; idx < vec_size; ++idx)
        {
            auto row = m_result_buffer.m_output_bf16[idx].view().ith_row(0);

            auto cols = m_weights.m_actual_cols[idx];

            for (std::size_t col = 0; col < cols; ++col) { output[offset + col] = row[col]; }

            offset += cols;
        }

        auto basic_out = basic::matrix<__bf16, row_major>::construct_from(output, 1, out_len);

        auto tiled_out = tiled::matrix<__bf16, row_major, row_major>::construct_from(
            basic_out.value(),
            1,
            out_len);

        return std::move(*tiled_out);
    }

    auto mlm_head::p_merge_fp32() -> basic::matrix<float, row_major>
    {
        const std::size_t vec_size = m_result_buffer.m_output_fp32.size();

        std::size_t out_len = 0;

        for (auto cols : m_weights.m_actual_cols) { out_len += cols; }

        std::vector<float> output(out_len);

        std::size_t offset = 0;

        for (std::size_t idx = 0; idx < vec_size; ++idx)
        {
            auto mat_col = m_weights.m_actual_cols[idx];

            std::memcpy(
                output.data() + offset,
                m_result_buffer.m_output_fp32[idx].data_handle(),
                mat_col * sizeof(float));

            offset += mat_col;
        }

        auto out_mat = basic::matrix<float, row_major>::construct_from(output, 1, out_len);

        return std::move(*out_mat);
    }

    auto mlm_head::select_next_token(
        tiled::matrix_view<__bf16, row_major, row_major> logits,
        std::size_t seq_len) const noexcept -> std::optional<std::size_t>
    {
        if (seq_len == 0) { return std::nullopt; }

        auto row = logits.ith_row(seq_len - 1);

        std::size_t best = 0;
        float best_val   = -std::numeric_limits<float>::infinity();

        std::size_t vocab = 0;

        for (auto cols : m_weights.m_actual_cols) { vocab += cols; }

        for (std::size_t idx = 0; idx < vocab; ++idx)
        {
            auto val = simd::dispatch::default_bf16_ops::scalar_to_float(row[idx]);
            if (val > best_val)
            {
                best_val = val;
                best     = idx;
            }
        }

        return best;
    }

} // namespace component
