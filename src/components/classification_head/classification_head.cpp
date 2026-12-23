#include "classification_head.hpp"

#include "components/classification_head/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "omp.h"
#include "optimizer/model_planner.hpp"

#include "core/simd/dispatcher.hpp"
#include <cmath>
#include <cstring>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

auto component::classification_head::construct(
    weights::classification_head_weights weights,
    buffer::lm_head_buffer result_buffer,
    std::optional<std::span<__bf16>> bias) noexcept
    -> std::expected<classification_head, status::error>
{
    if (bias.has_value())
    {
        initialize_buffer_with_bias(result_buffer.m_output_bf16[0].view(), bias.value());
    }

    return classification_head{ std::move(weights), std::move(result_buffer) };
}

auto component::classification_head::forward_parallel(
    tiled::row_row_major_numa_bf16& hidden) noexcept -> std::optional<classification_result>
{
    m_result_buffer.clear_buffer();

    std::vector<__bf16> cls_token(hidden.cols());

    std::memcpy(
        cls_token.data(),
        hidden.tile(0, 0).ith_row(0).data(),
        hidden.cols() * sizeof(__bf16));

    auto cls_mat = basic::matrix<__bf16, row_major>::construct_from(cls_token, 1, hidden.cols());

    auto cls_tile = tiled::matrix<__bf16, row_major, row_major>::construct_from(
        cls_mat.value(),
        1,
        hidden.cols());

    std::expected<void, status::error> result = {};
    auto total_cores                          = m_hw_config.cores_per_socket();

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid         = static_cast<std::size_t>(omp_get_thread_num());
        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto local_tid   = tid % total_cores;

        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            cls_tile.value().view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);

        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }

    auto merge_out = p_merge();
    return select_class(merge_out.view(), 1);
}

auto component::classification_head::get_logits(tiled::row_row_major_numa_bf16& hidden) noexcept
    -> basic::matrix<float, row_major>
{
    m_result_buffer.clear_buffer();

    std::vector<__bf16> cls_token(hidden.cols());

    std::memcpy(
        cls_token.data(),
        hidden.tile(0, 0).ith_row(0).data(),
        hidden.cols() * sizeof(__bf16));

    auto cls_mat = basic::matrix<__bf16, row_major>::construct_from(cls_token, 1, hidden.cols());

    auto cls_tile = tiled::matrix<__bf16, row_major, row_major>::construct_from(
        cls_mat.value(),
        1,
        hidden.cols());

    const std::size_t total_cores = m_hw_config.cores_per_socket();

#pragma omp parallel num_threads(total_cores)
    {
        auto tid = static_cast<std::size_t>(omp_get_thread_num());

        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[0].view(),
            m_result_buffer.m_output_fp32[0].view(),
            cls_tile.value().view(),
            m_weights.m_weight[0].view(),
            total_cores,
            tid);
    }

    return p_merge_fp32();
}

auto component::classification_head::select_class(
    tiled::matrix_view<__bf16, row_major, row_major> logits,
    std::size_t seq_len) noexcept -> std::optional<classification_result>
{
    if (seq_len == 0) { return std::nullopt; }

    const std::size_t row = 0;

    const auto row_view = logits.ith_row(row);

    std::size_t best_id = 0;

    float best_val = -std::numeric_limits<float>::infinity();

    for (std::size_t i = 0; i < logits.cols(); ++i)
    {
        const float val = simd::dispatch::default_bf16_ops::scalar_to_float(row_view[i]);

        if (val > best_val)
        {
            best_val = val;
            best_id  = i;
        }
    }

    auto sum = 0.0F;

    for (std::size_t i = 0; i < logits.cols(); ++i)
    {
        const float val = simd::dispatch::default_bf16_ops::scalar_to_float(row_view[i]);

        sum += std::exp(val - best_val);
    }

    const auto confidence = 1.0F / sum;

    return classification_result{ .class_id = best_id, .confidence = confidence };
}

auto component::classification_head::initialize_buffer_with_bias(
    tiled::matrix_view<__bf16, row_major, row_major> mat,
    std::span<const __bf16> bias) noexcept -> void
{
    const std::size_t rows = mat.rows();
    const std::size_t cols = mat.cols();

    auto out_vec = mat.data();

    const std::span<__bf16> out(out_vec.begin(), rows * cols);

    for (std::size_t r = 0; r < rows; ++r)
    {
        auto row = out.subspan(r * cols, cols);

        std::memcpy(row.data(), bias.data(), bias.size() * sizeof(__bf16));
    }
}

auto component::classification_head::p_merge() -> tiled::matrix<__bf16, row_major, row_major>
{
    const std::size_t vec_size = m_result_buffer.m_output_bf16.size();
    const std::size_t mat_col  = model_planner::partition::node_tiling::sz_lm_w1_col_tile;

    const std::size_t out_len = mat_col * vec_size;

    std::vector<__bf16> output(out_len);

    for (std::size_t i = 0; i < vec_size; ++i)
    {
        std::memcpy(
            output.data() + (i * mat_col),

            m_result_buffer.m_output_bf16[i].data_handle(),

            mat_col * sizeof(__bf16));
    }

    auto out_mat = basic::matrix<__bf16, row_major>::construct_from(output, 1, out_len);

    auto out_tile_mat =
        tiled::matrix<__bf16, row_major, row_major>::construct_from(out_mat.value(), 1, out_len);

    return std::move(*out_tile_mat);
}

auto component::classification_head::p_merge_fp32() -> basic::matrix<float, row_major>
{
    const std::size_t vec_size = m_result_buffer.m_output_fp32.size();

    const std::size_t mat_col = m_result_buffer.m_output_fp32[0].cols();

    const std::size_t out_len = mat_col * vec_size;

    std::vector<float> output(out_len);

    for (std::size_t i = 0; i < vec_size; ++i)
    {
        std::memcpy(
            output.data() + (i * mat_col),

            m_result_buffer.m_output_fp32[i].data_handle(),

            mat_col * sizeof(float));
    }

    auto out_mat = basic::matrix<float, row_major>::construct_from(output, 1, out_len);

    return std::move(*out_mat);
}