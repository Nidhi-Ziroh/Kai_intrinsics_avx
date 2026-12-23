#include "lm_head.hpp"
#include "components/config/batch.hpp"
#include "components/lm_head/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/conversions.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "omp.h"
#include "optimizer/model_planner.hpp"

#include "core/simd/dispatcher.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

auto component::lm_head::construct(
    weights::lm_head_weights weights,
    buffer::lm_head_buffer result_buffer,
    std::optional<std::span<__bf16>> bias) noexcept -> std::expected<lm_head, status::error>
{
    if (bias.has_value())
    {
        component::lm_head::initialize_buffer_with_bias(
            result_buffer.m_output_bf16[0].view(),
            bias.value());
    }

    return lm_head{ std::move(weights), std::move(result_buffer) };
}

auto component::lm_head::forward_parallel(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::size_t tokens_size) noexcept -> std::optional<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};
    auto input_x_idx                          = model_planner::get_lm_input_idx(m_hw_config, 0);

    auto x_partition      = model_planner::partition::input_x_parts;
    auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part  = ceil_divide(tokens_size, x_partition);
    auto tokens_in_first_part =
        std::min(tokens_size, core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
    auto tokens_in_last_part = tokens_in_first_part;
    if (x_partition > 1) { tokens_in_last_part = tokens_size - tokens_in_first_part; }

    auto row_to_copy = tokens_in_last_part;
    if (row_to_copy == 0)
    {
        input_x_idx = 0;
        row_to_copy = tokens_in_first_part;
    }

    std::memcpy(
        hidden[input_x_idx].tile(0, 0).ith_row(0).data(),
        hidden[input_x_idx].tile(0, 0).ith_row(row_to_copy - 1).data(),
        hidden[input_x_idx].tile(0, 0).cols() * 2);

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        // auto input_x_idx = model_planner::get_lm_input_idx(m_hw_config, tid);
        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            // m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[input_x_idx].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    // auto merge_out = p_merge();
    // return select_next_token(merge_out.view(), 1,m_weights.m_actual_cols);
    auto t1 = *select_next_token(
        m_result_buffer.m_output_fp32,
        1,
        m_result_buffer.m_output_fp32[0].cols());

    return t1;
}

auto component::lm_head::forward_parallel_batch(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::size_t tokens_size,
    configs::batch_config& batch) noexcept -> std::vector<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};
    auto input_x_idx                          = model_planner::get_lm_input_idx(m_hw_config, 0);

    auto x_partition      = model_planner::partition::input_x_parts;
    auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part  = ceil_divide(tokens_size, x_partition);
    auto tokens_in_first_part =
        std::min(tokens_size, core_x_partition * ceil_divide(tokens_per_part, core_x_partition));

    std::size_t r = 0;
    for (std::size_t i = 0; i < batch.total_requests(); ++i)
    {
        auto end_index   = batch.prompt_at(i).start_index() + batch.prompt_at(i).input_size() - 1;
        auto input_idx   = end_index < tokens_in_first_part ? 0 : 1;
        auto index_local = end_index;
        if (end_index > tokens_in_first_part) { index_local = end_index - tokens_in_first_part; }

        std::memcpy(
            hidden[0].tile(0, 0).ith_row(r).data(),
            hidden[input_idx].tile(0, 0).ith_row(index_local).data(),
            hidden[input_idx].tile(0, 0).cols() * 2);
        r++;
    }
#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    std::vector<std::size_t> tokens;
    tokens.reserve(batch.total_requests());
    for (std::size_t i = 0; i < batch.total_requests(); ++i)
    {
        auto t = *select_next_token(
            m_result_buffer.m_output_bf16,
            i + 1,
            m_result_buffer.m_output_bf16[0].cols());
        tokens.emplace_back(t);
    }
    return tokens;
}
auto component::lm_head::forward_next_parallel_batch(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    configs::batch_config& batch) noexcept -> std::vector<std::size_t>
{
    std::expected<void, status::error> result = {};
#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    // #pragma omp parallel num_threads(model_planner::max_threads)
    //     {
    //         auto tid         = static_cast<std::size_t>(omp_get_thread_num());
    //         auto local_tid   = tid % 24;
    //         auto node_id     = tid / 24;
    //         auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    //             m_result_buffer.m_output_fp32_padded[node_id].view(),
    //             hidden[0].view(),
    //             m_weights.m_weight_padded[node_id].view(),
    //             24,
    //             local_tid);
    //         if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    //     }
    return select_next_tokens_batch(batch.total_requests());
}

auto component::lm_head::select_next_tokens_batch(std::size_t num_rows) noexcept
    -> std::vector<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;
    std::vector<std::size_t> tokens(num_rows, 0);

    const std::size_t unpadded_cols = m_result_buffer.m_output_bf16[0].cols();
    const std::size_t total_vocab   = m_result_buffer.m_output_bf16.size() * unpadded_cols;
    const std::size_t cores_per_row = num_rows == 0 ? 0 : total_cores / num_rows;

    if (cores_per_row <= 1)
    {
        // Batch is as large as (or larger than) the core count: one core per row,
        // strided so every row is still covered when num_rows > total_cores.
#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid = static_cast<std::size_t>(omp_get_thread_num());
            for (std::size_t r = tid; r < num_rows; r += total_cores)
            {
                tokens[r] = *select_next_token(m_result_buffer.m_output_bf16, r + 1, unpadded_cols);
            }
        }
    }
    else
    {
        // Each row owns a contiguous block of `cores_per_row` cores; core `sub`
        // within a row scans vocab slice `[sub*slice, (sub+1)*slice)`, records its
        // slice winner, then a serial fold reduces the per-row slice winners.
        // Slices are scanned in ascending id order with a strict `>` in both the
        // partial scan and the fold, so the lowest token id wins on ties --
        // identical selection to the original argmax.
        const std::size_t slice = ceil_divide(total_vocab, cores_per_row);
        std::vector<float> part_val(
            num_rows * cores_per_row,
            -std::numeric_limits<float>::infinity());
        std::vector<std::size_t> part_id(num_rows * cores_per_row, 0);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
            auto tid = static_cast<std::size_t>(omp_get_thread_num());
            if (tid < num_rows * cores_per_row)
            {
                const std::size_t row  = tid / cores_per_row;
                const std::size_t sub  = tid % cores_per_row;
                const std::size_t g_lo = sub * slice;
                const std::size_t g_hi = std::min(total_vocab, g_lo + slice);
                if (g_lo < g_hi)
                {
                    const auto [val, id] = select_next_token_partial(
                        m_result_buffer.m_output_bf16,
                        row + 1,
                        unpadded_cols,
                        g_lo,
                        g_hi);
                    part_val[tid] = val;
                    part_id[tid]  = id;
                }
            }
        }

        for (std::size_t row = 0; row < num_rows; ++row)
        {
            float best_val      = -std::numeric_limits<float>::infinity();
            std::size_t best_id = 0;
            for (std::size_t sub = 0; sub < cores_per_row; ++sub)
            {
                const std::size_t idx = (row * cores_per_row) + sub;
                if (part_val[idx] > best_val)
                {
                    best_val = part_val[idx];
                    best_id  = part_id[idx];
                }
            }
            tokens[row] = best_id;
        }
    }
    return tokens;
}
auto component::lm_head::forward_next_parallel(
    std::vector<tiled::row_row_major_numa_bf16>& hidden) noexcept -> std::optional<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            // m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
#ifdef NDEBUG
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
#endif
    }
    auto t1 = *select_next_token(
        m_result_buffer.m_output_fp32,
        1,
        m_result_buffer.m_output_fp32[0].cols());

    return t1;
}

auto component::lm_head::forward_next_parallel_padded(
    std::vector<tiled::row_row_major_numa_bf16>& hidden) noexcept -> std::optional<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_numa();
        auto node_id   = tid / m_hw_config.cores_per_numa();

        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_fp32_padded[node_id].view(),
            hidden[0].view(),
            m_weights.m_weight_padded[node_id].view(),
            m_hw_config.cores_per_numa(),
            local_tid);
#ifdef NDEBUG
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
#endif
    }
    auto t1 = *select_next_token(
        m_result_buffer.m_output_fp32,
        1,
        m_result_buffer.m_output_fp32[0].cols());

    return t1;
}

auto component::lm_head::select_next_token(
    tiled::matrix_view<__bf16, row_major, row_major> logits,
    std::size_t row_index,
    std::size_t partition_cols) noexcept -> std::optional<std::size_t>
{
    if (row_index == 0) { return std::nullopt; }

    const std::size_t row   = row_index - 1;
    const std::size_t vocab = partition_cols;

    const auto row_view = logits.ith_row(row);

    std::size_t best_id = 0;
    float best_val      = -std::numeric_limits<float>::infinity();

    for (std::size_t i = 0; i < vocab; ++i)
    {
        const float val = simd::dispatch::default_bf16_ops::scalar_to_float(row_view[i]);
        if (val > best_val)
        {
            best_val = val;
            best_id  = i;
        }
    }

    return best_id;
}
auto component::lm_head::select_next_token(
    std::vector<tiled::matrix<__bf16, row_major, row_major>>& logits,
    std::size_t row_index,
    std::size_t unpadded_cols) noexcept -> std::optional<std::size_t>
{

    const std::size_t row   = row_index - 1;
    const std::size_t vocab = unpadded_cols;

    float best_val      = -std::numeric_limits<float>::infinity();
    std::size_t best_id = 0;

    for (std::size_t n = 0; n < logits.size(); ++n)
    {
        const auto row_view = logits[n].ith_row(row);

        for (std::size_t i = 0; i < vocab; ++i)
        {
            const float val = simd::dispatch::default_bf16_ops::scalar_to_float(row_view[i]);
            if (val > best_val)
            {
                best_val = val;
                best_id  = (unpadded_cols * n) + i;
            }
        }
    }

    return best_id;
}
auto component::lm_head::select_next_token_partial(
    std::vector<tiled::matrix<__bf16, row_major, row_major>>& logits,
    std::size_t row_index,
    std::size_t unpadded_cols,
    std::size_t g_lo,
    std::size_t g_hi) noexcept -> std::pair<float, std::size_t>
{
    const std::size_t row = row_index - 1;

    float best_val      = -std::numeric_limits<float>::infinity();
    std::size_t best_id = 0;

    // Logits are stored as `logits.size()` partitions, each `unpadded_cols` wide;
    // the global column id of element `i` in partition `n` is `unpadded_cols*n + i`.
    // Scan only the slice [g_lo, g_hi), walking partitions in ascending id order
    // and updating on a strict `>` so the lowest id wins on ties -- matching
    // select_next_token.
    for (std::size_t n = 0; n < logits.size(); ++n)
    {
        const std::size_t part_lo = unpadded_cols * n;
        const std::size_t part_hi = part_lo + unpadded_cols;
        const std::size_t lo      = std::max(g_lo, part_lo);
        const std::size_t hi      = std::min(g_hi, part_hi);
        if (lo >= hi) { continue; }

        const auto row_view = logits[n].ith_row(row);
        for (std::size_t g = lo; g < hi; ++g)
        {
            const float val =
                simd::dispatch::default_bf16_ops::scalar_to_float(row_view[g - part_lo]);
            if (val > best_val)
            {
                best_val = val;
                best_id  = g;
            }
        }
    }

    return { best_val, best_id };
}
namespace {

    // Vectorized horizontal argmax over a contiguous fp32 array.
    //
    // Returns { max value, index of its FIRST occurrence }. The tie-breaking
    // (lowest index wins) exactly matches a scalar scan that updates only on a
    // strict `current > best`, so swapping this in does not change which token is
    // selected when logits tie.
    auto argmax_f32(const float* x, std::size_t n) noexcept -> std::pair<float, std::size_t>
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t kWidth = dp::FP32_LANE_WIDTH;

        float best_val = -std::numeric_limits<float>::infinity();

        // Pass 1: plain max reduction, vectorized over full lanes.
        std::size_t i = 0;
        if (n >= kWidth)
        {
            auto vmax = dp::set1(best_val);
            for (; i + kWidth <= n; i += kWidth) { vmax = dp::max(vmax, dp::load(x + i)); }
            best_val = dp::reduce_max(vmax);
        }
        for (; i < n; ++i)
        {
            if (x[i] > best_val) { best_val = x[i]; }
        }

        // Pass 2: first element holding the maximum — the same winner a strict
        // `>` scalar scan would keep.
        for (std::size_t j = 0; j < n; ++j)
        {
            if (x[j] == best_val) { return { best_val, j }; }
        }
        return { best_val, 0 };
    }

} // namespace

auto component::lm_head::select_next_token(
    std::vector<tiled::matrix<float, row_major, row_major>>& logits,
    std::size_t row_index,
    std::size_t unpadded_cols) noexcept -> std::optional<std::size_t>
{

    const std::size_t row   = row_index - 1;
    const std::size_t vocab = unpadded_cols;

    float best_val      = -std::numeric_limits<float>::infinity();
    std::size_t best_id = 0;

    for (std::size_t n = 0; n < logits.size(); ++n)
    {
        const auto row_view   = logits[n].ith_row(row);
        const auto chunk_size = row_view.chunk_size();
        const auto& chunks    = row_view.data();

        for (std::size_t c = 0; c < chunks.size(); ++c)
        {
            const std::size_t base = c * chunk_size;
            if (base >= vocab) { break; }
            const std::size_t count = std::min(chunk_size, vocab - base);

            const auto [val, local_idx] = argmax_f32(chunks[c].data(), count);
            if (val > best_val)
            {
                best_val = val;
                best_id  = (unpadded_cols * n) + base + local_idx;
            }
        }
    }

    return best_id;
}
auto component::lm_head::select_next_token(
    std::vector<tiled::row_row_major_numa_fp32>& logits,
    std::size_t row_index,
    std::size_t unpadded_cols) noexcept -> std::optional<std::size_t>
{

    const std::size_t row   = row_index - 1;
    const std::size_t vocab = unpadded_cols;

    float best_val      = -std::numeric_limits<float>::infinity();
    std::size_t best_id = 0;

    for (std::size_t n = 0; n < logits.size(); ++n)
    {
        const auto row_view   = logits[n].ith_row(row);
        const auto chunk_size = row_view.chunk_size();
        const auto& chunks    = row_view.data();

        for (std::size_t c = 0; c < chunks.size(); ++c)
        {
            const std::size_t base = c * chunk_size;
            if (base >= vocab) { break; }
            const std::size_t count = std::min(chunk_size, vocab - base);

            const auto [val, local_idx] = argmax_f32(chunks[c].data(), count);
            if (val > best_val)
            {
                best_val = val;
                best_id  = (unpadded_cols * n) + base + local_idx;
            }
        }
    }

    return best_id;
}

auto component::lm_head::initialize_buffer_with_bias(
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

auto component::lm_head::p_merge() -> tiled::matrix<__bf16, row_major, row_major>
{
    const std::size_t vec_size = m_result_buffer.m_output_bf16.size();
    const std::size_t mat_col  = m_result_buffer.m_output_bf16[0].cols();
    const std::size_t out_len  = mat_col * vec_size;
    std::vector<__bf16> output(out_len);

    for (std::size_t i = 0; i < vec_size; ++i)
    {
        memcpy(
            output.data() + (i * mat_col),
            m_result_buffer.m_output_bf16[i].data_handle(),
            mat_col * sizeof(__bf16));
    }

    auto out_mat = basic::matrix<__bf16, row_major>::construct_from(output, 1, out_len);
    auto out_tile_mat =
        tiled::matrix<__bf16, row_major, row_major>::construct_from(out_mat.value(), 1, out_len);
    return std::move(*out_tile_mat);
}

auto component::lm_head::p_merge_fp32() -> basic::matrix<float, row_major>
{
    const std::size_t vec_size = m_result_buffer.m_output_fp32.size();
    const std::size_t mat_col  = m_result_buffer.m_output_fp32[0].cols();
    const std::size_t out_len  = mat_col * vec_size;
    std::vector<float> output(out_len);

    for (std::size_t i = 0; i < vec_size; ++i)
    {
        memcpy(
            output.data() + (i * mat_col),
            m_result_buffer.m_output_fp32[i].data_handle(),
            mat_col * sizeof(float));
    }

    auto out_mat = basic::matrix<float, row_major>::construct_from(output, 1, out_len);

    return std::move(*out_mat);
}

auto component::lm_head::p_merge_fp32_rows(std::size_t num_rows) -> basic::matrix<float, row_major>
{
    const std::size_t vec_size = m_result_buffer.m_output_fp32.size();
    const std::size_t mat_col  = m_result_buffer.m_output_fp32[0].cols();
    const std::size_t vocab    = mat_col * vec_size;
    std::vector<float> output(num_rows * vocab);

    // Same global-column convention as select_next_token: the token id of
    // element i in partition n is n * mat_col + i, so concatenating the
    // partitions row-wise reproduces the vocab order the argmax paths report.
    for (std::size_t r = 0; r < num_rows; ++r)
    {
        for (std::size_t n = 0; n < vec_size; ++n)
        {
            const auto row_view = m_result_buffer.m_output_fp32[n].ith_row(r);
            float* dst          = output.data() + (r * vocab) + (n * mat_col);
            for (std::size_t i = 0; i < mat_col; ++i) { dst[i] = row_view[i]; }
        }
    }

    auto out_mat = basic::matrix<float, row_major>::construct_from(output, num_rows, vocab);

    return std::move(*out_mat);
}

auto component::lm_head::p_merge_fp32_into(std::size_t num_rows, std::vector<float>& out) noexcept
    -> std::pair<std::size_t, std::size_t>
{
    const std::size_t vec_size = m_result_buffer.m_output_fp32.size();
    const std::size_t mat_col  = m_result_buffer.m_output_fp32[0].cols();
    const std::size_t vocab    = mat_col * vec_size;

    // Grow-only: callers reuse one buffer across decode steps, so after the
    // first call this never allocates.
    if (out.size() < num_rows * vocab) { out.resize(num_rows * vocab); }

    // Same global-column convention as select_next_token: the token id of
    // element i in partition n is n * mat_col + i, so concatenating the
    // partitions row-wise reproduces the vocab order the argmax paths report.
    for (std::size_t r = 0; r < num_rows; ++r)
    {
        for (std::size_t n = 0; n < vec_size; ++n)
        {
            const auto row_view = m_result_buffer.m_output_fp32[n].ith_row(r);
            float* dst          = out.data() + (r * vocab) + (n * mat_col);
            for (std::size_t i = 0; i < mat_col; ++i) { dst[i] = row_view[i]; }
        }
    }

    return { num_rows, vocab };
}

auto component::lm_head::get_logits(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::size_t tokens_size) noexcept -> basic::matrix<float, row_major>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};
    auto input_x_idx                          = model_planner::get_lm_input_idx(m_hw_config, 0);

    auto x_partition      = model_planner::partition::input_x_parts;
    auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part  = ceil_divide(tokens_size, x_partition);
    auto tokens_in_first_part =
        std::min(tokens_size, core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
    auto tokens_in_last_part = tokens_in_first_part;
    if (x_partition > 1) { tokens_in_last_part = tokens_size - tokens_in_first_part; }

    auto row_to_copy = tokens_in_last_part;
    if (row_to_copy == 0)
    {
        input_x_idx = 0;
        row_to_copy = tokens_in_first_part;
    }

    std::memcpy(
        hidden[input_x_idx].tile(0, 0).ith_row(0).data(),
        hidden[input_x_idx].tile(0, 0).ith_row(row_to_copy - 1).data(),
        hidden[input_x_idx].tile(0, 0).cols() * 2);

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        // auto input_x_idx = model_planner::get_lm_input_idx(m_hw_config, tid);
        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[input_x_idx].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    auto merge_out = p_merge_fp32();

    return merge_out;
}

auto component::lm_head::get_logits_batch(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::size_t tokens_size,
    configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>
{
    std::expected<void, status::error> result = {};

    auto x_partition      = model_planner::partition::input_x_parts;
    auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part  = ceil_divide(tokens_size, x_partition);
    auto tokens_in_first_part =
        std::min(tokens_size, core_x_partition * ceil_divide(tokens_per_part, core_x_partition));

    // Gather each prompt's last real token row into rows 0..n-1 of hidden[0],
    // exactly as forward_parallel_batch does, so GEMM row i holds prompt i.
    std::size_t r = 0;
    for (std::size_t i = 0; i < batch.total_requests(); ++i)
    {
        auto end_index   = batch.prompt_at(i).start_index() + batch.prompt_at(i).input_size() - 1;
        auto input_idx   = end_index < tokens_in_first_part ? 0 : 1;
        auto index_local = end_index;
        if (end_index > tokens_in_first_part) { index_local = end_index - tokens_in_first_part; }

        std::memcpy(
            hidden[0].tile(0, 0).ith_row(r).data(),
            hidden[input_idx].tile(0, 0).ith_row(index_local).data(),
            hidden[input_idx].tile(0, 0).cols() * 2);
        r++;
    }
#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }

    return p_merge_fp32_rows(batch.total_requests());
}

auto component::lm_head::get_next_logits(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::vector<float>& out) noexcept -> std::pair<std::size_t, std::size_t>
{
    std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }

    return p_merge_fp32_into(1, out);
}

auto component::lm_head::get_next_logits_batch(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    configs::batch_config& batch,
    std::vector<float>& out) noexcept -> std::pair<std::size_t, std::size_t>
{
    std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }

    return p_merge_fp32_into(batch.total_requests(), out);
}

auto component::lm_head::forward_parallel(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::size_t tokens_size,
    float repeatition_penalty,
    std::span<size_t> token_ids) noexcept -> std::optional<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};
    auto input_x_idx                          = model_planner::get_lm_input_idx(m_hw_config, 0);

    auto x_partition      = model_planner::partition::input_x_parts;
    auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part  = ceil_divide(tokens_size, x_partition);
    auto tokens_in_first_part =
        std::min(tokens_size, core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
    auto tokens_in_last_part = tokens_in_first_part;
    if (x_partition > 1) { tokens_in_last_part = tokens_size - tokens_in_first_part; }

    auto row_to_copy = tokens_in_last_part;
    if (row_to_copy == 0)
    {
        input_x_idx = 0;
        row_to_copy = tokens_in_first_part;
    }

    std::memcpy(
        hidden[input_x_idx].tile(0, 0).ith_row(0).data(),
        hidden[input_x_idx].tile(0, 0).ith_row(row_to_copy - 1).data(),
        hidden[input_x_idx].tile(0, 0).cols() * 2);

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        // auto input_x_idx = model_planner::get_lm_input_idx(m_hw_config, tid);
        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[input_x_idx].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    apply_repetition_penalty(0, repeatition_penalty, token_ids);
    return select_next_token(
        m_result_buffer.m_output_bf16,
        1,
        m_result_buffer.m_output_bf16[0].cols());
}

auto component::lm_head::forward_next_parallel(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    float repeatition_penalty,
    std::span<size_t> token_ids) noexcept -> std::optional<std::size_t>
{
    const std::size_t total_cores = model_planner::max_threads;

    std::expected<void, status::error> result = {};

#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        // auto input_x_idx = model_planner::get_lm_input_idx(m_hw_config, tid);
        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    apply_repetition_penalty(0, repeatition_penalty, token_ids);
    return select_next_token(
        m_result_buffer.m_output_bf16,
        1,
        m_result_buffer.m_output_bf16[0].cols());
}

auto component::lm_head::apply_repetition_penalty(
    std::size_t row,
    float repeatition_penalty,
    std::span<const std::size_t> token_ids) noexcept -> void
{
    auto& logits                = m_result_buffer.m_output_bf16;
    const std::size_t part_cols = logits[0].cols();

    // One row view per partition up front; ith_row rebuilds its span list on
    // every call, so per-token lookups would allocate along the whole history.
    using row_view_t = decltype(logits[0].ith_row(0));
    std::vector<row_view_t> rows;
    rows.reserve(logits.size());
    for (auto& part : logits) { rows.emplace_back(part.ith_row(row)); }

    // Penalize each token id once no matter how often it appears in the
    // history; re-applying on every occurrence would compound the penalty.
    std::unordered_set<std::size_t> seen;
    seen.reserve(token_ids.size());
    for (const auto token_id : token_ids)
    {
        if (!seen.insert(token_id).second) { continue; }
        const std::size_t part  = token_id / part_cols;
        const std::size_t local = token_id % part_cols;
        if (part >= rows.size()) { continue; }

        const float val = simd::dispatch::default_bf16_ops::scalar_to_float(rows[part][local]);
        const float penalized = val < 0.0F ? val * repeatition_penalty : val / repeatition_penalty;
        rows[part][local]     = simd::dispatch::default_bf16_ops::scalar_to_bf16(penalized);
    }
}

auto component::lm_head::forward_parallel_batch(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    std::size_t tokens_size,
    configs::batch_config& batch,
    float repeatition_penalty,
    std::span<const std::span<const std::size_t>> token_ids) noexcept -> std::vector<std::size_t>
{
    std::expected<void, status::error> result = {};

    auto x_partition      = model_planner::partition::input_x_parts;
    auto core_x_partition = model_planner::partition::core_tiling::sz_x_row_M;
    auto tokens_per_part  = ceil_divide(tokens_size, x_partition);
    auto tokens_in_first_part =
        std::min(tokens_size, core_x_partition * ceil_divide(tokens_per_part, core_x_partition));

    std::size_t r = 0;
    for (std::size_t i = 0; i < batch.total_requests(); ++i)
    {
        auto end_index   = batch.prompt_at(i).start_index() + batch.prompt_at(i).input_size() - 1;
        auto input_idx   = end_index < tokens_in_first_part ? 0 : 1;
        auto index_local = end_index;
        if (end_index > tokens_in_first_part) { index_local = end_index - tokens_in_first_part; }

        std::memcpy(
            hidden[0].tile(0, 0).ith_row(r).data(),
            hidden[input_idx].tile(0, 0).ith_row(index_local).data(),
            hidden[input_idx].tile(0, 0).cols() * 2);
        r++;
    }
#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }
    std::vector<std::size_t> tokens;
    tokens.reserve(batch.total_requests());
    for (std::size_t i = 0; i < batch.total_requests(); ++i)
    {
        if (i < token_ids.size())
        {
            apply_repetition_penalty(i, repeatition_penalty, token_ids[i]);
        }
        auto t = *select_next_token(
            m_result_buffer.m_output_bf16,
            i + 1,
            m_result_buffer.m_output_bf16[0].cols());
        tokens.emplace_back(t);
    }
    return tokens;
}

auto component::lm_head::forward_next_parallel_batch(
    std::vector<tiled::row_row_major_numa_bf16>& hidden,
    configs::batch_config& batch,
    float repeatition_penalty,
    std::span<const std::span<const std::size_t>> token_ids) noexcept -> std::vector<std::size_t>
{
    std::expected<void, status::error> result = {};
#pragma omp parallel num_threads(model_planner::max_threads)
    {
        auto tid       = static_cast<std::size_t>(omp_get_thread_num());
        auto local_tid = tid % m_hw_config.cores_per_socket();

        auto lm_w1_idx   = model_planner::get_lm_w1_idx(m_hw_config, tid);
        auto logit_idx   = model_planner::get_logit_idx(m_hw_config, tid);
        auto total_cores = m_hw_config.cores_per_socket();
        auto logit_state = kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
            m_result_buffer.m_output_bf16[logit_idx].view(),
            m_result_buffer.m_output_fp32[logit_idx].view(),
            hidden[0].view(),
            m_weights.m_weight[lm_w1_idx].view(),
            total_cores,
            local_tid);
        if (auto err = status::check_error(logit_state)) { result = err->propagate(); }
    }

    const std::size_t num_rows = batch.total_requests();
    for (std::size_t r = 0; r < num_rows && r < token_ids.size(); ++r)
    {
        apply_repetition_penalty(r, repeatition_penalty, token_ids[r]);
    }
    return select_next_tokens_batch(num_rows);
}