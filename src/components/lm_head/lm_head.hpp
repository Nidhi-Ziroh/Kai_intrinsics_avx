#pragma once

#include "components/config/batch.hpp"
#include "components/lm_head/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "optimizer/hardware_config.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace component {
    class lm_head
    {
    public:
        using bf16_t = __bf16;

        using tiled_view_t = tiled::matrix_view<bf16_t, row_major, row_major>;

        static auto construct(
            weights::lm_head_weights weights,
            buffer::lm_head_buffer result_buffer,
            std::optional<std::span<__bf16>> bias = std::nullopt) noexcept
            -> std::expected<lm_head, status::error>;

        auto forward(tiled_view_t hidden, std::size_t seq_len) noexcept
            -> std::optional<std::size_t>;
        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::size_t tokens_size) noexcept -> std::optional<std::size_t>;
        auto forward_next_parallel(std::vector<tiled::row_row_major_numa_bf16>& hidden) noexcept
            -> std::optional<std::size_t>;
        auto forward_next(tiled_view_t hidden) noexcept -> std::optional<std::size_t>;
        auto get_logits(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::size_t tokens_size) noexcept -> basic::matrix<float, row_major>;

        // Batched counterpart of get_logits: gathers each prompt's last real
        // token row exactly as forward_parallel_batch does, runs the lm_head
        // GEMM once and returns the merged fp32 logits, one row per prompt in
        // batch order.
        auto get_logits_batch(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::size_t tokens_size,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

        // Decode-step counterpart of forward_next_parallel: same GEMV over the
        // single generated row, but writes its merged fp32 logits into @p out
        // instead of taking the argmax. @p out is grow-only, so a caller reusing
        // one buffer pays no allocation after the first decode step.
        // @return {rows, cols} written into @p out.
        auto get_next_logits(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::vector<float>& out) noexcept -> std::pair<std::size_t, std::size_t>;

        // Batched decode counterpart of forward_next_parallel_batch: same GEMM
        // over the per-request rows, writing the merged fp32 logits (one row per
        // request, batch order) into @p out. @return {rows, cols}.
        auto get_next_logits_batch(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            configs::batch_config& batch,
            std::vector<float>& out) noexcept -> std::pair<std::size_t, std::size_t>;

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::size_t tokens_size,
            float repeatition_penalty,
            std::span<size_t> token_ids) noexcept -> std::optional<std::size_t>;

        auto forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            float repeatition_penalty,
            std::span<size_t> token_ids) noexcept -> std::optional<std::size_t>;
        auto
        forward_next_parallel_padded(std::vector<tiled::row_row_major_numa_bf16>& hidden) noexcept
            -> std::optional<std::size_t>;

        auto forward_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::size_t tokens_size,
            configs::batch_config& batch) noexcept -> std::vector<std::size_t>;

        auto forward_next_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            configs::batch_config& batch) noexcept -> std::vector<std::size_t>;

        auto forward_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            std::size_t tokens_size,
            configs::batch_config& batch,
            float repeatition_penalty,
            std::span<const std::span<const std::size_t>> token_ids) noexcept
            -> std::vector<std::size_t>;

        auto forward_next_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            configs::batch_config& batch,
            float repeatition_penalty,
            std::span<const std::span<const std::size_t>> token_ids) noexcept
            -> std::vector<std::size_t>;

        auto select_next_token(
            std::vector<tiled::row_row_major_numa_fp32>& logits,
            std::size_t row_index,
            std::size_t unpadded_cols) noexcept -> std::optional<std::size_t>;

    private:
        explicit lm_head(
            weights::lm_head_weights weights,
            buffer::lm_head_buffer result_buffer) noexcept
            : m_weights(std::move(weights)),
              m_result_buffer(std::move(result_buffer)),
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        static auto initialize_buffer_with_bias(
            tiled::matrix_view<__bf16, row_major, row_major> mat,
            std::span<const __bf16> bias) noexcept -> void;

        auto select_next_token(
            tiled::matrix_view<__bf16, row_major, row_major> logits,
            std::size_t row_index,
            std::size_t partition_cols) noexcept -> std::optional<std::size_t>;
        auto select_next_token(
            std::vector<tiled::matrix<__bf16, row_major, row_major>>& logits,
            std::size_t row_index,
            std::size_t unpadded_cols) noexcept -> std::optional<std::size_t>;
        auto select_next_token(
            std::vector<tiled::matrix<float, row_major, row_major>>& logits,
            std::size_t row_index,
            std::size_t unpadded_cols) noexcept -> std::optional<std::size_t>;

        // Partial argmax over a single row, restricted to the global vocab column
        // range [g_lo, g_hi). Returns { best value, global token id }. Used to
        // split one row's argmax across several cores; folding the slice winners
        // in ascending order reproduces select_next_token's lowest-id-wins tie
        // break exactly.
        auto select_next_token_partial(
            std::vector<tiled::matrix<__bf16, row_major, row_major>>& logits,
            std::size_t row_index,
            std::size_t unpadded_cols,
            std::size_t g_lo,
            std::size_t g_hi) noexcept -> std::pair<float, std::size_t>;

        auto apply_repetition_penalty(
            std::size_t row,
            float repeatition_penalty,
            std::span<const std::size_t> token_ids) noexcept -> void;

        auto select_next_tokens_batch(std::size_t num_rows) noexcept -> std::vector<std::size_t>;

        auto p_merge() -> tiled::matrix<__bf16, row_major, row_major>;
        auto p_merge_fp32() -> basic::matrix<float, row_major>;
        auto p_merge_fp32_rows(std::size_t num_rows) -> basic::matrix<float, row_major>;

        // Allocation-free variant of p_merge_fp32_rows: merges into @p out,
        // growing it only past its high-water mark. Returns {num_rows, vocab}.
        auto p_merge_fp32_into(std::size_t num_rows, std::vector<float>& out) noexcept
            -> std::pair<std::size_t, std::size_t>;

        weights::lm_head_weights m_weights;
        buffer::lm_head_buffer m_result_buffer;
        configs::hardware_config m_hw_config;
    };
}