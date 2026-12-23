#pragma once
#include "core/kernel/normalization.hpp"
#include "vector"
#include <cstddef>
#include <span>

/**
 * @brief Per-head RMSNorm applied to Q/K between the projection and RoPE.
 *
 * Qwen3-style architectures normalise each attention head's dk-wide row with its
 * own learned gamma before rotating it. Only the qwen3 GQA kernels call this.
 */
inline void apply_qk_norm(
    size_t rows,
    size_t cols,
    __bf16* tile_ptr,
    std::span<const __bf16> norm,
    float rms_norm_eps)
{
    const float inv_dim = 1.0F / static_cast<float>(cols);
    for (size_t row = 0; row < rows; ++row)
    {
        __bf16* row_ptr = tile_ptr + (row * cols);
        const std::span<__bf16> row_span(row_ptr, cols);
        kernel::rms_norm_bf16(row_span, norm, rms_norm_eps, inv_dim);
    }
}

inline void apply_qk_norm(
    size_t rows,
    size_t cols,
    __bf16* tile_ptr,
    const std::vector<__bf16>& norm,
    float rms_norm_eps)
{
    apply_qk_norm(rows, cols, tile_ptr, std::span<const __bf16>{ norm }, rms_norm_eps);
}

/** Single-row variant used by the qwen3 per-request decode finalizers. */
inline void
apply_qk_norm_row(std::span<__bf16> row, const std::vector<__bf16>& norm, float rms_norm_eps)
{
    kernel::rms_norm_bf16(row, norm, rms_norm_eps, 1.0F / static_cast<float>(row.size()));
}