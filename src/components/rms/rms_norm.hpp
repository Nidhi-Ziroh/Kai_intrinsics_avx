#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/bitmask.hpp"
#include "optimizer/hardware_config.hpp"

#include <expected>
#include <utility>
#include <vector>

namespace component {
    /**
     * @brief Root Mean Square Layer Normalization (RMSNorm).
     *
     * Normalizes each input vector by dividing by its root mean square, then
     * applies a learned per-element scale (gamma). Compared to LayerNorm,
     * RMSNorm omits the mean-centering step, reducing compute while retaining
     * training stability.
     *
     * Operates on bfloat16 tiled NUMA-aware matrices. Two execution paths are
     * provided:
     *  - @ref forward_parallel — full-batch prefill, one output tile per sequence.
     *  - @ref forward_next_parallel — single-token decode via matrix views.
     */
    class rms_norm
    {
    public:
        using value_type        = __bf16;                         ///< Element type (bfloat16).
        using matrix_type_input = tiled::row_row_major_numa_bf16; ///< Expected input matrix layout.
        using matrix_type_output =
            tiled::row_row_major_numa_bf16; ///< Produced output matrix layout.

        /**
         * @brief Factory: construct an rms_norm from a model config and gamma weights.
         *
         * @param model_config  Model hyperparameters (hidden dimension, etc.).
         * @param gamma_array   Learned scale weights, one per hidden dimension.
         * @return              A fully initialised rms_norm instance.
         */
        static auto construct(
            const configs::model_config& model_config,
            std::vector<value_type> gamma_array) noexcept -> rms_norm
        {
            return rms_norm{ model_config.clone(), std::move(gamma_array) };
        }

        /**
         * @brief Prefill forward pass — normalises a full batch in parallel.
         *
         * Iterates over every sequence in @p batch, reads the corresponding
         * tile from @p input_x, applies RMSNorm with the stored gamma, and
         * writes the result into the matching tile of @p output_x.
         *
         * @param output_x  Destination tiles, one per sequence in the batch.
         * @param input_x   Source tiles, one per sequence in the batch.
         * @param batch     Batch metadata (sequence lengths, offsets, etc.).
         */
        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> void;

        auto forward_parallel_batch(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            const utils::bitmask& mask) noexcept -> void;

        /**
         * @brief Decode forward pass — normalises a single next-token vector.
         *
         * Lightweight path for autoregressive generation: accepts lightweight
         * matrix views instead of owning containers, avoiding allocation on
         * the hot path.
         *
         * @param x_output  View over the destination row-major matrix.
         * @param x_input   View over the source row-major matrix.
         */
        auto forward_next_parallel(
            tiled::matrix_view<value_type, row_major, row_major> x_output,
            tiled::matrix_view<value_type, row_major, row_major> x_input) const noexcept -> void;

        auto forward_next_batch(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> void;

    private:
        explicit rms_norm(
            configs::model_config model_config,
            std::vector<value_type> gamma_array) noexcept
            : m_config{ std::move(model_config) },
              m_gamma_array{ std::move(gamma_array) },
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        configs::model_config m_config;        ///< Model hyperparameters (hidden dim, etc.).
        std::vector<value_type> m_gamma_array; ///< Learned scale weights (one per hidden dim).
        configs::hardware_config m_hw_config;  ///< Hardware topology for NUMA-aware dispatch.
    };
} // namespace component
