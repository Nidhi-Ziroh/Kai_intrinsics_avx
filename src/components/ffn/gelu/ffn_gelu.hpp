#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <omp.h>
#include <span>
#include <utility>
#include <vector>

namespace component {
    class ffn_gelu
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        static auto construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::ffn_buffer> buffer,
            std::unique_ptr<weights::ffn_gelu_weights>& weights)
        {
            return ffn_gelu(model_config.clone(), std::move(buffer), std::move(weights));
        }

        /**
         * @brief Parallel forward pass
         *
         * Multi-threaded FFN computation:
         *
         * o1 = GELU(XW1 + bias)
         * output = o1W2 + bias
         *
         * Tile based compute
         * NUMA aware partitioning
         * Fused bias + GELU
         * Fused bias convert to bf16
         *
         * @param output_x Output matrix vector
         * @param input_x Input matrix vector
         * @param rows_to_process Rows to process
         *
         * @return status
         */

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> std::expected<void, status::error>;

        /**
         * @brief Parallel forward pass for next token
         *
         * Uses GEMV kernels for single token inference.
         *
         * o1 = GELU(xW1 + bias)
         * output = o1W2 + bias
         *
         * @param output_x Output matrix vector
         * @param input_x Input matrix vector
         *
         * @return status
         */
        auto forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

    private:
        explicit ffn_gelu(
            configs::model_config model_config,
            std::shared_ptr<buffer::ffn_buffer> buffer,
            std::unique_ptr<weights::ffn_gelu_weights> weights)
            : m_config(std::move(model_config)),
              m_buffer(std::move(buffer)),
              m_weights(std::move(weights)),
              m_hw_config(configs::hardware_config::construct())
        {
        }
        static auto p_merge_output_next(
            std::vector<tiled::matrix<value_type, row_major, row_major>>& input_vec,
            std::vector<tiled::matrix<value_type, row_major, row_major>>& output_x,
            std::size_t rows_to_process) -> void;

        static auto p_merge_output(
            std::vector<tiled::row_row_major_numa_bf16>& input_vec,
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::size_t rows_to_process) -> void;

        configs::model_config m_config;
        std::shared_ptr<buffer::ffn_buffer> m_buffer;
        std::unique_ptr<weights::ffn_gelu_weights> m_weights;
        configs::hardware_config m_hw_config;
    };

} // namespace component
