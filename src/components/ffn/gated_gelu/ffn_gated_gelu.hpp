#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "optimizer/hardware_config.hpp"

#include <cstring>
#include <expected>
#include <memory>
#include <omp.h>
#include <utility>
#include <vector>

namespace component {
    class ffn_gated_gelu
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        static auto construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::ffn_buffer> buffer,
            std::unique_ptr<weights::ffn_weights>& weights)
        {
            return ffn_gated_gelu(model_config.clone(), std::move(buffer), std::move(weights));
        }

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> std::expected<void, status::error>;

        auto forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto forward_next_parallel_optimized(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto forward_next_parallel_single_region(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

    private:
        explicit ffn_gated_gelu(
            configs::model_config model_config,
            std::shared_ptr<buffer::ffn_buffer> buffer,
            std::unique_ptr<weights::ffn_weights> weights)
            : m_config{ std::move(model_config) },
              m_buffer{ std::move(buffer) },
              m_weights{ std::move(weights) },
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        static auto p_merge_output_next(
            std::vector<tiled::row_row_major_numa_bf16>& input_vec,
            std::vector<tiled::row_row_major_numa_bf16>& output_x) -> void;

        static auto p_merge_output(
            std::vector<tiled::row_row_major_numa_bf16>& input_vec,
            std::vector<tiled::row_row_major_numa_bf16>& output_x) -> void;

        configs::model_config m_config;
        std::shared_ptr<buffer::ffn_buffer> m_buffer;
        std::unique_ptr<weights::ffn_weights> m_weights;
        configs::hardware_config m_hw_config;
    };
} // namespace component
