#pragma once

#include "components/config/model_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"
#include "weights.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <omp.h>
#include <utility>
#include <vector>

namespace component {
    class linear
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        static auto construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::linear_buffer> buffer,
            std::unique_ptr<weights::linear_weights>& weights)
        {
            return linear(model_config.clone(), std::move(buffer), std::move(weights));
        }

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

    private:
        explicit linear(
            configs::model_config model_config,
            std::shared_ptr<buffer::linear_buffer> buffer,
            std::unique_ptr<weights::linear_weights> weights)
            : m_config{ std::move(model_config) },
              m_buffer{ std::move(buffer) },
              m_weights{ std::move(weights) },
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        configs::model_config m_config;
        std::shared_ptr<buffer::linear_buffer> m_buffer;
        std::unique_ptr<weights::linear_weights> m_weights;
        configs::hardware_config m_hw_config;
    };
} // namespace component
