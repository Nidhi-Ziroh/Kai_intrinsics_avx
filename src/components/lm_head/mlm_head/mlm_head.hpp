#pragma once

#include "components/config/batch.hpp"
#include "components/lm_head/mlm_head/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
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
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace component {

    class mlm_head
    {
    public:
        using bf16_t       = __bf16;
        using tiled_view_t = tiled::matrix_view<bf16_t, row_major, row_major>;

        static auto construct(
            weights::mlm_head_weights weights,
            buffer::lm_head_buffer result_buffer,
            configs::hardware_config hw_config) noexcept -> std::expected<mlm_head, status::error>;

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            const std::vector<std::size_t>& mask_positions,
            configs::batch_config& batch) noexcept -> std::optional<std::vector<std::size_t>>;

        auto get_logits(
            std::vector<tiled::row_row_major_numa_bf16>& hidden,
            const std::vector<std::size_t>& mask_positions,
            configs::batch_config& batch) noexcept -> basic::matrix<float, row_major>;

    private:
        explicit mlm_head(
            weights::mlm_head_weights weights,
            buffer::lm_head_buffer result_buffer,
            const configs::hardware_config& hw_config) noexcept
            : m_weights(std::move(weights)),
              m_result_buffer(std::move(result_buffer)),
              m_hw_config(hw_config.clone())
        {
        }

        auto p_merge() -> tiled::matrix<__bf16, row_major, row_major>;

        auto p_merge_fp32() -> basic::matrix<float, row_major>;

        auto select_next_token(
            tiled::matrix_view<__bf16, row_major, row_major> logits,
            std::size_t seq_len) const noexcept -> std::optional<std::size_t>;

        weights::mlm_head_weights m_weights;

        buffer::lm_head_buffer m_result_buffer;

        configs::hardware_config m_hw_config;
    };
} // namespace component
