#pragma once

#include "components/classification_head/weights.hpp"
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

namespace component {

    class classification_head
    {
    public:
        using bf16_t = __bf16;

        using tiled_view_t = tiled::matrix_view<bf16_t, row_major, row_major>;

        struct classification_result
        {
            std::size_t class_id;
            float confidence;
        };

        static auto construct(
            weights::classification_head_weights weights,
            buffer::lm_head_buffer result_buffer,
            std::optional<std::span<__bf16>> bias = std::nullopt) noexcept
            -> std::expected<classification_head, status::error>;

        auto forward_parallel(tiled::row_row_major_numa_bf16& hidden) noexcept
            -> std::optional<classification_result>;

        auto get_logits(tiled::row_row_major_numa_bf16& hidden) noexcept
            -> basic::matrix<float, row_major>;

    private:
        explicit classification_head(
            weights::classification_head_weights weights,
            buffer::lm_head_buffer result_buffer) noexcept
            : m_weights(std::move(weights)),
              m_result_buffer(std::move(result_buffer)),
              m_hw_config(configs::hardware_config::construct())
        {
        }

        static auto initialize_buffer_with_bias(
            tiled::matrix_view<__bf16, row_major, row_major> mat,
            std::span<const __bf16> bias) noexcept -> void;

        auto select_class(
            tiled::matrix_view<__bf16, row_major, row_major> logits,
            std::size_t seq_len) noexcept -> std::optional<classification_result>;

        auto p_merge() -> tiled::matrix<__bf16, row_major, row_major>;

        auto p_merge_fp32() -> basic::matrix<float, row_major>;

        weights::classification_head_weights m_weights;

        buffer::lm_head_buffer m_result_buffer;

        configs::hardware_config m_hw_config;
    };

}