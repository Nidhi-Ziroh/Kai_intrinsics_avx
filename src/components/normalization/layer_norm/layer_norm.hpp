#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/hardware_config.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <utility>
#include <vector>

namespace component {
    class layer_norm
    {
    public:
        using value_type         = __bf16;
        using matrix_type_input  = tiled::row_row_major_numa_bf16;
        using matrix_type_output = tiled::row_row_major_numa_bf16;

        static auto construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::layernorm_buffer> buffer,
            std::vector<value_type> gamma_array,
            std::vector<value_type> beta_array) noexcept -> layer_norm
        {
            return layer_norm{ model_config.clone(),
                               std::move(buffer),
                               std::move(gamma_array),
                               std::move(beta_array) };
        }

        auto forward(
            tiled::matrix_view<value_type, row_major, row_major> x_output,
            tiled::matrix_view<value_type, row_major, row_major> x_input,
            std::size_t rows_to_process) const noexcept -> void;

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> void;

        auto forward_next(
            tiled::matrix_view<value_type, row_major, row_major> x_output,
            tiled::matrix_view<value_type, row_major, row_major> x_input) const noexcept -> void;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto err = status::check_error(m_buffer->resize_for_next_token_generation()))
            {
                return err->propagate();
            }
            return {};
        }

        auto reset() -> std::expected<void, status::error> { return {}; }

    private:
        explicit layer_norm(
            configs::model_config model_config,
            std::shared_ptr<buffer::layernorm_buffer> buffer,
            std::vector<value_type> gamma_array,
            std::vector<value_type> beta_array) noexcept
            : m_config{ std::move(model_config) },
              m_gamma_array{ std::move(gamma_array) },
              m_beta_array{ std::move(beta_array) },
              m_buffer{ std::move(buffer) },
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        configs::model_config m_config;
        std::vector<value_type> m_gamma_array;
        std::vector<value_type> m_beta_array;
        std::shared_ptr<buffer::layernorm_buffer> m_buffer;
        configs::hardware_config m_hw_config;
    };
} // namespace component