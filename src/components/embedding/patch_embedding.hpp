#pragma once

#include "core/error/error.hpp"
#include "core/kernel/cnn_parallel.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <utility>
#include <vector>

namespace component {
    class patch_embed
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;
        using error_type  = status::error;

        static auto construct(matrix_type weights, std::vector<value_type> bias) noexcept
            -> std::expected<patch_embed, error_type>
        {
            return patch_embed{ std::move(weights), std::move(bias) };
        }

        auto apply(matrix_type& output, matrix_type& image) noexcept
            -> std::expected<void, error_type>;

    private:
        patch_embed(matrix_type weights, std::vector<value_type> bias) noexcept
            : m_weights(std::move(weights)), m_bias(std::move(bias))
        {
        }

        matrix_type m_weights;
        std::vector<value_type> m_bias;
    };

} // namespace component