#pragma once

#include "components/config/batch.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

namespace component {
    class absolute
    {
    public:
        using matrix_type = tiled::row_row_major_numa_bf16;
        using error_type  = status::error;

        static auto construct(matrix_type embeddings) noexcept
            -> std::expected<absolute, error_type>;

        static auto construct(const basic::matrix<__bf16, row_major>& embeddings) noexcept
            -> std::expected<absolute, error_type>;

        auto forward(matrix_type& token_embeddings) noexcept -> std::expected<void, error_type>;

        /**
         * @brief In-place element-wise addition of embeddings to input (partitioned & parallel).
         *
         * @param input Input matrix partitions (modified in-place).
         * @param batch Batch configuration (provides input size).
         * @return std::expected<void, error_type>
         */
        auto forward(std::vector<matrix_type>& input, configs::batch_config& batch) noexcept
            -> std::expected<void, error_type>;

        auto forward_next(matrix_type& token_embeddings, const std::size_t seq_len) noexcept
            -> std::expected<void, error_type>;

    private:
        explicit absolute(matrix_type embeddings) noexcept
            : m_embeddings(std::move(embeddings))
        {
        }

        matrix_type m_embeddings;
    };
} // namespace component
