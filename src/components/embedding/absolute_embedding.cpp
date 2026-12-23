#include "absolute_embedding.hpp"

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

    auto absolute::construct(matrix_type embeddings) noexcept
        -> std::expected<absolute, error_type>
    {
        if (embeddings.rows() == 0 || embeddings.cols() == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "embeddings dimensions cannot be 0");
        }
        return absolute{ std::move(embeddings) };
    }

    auto absolute::construct(const basic::matrix<__bf16, row_major>& embeddings) noexcept
        -> std::expected<absolute, error_type>
    {
        auto numa_tiled_embedding =
            matrix_type::construct_from(embeddings, embeddings.rows(), embeddings.cols());
        if (!numa_tiled_embedding) { return numa_tiled_embedding.error().propagate(); }

        if (embeddings.rows() == 0 || embeddings.cols() == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "embeddings dimensions cannot be 0");
        }
        return absolute{ std::move(*numa_tiled_embedding) };
    }

    auto absolute::forward(matrix_type& token_embeddings) noexcept
        -> std::expected<void, error_type>
    {
        kernel::accumulate_parallel(token_embeddings.data(), m_embeddings.data());

        return {};
    }

    auto absolute::forward(std::vector<matrix_type>& input, configs::batch_config& batch) noexcept
        -> std::expected<void, error_type>
    {
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(batch.prompt_at(0).input_size(), x_partition);
        auto tokens_at_first_part = std::min(
            batch.prompt_at(0).input_size(),
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1)
        {
            tokens_at_last_part = batch.prompt_at(0).input_size() - tokens_at_first_part;
        }

#pragma omp parallel for schedule(static)
        for (std::size_t p = 0; p < x_partition; ++p)
        {
            auto max_tokens =
                (p == x_partition - 1) ? tokens_at_last_part : tokens_at_first_part;
            auto offset = p * tokens_at_first_part;

            for (std::size_t i = 0; i < max_tokens; ++i)
            {
                const auto row = offset + i;

                auto dest = input[p].ith_row(i).chunk(0);
                auto src  = m_embeddings.ith_row(row).chunk(0);

                kernel::accumulate_parallel(dest, src);
            }
        }

        return {};
    }

    auto absolute::forward_next(matrix_type& token_embeddings, const std::size_t seq_len) noexcept
        -> std::expected<void, error_type>
    {
        kernel::accumulate_parallel(
            token_embeddings.ith_row(0).chunk(0),
            m_embeddings.ith_row(seq_len).chunk(0));

        return {};
    }

} // namespace component
