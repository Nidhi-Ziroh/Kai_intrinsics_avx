#include "segment_embedding.hpp"

#include "components/config/batch.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

namespace component {
    auto segment::construct(matrix_type embeddings) noexcept -> std::expected<segment, error_type>
    {
        if (embeddings.cols() == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "segment embedding dimension cannot be 0");
        }

        if (embeddings.rows() != 2)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "segment embedding rows must be 2");
        }

        return segment{ std::move(embeddings) };
    }

    auto segment::get_embedding(const std::size_t id) const noexcept
        -> std::expected<matrix_type, error_type>
    {
        if (id > 1)
        {
            return error_type::construct(
                status::error_code::index_out_of_bound,
                "segment id must be 0 or 1");
        }

        const std::size_t embedding_dim = m_embeddings.cols();

        auto maybe_out = matrix_type::construct(1, embedding_dim, embedding_dim, embedding_dim);

        if (!maybe_out.has_value()) { return maybe_out.error().propagate(); }

        auto out = std::move(*maybe_out);

        auto src  = m_embeddings.ith_row(id).chunk(0);
        auto dest = out.ith_row(0).chunk(0);

        std::ranges::copy(src, dest.begin());

        return out;
    }

    auto segment::forward(
        std::vector<matrix_type>& input,
        configs::batch_config& batch,
        const std::size_t split_index) noexcept -> std::expected<void, error_type>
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
            auto offset = p * tokens_at_first_part; // global row offset for this partition

            for (std::size_t i = 0; i < max_tokens; ++i)
            {
                const auto global_row = offset + i;
                // split_index is a global index, compare against global_row
                const auto seg_idx = (global_row < split_index) ? 0 : 1;

                auto dest = input[p].ith_row(i).chunk(0);
                auto src  = m_embeddings.ith_row(seg_idx).chunk(0);

                kernel::accumulate_parallel(dest, src);
            }
        }
        return {};
    }
} // namespace component
