#include "token_embedding.hpp"

#include "components/config/batch.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/bitmask.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"
#include <algorithm>
#include <cmath>

#include <cstddef>
#include <cstring>
#include <expected>
#include <utility>
#include <vector>

namespace component {
    auto token_embed::construct(matrix_type embed) noexcept
        -> std::expected<token_embed, error_type>
    {
        if (embed.rows() == 0 || embed.cols() == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "embeddings cannot be empty!");
        }
        return token_embed{ std::move(embed) };
    }

    auto token_embed::construct(basic::matrix<embedding_type, row_major> embed) noexcept
        -> std::expected<token_embed, error_type>
    {
        auto numa_tiled_embedding =
            matrix_type::construct_from(embed, embed.rows(), embed.cols());
        if (!numa_tiled_embedding) { return numa_tiled_embedding.error().propagate(); }

        if (embed.rows() == 0 || embed.cols() == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "embeddings cannot be empty!");
        }
        return token_embed{ std::move(*numa_tiled_embedding) };
    }

    auto token_embed::apply(const std::vector<std::size_t>& tokens, matrix_type& output) const
        -> std::expected<void, error_type>
    {
        const auto tokens_size = tokens.size();
        const auto embed_rows  = m_embed.rows();
        const auto embed_cols  = m_embed.cols();

        if (tokens_size == 0 || embed_cols == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "zero dimension in input!");
        }

        if (output.rows() < tokens.size())
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "Output Matrix is Small");
        }

        for (std::size_t i = 0; i < tokens_size; ++i)
        {
            const auto token_id = tokens[i];
            if (token_id >= embed_rows)
            {
                return error_type::construct(
                    status::error_code::index_out_of_bound,
                    "token id out of vocabulary range");
            }
            auto src  = m_embed.ith_row(token_id).chunk(0);
            auto dest = output.ith_row(i).chunk(0);

            std::memcpy(dest.data(), src.data(), dest.size() * sizeof(embedding_type));
        }
        return {};
    }

    auto
    token_embed::apply(const std::vector<std::size_t>& tokens, std::vector<matrix_type>& output)
        const -> std::expected<void, error_type>
    {
        const auto tokens_size = tokens.size();
        const auto embed_rows  = m_embed.rows();
        const auto embed_cols  = m_embed.cols();

        for (std::size_t token : tokens)
        {
            if (token >= embed_rows)
            {
                return error_type::construct(
                    status::error_code::index_out_of_bound,
                    "token id out of vocabulary range");
            }
        }

#pragma warning("TODO: Implement where X partitions are greater than 2")
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(tokens_size, x_partition);
        auto tokens_at_first_part = std::min(
            tokens_size,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1) { tokens_at_last_part = tokens_size - tokens_at_first_part; }

#pragma omp parallel for num_threads(model_planner::max_threads) schedule(static)
        for (std::size_t p = 0; p < x_partition; ++p)
        {
            auto max_tokens =
                (p == x_partition - 1) ? tokens_at_last_part : tokens_at_first_part;
            auto token_offset = p * tokens_at_first_part;

            for (std::size_t i = 0; i < max_tokens; ++i)
            {
                const auto token_id = tokens[token_offset + i];

                auto src  = m_embed.ith_row(token_id).chunk(0);
                auto dest = output[p].ith_row(i).chunk(0);

                std::memcpy(dest.data(), src.data(), dest.size() * sizeof(embedding_type));
            }
        }

        return {};
    }

    auto token_embed::apply(
        const std::vector<std::size_t>& tokens,
        const utils::bitmask& mask,
        std::vector<matrix_type>& output) const -> std::expected<void, error_type>
    {
        const auto tokens_size = tokens.size();
        const auto embed_rows  = m_embed.rows();
        const auto embed_cols  = m_embed.cols();

        for (std::size_t token : tokens)
        {
            if (token >= embed_rows)
            {
                return error_type::construct(
                    status::error_code::index_out_of_bound,
                    "token id out of vocabulary range");
            }
        }

#pragma warning("TODO: Implement where X partitions are greater than 2")
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(tokens_size, x_partition);
        auto tokens_at_first_part = std::min(
            tokens_size,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1) { tokens_at_last_part = tokens_size - tokens_at_first_part; }

#pragma omp parallel for num_threads(model_planner::max_threads) schedule(static)
        for (std::size_t p = 0; p < x_partition; ++p)
        {
            auto max_tokens =
                (p == x_partition - 1) ? tokens_at_last_part : tokens_at_first_part;
            auto token_offset = p * tokens_at_first_part;

            for (std::size_t i = 0; i < max_tokens; ++i)
            {
                if (!mask.test(token_offset + i)) { continue; }
                const auto token_id = tokens[token_offset + i];

                auto src  = m_embed.ith_row(token_id).chunk(0);
                auto dest = output[p].ith_row(i).chunk(0);

                std::memcpy(dest.data(), src.data(), dest.size() * sizeof(embedding_type));
            }
        }

        return {};
    }

    auto token_embed::apply(std::size_t token_id, matrix_type& output) const
        -> std::expected<void, error_type>
    {
        const auto embed_rows = m_embed.rows();
        const auto embed_cols = m_embed.cols();

        if (embed_cols == 0)
        {
            return error_type::construct(
                status::error_code::invalid_dimensions,
                "Embed Weight Not Loaded Correctly!");
        }

        if (token_id >= embed_rows)
        {
            return error_type::construct(
                status::error_code::index_out_of_bound,
                "token id out of vocabulary range");
        }
        auto src  = m_embed.ith_row(token_id).chunk(0);
        auto dest = output.ith_row(0).chunk(0);

        std::memcpy(dest.data(), src.data(), dest.size() * sizeof(embedding_type));

        return {};
    }
} // namespace component
