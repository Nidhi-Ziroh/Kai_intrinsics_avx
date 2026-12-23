#pragma once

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
    class token_embed
    {
    public:
        using embedding_type = __bf16;
        using layout_type    = row_major;
        using matrix_type    = tiled::
            matrix<embedding_type, row_major, row_major, std::vector, numa_allocator<embedding_type>>;
        using error_type = status::error;

        token_embed(token_embed&& src) noexcept                    = default;
        auto operator=(token_embed&& src) noexcept -> token_embed& = default;
        ~token_embed()                                             = default;

        static auto construct(matrix_type embed) noexcept
            -> std::expected<token_embed, error_type>;

        static auto construct(basic::matrix<embedding_type, row_major> embed) noexcept
            -> std::expected<token_embed, error_type>;

        [[nodiscard]] auto apply(const std::vector<std::size_t>& tokens, matrix_type& output) const
            -> std::expected<void, error_type>;

        [[nodiscard]] auto
        apply(const std::vector<std::size_t>& tokens, std::vector<matrix_type>& output) const
            -> std::expected<void, error_type>;

        /** Masked variant: positions whose mask bit is cleared (padding) are skipped. */
        [[nodiscard]] auto apply(
            const std::vector<std::size_t>& tokens,
            const utils::bitmask& mask,
            std::vector<matrix_type>& output) const -> std::expected<void, error_type>;

        [[nodiscard]] auto apply(std::size_t token_id, matrix_type& output) const
            -> std::expected<void, error_type>;

    private:
        explicit token_embed(matrix_type embed) noexcept
            : m_embed(std::move(embed))
        {
        }

        token_embed(const token_embed& src) noexcept                    = default;
        auto operator=(const token_embed& src) noexcept -> token_embed& = default;

        matrix_type m_embed;
    };
} // namespace component
