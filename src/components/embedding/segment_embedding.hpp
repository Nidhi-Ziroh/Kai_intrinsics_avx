#pragma once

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
    class segment
    {
    public:
        using embedding_type = __bf16;
        using layout_type    = row_major;
        using matrix_type    = tiled::row_row_major_numa_bf16;
        using view_type      = tiled::matrix_view<embedding_type, layout_type, layout_type>;
        using error_type     = status::error;

        segment(segment&& src) noexcept                    = default;
        auto operator=(segment&& src) noexcept -> segment& = default;
        ~segment()                                         = default;

        static auto construct(matrix_type embeddings) noexcept
            -> std::expected<segment, error_type>;

        [[nodiscard]] auto get_embedding(const std::size_t id) const noexcept
            -> std::expected<matrix_type, error_type>;

        [[nodiscard]] auto forward(
            std::vector<matrix_type>& input,
            configs::batch_config& batch,
            const std::size_t split_index) noexcept -> std::expected<void, error_type>;

        [[nodiscard]] auto get_embeddings() noexcept -> view_type { return m_embeddings.view(); }

    private:
        explicit segment(matrix_type embeddings) noexcept
            : m_embeddings(std::move(embeddings))
        {
        }

        segment(const segment& src) noexcept                    = default;
        auto operator=(const segment& src) noexcept -> segment& = default;

        matrix_type m_embeddings;
    };

} // namespace component
