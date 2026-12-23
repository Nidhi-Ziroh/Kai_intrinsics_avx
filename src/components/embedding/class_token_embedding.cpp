#include "class_token_embedding.hpp"

#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstring>
#include <expected>
#include <vector>

auto cls_token::apply(matrix_type& embedding) noexcept -> std::expected<void, error_type>
{
    const std::size_t rows      = embedding.rows();
    const std::size_t row_bytes = embedding.ith_row(0).chunk(0).size() * sizeof(value_type);

#pragma omp parallel for schedule(static)
    for (std::size_t i = rows - 1; i > 0; --i)
    {
        std::memcpy(
            embedding.ith_row(i).chunk(0).data(),
            embedding.ith_row(i - 1).chunk(0).data(),
            row_bytes);
    }

    std::memcpy(
        embedding.ith_row(0).chunk(0).data(),
        m_cls.ith_row(0).chunk(0).data(),
        row_bytes);

    return {};
}

auto cls_token::forward_parallel(
    std::vector<matrix_type>& output,
    const matrix_type& patch,
    std::size_t valid_rows) noexcept -> std::expected<void, error_type>
{
    const std::size_t total_rows      = valid_rows + 1; // +CLS
    const std::size_t rows_per_buffer = output[0].rows();

    const std::size_t row_bytes = patch.ith_row(0).chunk(0).size() * sizeof(value_type);

    {
        std::memcpy(
            output[0].ith_row(0).chunk(0).data(),
            m_cls.ith_row(0).chunk(0).data(),
            row_bytes);
    }

#pragma omp parallel for schedule(static)
    for (std::size_t g = 1; g < total_rows; ++g)
    {
        const std::size_t patch_row = g - 1;

        const std::size_t buffer_id = g / rows_per_buffer;
        const std::size_t local_row = g % rows_per_buffer;

        std::memcpy(
            output[buffer_id].ith_row(local_row).chunk(0).data(),
            patch.ith_row(patch_row).chunk(0).data(),
            row_bytes);
    }

    return {};
}
