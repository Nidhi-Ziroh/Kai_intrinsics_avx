#pragma once

#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cmath>
#include <cstddef>
#include <expected>

namespace component {

    class reorder_image
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;
        using error_type  = status::error;

        static auto apply(matrix_type& output, matrix_type& input, std::size_t patch_size) noexcept
            -> std::expected<void, error_type>;
    };

} // namespace component