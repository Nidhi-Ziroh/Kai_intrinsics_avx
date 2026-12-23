#pragma once

#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

namespace component {

    class mean_pooling
    {
    public:
        using value_type = __bf16;
        using tiled_type = tiled::row_row_major_numa_bf16;

        static auto construct() noexcept -> std::expected<mean_pooling, status::error>
        {
            return mean_pooling{};
        }

        auto forward(std::vector<tiled_type>& last_hidden_state, std::size_t seq_len) noexcept
            -> basic::matrix<float, row_major>;

    private:
        explicit mean_pooling() noexcept = default;
    };

} // namespace component