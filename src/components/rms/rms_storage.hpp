#pragma once

#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

namespace support {
    struct rms_storage
    {
        using matrix_type = basic::matrix<__bf16, row_major>;

        std::vector<float> intermediate_buffer;
        matrix_type rms_result;

        rms_storage(std::vector<float> intermediate_buffer, matrix_type rms_result) noexcept
            : intermediate_buffer(std::move(intermediate_buffer)), rms_result(std::move(rms_result))
        {
        }

        static auto construct(const std::size_t vector_dim, const std::size_t batch_size) noexcept
            -> std::expected<rms_storage, status::error>;
    };
}