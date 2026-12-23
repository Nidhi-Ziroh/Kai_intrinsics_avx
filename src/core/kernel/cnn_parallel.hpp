#pragma once

#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/dispatcher.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <expected>
#include <print>
#include <span>
#include <utility>

namespace kernel {
    namespace cnn_parallel {

        using value_type  = __bf16;
        using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        inline auto conv2d_tm_tm_tm_bias(
            matrix_type output,
            matrix_type input,
            matrix_type weight,
            std::span<const __bf16> bias,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            using dp = simd::dispatch::default_bf16_ops;

            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                input.vertical_tiles(),
                weight.horizontal_tiles());

            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }

            auto block_indices_vector = std::move(result).value();

            for (auto& [tm, tn] : block_indices_vector)
            {
                auto a_tile_ptr = input.tile(0, tm).data();
                auto b_tile_ptr = weight.tile(tn, 0).data();

                output[tm, tn] = dp::scalar_to_bf16(
                    kernel::elementwise_multiply_reduce(a_tile_ptr, b_tile_ptr) + bias[tn]);
            }
            return {};
        }
    } // namespace cnn_parallel
} // namespace kernel