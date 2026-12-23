#pragma once

#include "components/config/batch.hpp"
#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/simd/neon_ops.hpp"
#include "core/utils/utils.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optimizer/model_planner.hpp>
#include <ranges>
#include <span>
#include <vector>

/**
 * @file elementwise.hpp
 * @brief Inline SIMD elementwise primitives (multiply, accumulate, scale, dot,
 *        bf16<->fp32 conversion).
 *
 * Each kernel uses the AVX-512 dispatcher in @c simd::dispatch and is
 * hand-unrolled in a @c BLOCK8 / @c BLOCK4 / @c BLOCK2 / @c WIDTH ladder so the
 * compiler can keep wide register tiles live across iterations; a scalar tail
 * cleans up the remainder. The bf16 paths split each register into low/high
 * halves, up-cast to fp32 for the math, and down-cast on store — bf16 has no
 * native add/mul on AVX-512.
 *
 * Variants suffixed with @c _parallel wrap the same kernel in an OpenMP
 * @c parallel region using @c model_planner::max_threads worker threads; the
 * unsuffixed overloads run on the calling thread. Use the parallel form for
 * buffers that justify the fork/join cost and the serial form inside hot loops
 * that are already parallelized at a higher level.
 *
 * All kernels are @c noexcept and require that @c res_vec / @c data are at
 * least as long as the input span(s); no bounds checking is performed.
 */
namespace kernel {
    /**
     * @brief Elementwise multiply: @c res_vec[i] = vec1[i] * vec2[i] (serial fp32).
     *
     * @param res_vec Output buffer (may alias @c vec1 or @c vec2 )
     * @param vec1 Left operand
     * @param vec2 Right operand
     */
    inline void elementwise_multiply(
        std::span<float> res_vec,
        std::span<const float> vec1,
        std::span<const float> vec2) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = res_vec.size();
        std::size_t i          = 0;

        const std::size_t WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto res_0   = dp::mul(data1_0, data2_0);
            dp::store(res_vec.data() + i + (0 * WIDTH), res_0);

            const auto data1_1 = dp::load(vec1.data() + i + WIDTH);
            const auto data2_1 = dp::load(vec2.data() + i + WIDTH);
            const auto res_1   = dp::mul(data1_1, data2_1);
            dp::store(res_vec.data() + i + WIDTH, res_1);

            const auto data1_2 = dp::load(vec1.data() + i + (2 * WIDTH));
            const auto data2_2 = dp::load(vec2.data() + i + (2 * WIDTH));
            const auto res_2   = dp::mul(data1_2, data2_2);
            dp::store(res_vec.data() + i + (2 * WIDTH), res_2);

            const auto data1_3 = dp::load(vec1.data() + i + (3 * WIDTH));
            const auto data2_3 = dp::load(vec2.data() + i + (3 * WIDTH));
            const auto res_3   = dp::mul(data1_3, data2_3);
            dp::store(res_vec.data() + i + (3 * WIDTH), res_3);

            const auto data1_4 = dp::load(vec1.data() + i + (4 * WIDTH));
            const auto data2_4 = dp::load(vec2.data() + i + (4 * WIDTH));
            const auto res_4   = dp::mul(data1_4, data2_4);
            dp::store(res_vec.data() + i + (4 * WIDTH), res_4);

            const auto data1_5 = dp::load(vec1.data() + i + (5 * WIDTH));
            const auto data2_5 = dp::load(vec2.data() + i + (5 * WIDTH));
            const auto res_5   = dp::mul(data1_5, data2_5);
            dp::store(res_vec.data() + i + (5 * WIDTH), res_5);

            const auto data1_6 = dp::load(vec1.data() + i + (6 * WIDTH));
            const auto data2_6 = dp::load(vec2.data() + i + (6 * WIDTH));
            const auto res_6   = dp::mul(data1_6, data2_6);
            dp::store(res_vec.data() + i + (6 * WIDTH), res_6);

            const auto data1_7 = dp::load(vec1.data() + i + (7 * WIDTH));
            const auto data2_7 = dp::load(vec2.data() + i + (7 * WIDTH));
            const auto res_7   = dp::mul(data1_7, data2_7);
            dp::store(res_vec.data() + i + (7 * WIDTH), res_7);
        }

        const std::size_t BLOCK4 = WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto res_0   = dp::mul(data1_0, data2_0);
            dp::store(res_vec.data() + i + (0 * WIDTH), res_0);

            const auto data1_1 = dp::load(vec1.data() + i + WIDTH);
            const auto data2_1 = dp::load(vec2.data() + i + WIDTH);
            const auto res_1   = dp::mul(data1_1, data2_1);
            dp::store(res_vec.data() + i + WIDTH, res_1);

            const auto data1_2 = dp::load(vec1.data() + i + (2 * WIDTH));
            const auto data2_2 = dp::load(vec2.data() + i + (2 * WIDTH));
            const auto res_2   = dp::mul(data1_2, data2_2);
            dp::store(res_vec.data() + i + (2 * WIDTH), res_2);

            const auto data1_3 = dp::load(vec1.data() + i + (3 * WIDTH));
            const auto data2_3 = dp::load(vec2.data() + i + (3 * WIDTH));
            const auto res_3   = dp::mul(data1_3, data2_3);
            dp::store(res_vec.data() + i + (3 * WIDTH), res_3);
        }

        const std::size_t BLOCK2 = WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto res_0   = dp::mul(data1_0, data2_0);
            dp::store(res_vec.data() + i, res_0);

            const auto data1_1 = dp::load(vec1.data() + i + WIDTH);
            const auto data2_1 = dp::load(vec2.data() + i + WIDTH);
            const auto res_1   = dp::mul(data1_1, data2_1);
            dp::store(res_vec.data() + i + WIDTH, res_1);
        }

        for (; i + WIDTH <= size; i += WIDTH)
        {
            const auto data1 = dp::load(vec1.data() + i);
            const auto data2 = dp::load(vec2.data() + i);
            const auto res   = dp::mul(data1, data2);
            dp::store(res_vec.data() + i, res);
        }

        for (; i < size; ++i) { res_vec[i] = vec1[i] * vec2[i]; }
    }
    /**
     * @brief OpenMP-parallel @c res_vec += vec1 for bf16 buffers.
     *
     * Up-casts bf16 -> fp32 for the add and down-casts on store; the final cast
     * incurs a small rounding error per element relative to a pure fp32 sum.
     *
     * @param res_vec Buffer accumulated into (read-modify-write)
     * @param vec1 Buffer to add
     */
    inline void
    accumulate_parallel(std::span<__bf16> res_vec, std::span<const __bf16> vec1) noexcept
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = res_vec.size();

        const std::size_t BF16_WIDTH = dp::BF16_LANE_WIDTH;
        const std::size_t FP32_WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = BF16_WIDTH * 8;
        const std::size_t BLOCK4 = BF16_WIDTH * 4;
        const std::size_t BLOCK2 = BF16_WIDTH * 2;

        const std::size_t limit8 = size - (size % BLOCK8);
        const std::size_t limit4 = limit8 + (((size - limit8) / BLOCK4) * BLOCK4);
        const std::size_t limit2 = limit4 + (((size - limit4) / BLOCK2) * BLOCK2);
        const std::size_t limit1 = limit2 + (((size - limit2) / BF16_WIDTH) * BF16_WIDTH);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
#pragma omp for
            for (std::size_t i = 0; i < limit8; i += BLOCK8)
            {
                const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
                const auto v1_raw_0             = dp::load_bf16_raw(vec1.data() + i);
                const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
                const auto [v1_lo_0, v1_hi_0]   = dp::split_bf16(v1_raw_0);
                const auto sum_lo_0 = dp::add(dp::bf16_to_f32(res_lo_0), dp::bf16_to_f32(v1_lo_0));
                const auto sum_hi_0 = dp::add(dp::bf16_to_f32(res_hi_0), dp::bf16_to_f32(v1_hi_0));
                dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
                dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

                const auto res_raw_1 = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
                const auto v1_raw_1  = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
                const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
                const auto [v1_lo_1, v1_hi_1]   = dp::split_bf16(v1_raw_1);
                const auto sum_lo_1 = dp::add(dp::bf16_to_f32(res_lo_1), dp::bf16_to_f32(v1_lo_1));
                const auto sum_hi_1 = dp::add(dp::bf16_to_f32(res_hi_1), dp::bf16_to_f32(v1_hi_1));
                dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_1));

                const auto res_raw_2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
                const auto v1_raw_2  = dp::load_bf16_raw(vec1.data() + i + (2 * BF16_WIDTH));
                const auto [res_lo_2, res_hi_2] = dp::split_bf16(res_raw_2);
                const auto [v1_lo_2, v1_hi_2]   = dp::split_bf16(v1_raw_2);
                const auto sum_lo_2 = dp::add(dp::bf16_to_f32(res_lo_2), dp::bf16_to_f32(v1_lo_2));
                const auto sum_hi_2 = dp::add(dp::bf16_to_f32(res_hi_2), dp::bf16_to_f32(v1_hi_2));
                dp::store_bf16(res_vec.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_2));
                dp::store_bf16(
                    res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_2));

                const auto res_raw_3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
                const auto v1_raw_3  = dp::load_bf16_raw(vec1.data() + i + (3 * BF16_WIDTH));
                const auto [res_lo_3, res_hi_3] = dp::split_bf16(res_raw_3);
                const auto [v1_lo_3, v1_hi_3]   = dp::split_bf16(v1_raw_3);
                const auto sum_lo_3 = dp::add(dp::bf16_to_f32(res_lo_3), dp::bf16_to_f32(v1_lo_3));
                const auto sum_hi_3 = dp::add(dp::bf16_to_f32(res_hi_3), dp::bf16_to_f32(v1_hi_3));
                dp::store_bf16(res_vec.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_3));
                dp::store_bf16(
                    res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_3));

                const auto res_raw_4 = dp::load_bf16_raw(res_vec.data() + i + (4 * BF16_WIDTH));
                const auto v1_raw_4  = dp::load_bf16_raw(vec1.data() + i + (4 * BF16_WIDTH));
                const auto [res_lo_4, res_hi_4] = dp::split_bf16(res_raw_4);
                const auto [v1_lo_4, v1_hi_4]   = dp::split_bf16(v1_raw_4);
                const auto sum_lo_4 = dp::add(dp::bf16_to_f32(res_lo_4), dp::bf16_to_f32(v1_lo_4));
                const auto sum_hi_4 = dp::add(dp::bf16_to_f32(res_hi_4), dp::bf16_to_f32(v1_hi_4));
                dp::store_bf16(res_vec.data() + i + (4 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_4));
                dp::store_bf16(
                    res_vec.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_4));

                const auto res_raw_5 = dp::load_bf16_raw(res_vec.data() + i + (5 * BF16_WIDTH));
                const auto v1_raw_5  = dp::load_bf16_raw(vec1.data() + i + (5 * BF16_WIDTH));
                const auto [res_lo_5, res_hi_5] = dp::split_bf16(res_raw_5);
                const auto [v1_lo_5, v1_hi_5]   = dp::split_bf16(v1_raw_5);
                const auto sum_lo_5 = dp::add(dp::bf16_to_f32(res_lo_5), dp::bf16_to_f32(v1_lo_5));
                const auto sum_hi_5 = dp::add(dp::bf16_to_f32(res_hi_5), dp::bf16_to_f32(v1_hi_5));
                dp::store_bf16(res_vec.data() + i + (5 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_5));
                dp::store_bf16(
                    res_vec.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_5));

                const auto res_raw_6 = dp::load_bf16_raw(res_vec.data() + i + (6 * BF16_WIDTH));
                const auto v1_raw_6  = dp::load_bf16_raw(vec1.data() + i + (6 * BF16_WIDTH));
                const auto [res_lo_6, res_hi_6] = dp::split_bf16(res_raw_6);
                const auto [v1_lo_6, v1_hi_6]   = dp::split_bf16(v1_raw_6);
                const auto sum_lo_6 = dp::add(dp::bf16_to_f32(res_lo_6), dp::bf16_to_f32(v1_lo_6));
                const auto sum_hi_6 = dp::add(dp::bf16_to_f32(res_hi_6), dp::bf16_to_f32(v1_hi_6));
                dp::store_bf16(res_vec.data() + i + (6 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_6));
                dp::store_bf16(
                    res_vec.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_6));

                const auto res_raw_7 = dp::load_bf16_raw(res_vec.data() + i + (7 * BF16_WIDTH));
                const auto v1_raw_7  = dp::load_bf16_raw(vec1.data() + i + (7 * BF16_WIDTH));
                const auto [res_lo_7, res_hi_7] = dp::split_bf16(res_raw_7);
                const auto [v1_lo_7, v1_hi_7]   = dp::split_bf16(v1_raw_7);
                const auto sum_lo_7 = dp::add(dp::bf16_to_f32(res_lo_7), dp::bf16_to_f32(v1_lo_7));
                const auto sum_hi_7 = dp::add(dp::bf16_to_f32(res_hi_7), dp::bf16_to_f32(v1_hi_7));
                dp::store_bf16(res_vec.data() + i + (7 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_7));
                dp::store_bf16(
                    res_vec.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_7));
            }

#pragma omp for
            for (std::size_t i = limit8; i < limit4; i += BLOCK4)
            {
                const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
                const auto v1_raw_0             = dp::load_bf16_raw(vec1.data() + i);
                const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
                const auto [v1_lo_0, v1_hi_0]   = dp::split_bf16(v1_raw_0);
                const auto sum_lo_0 = dp::add(dp::bf16_to_f32(res_lo_0), dp::bf16_to_f32(v1_lo_0));
                const auto sum_hi_0 = dp::add(dp::bf16_to_f32(res_hi_0), dp::bf16_to_f32(v1_hi_0));
                dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
                dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

                const auto res_raw_1 = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
                const auto v1_raw_1  = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
                const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
                const auto [v1_lo_1, v1_hi_1]   = dp::split_bf16(v1_raw_1);
                const auto sum_lo_1 = dp::add(dp::bf16_to_f32(res_lo_1), dp::bf16_to_f32(v1_lo_1));
                const auto sum_hi_1 = dp::add(dp::bf16_to_f32(res_hi_1), dp::bf16_to_f32(v1_hi_1));
                dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_1));

                const auto res_raw_2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
                const auto v1_raw_2  = dp::load_bf16_raw(vec1.data() + i + (2 * BF16_WIDTH));
                const auto [res_lo_2, res_hi_2] = dp::split_bf16(res_raw_2);
                const auto [v1_lo_2, v1_hi_2]   = dp::split_bf16(v1_raw_2);
                const auto sum_lo_2 = dp::add(dp::bf16_to_f32(res_lo_2), dp::bf16_to_f32(v1_lo_2));
                const auto sum_hi_2 = dp::add(dp::bf16_to_f32(res_hi_2), dp::bf16_to_f32(v1_hi_2));
                dp::store_bf16(res_vec.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_2));
                dp::store_bf16(
                    res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_2));

                const auto res_raw_3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
                const auto v1_raw_3  = dp::load_bf16_raw(vec1.data() + i + (3 * BF16_WIDTH));
                const auto [res_lo_3, res_hi_3] = dp::split_bf16(res_raw_3);
                const auto [v1_lo_3, v1_hi_3]   = dp::split_bf16(v1_raw_3);
                const auto sum_lo_3 = dp::add(dp::bf16_to_f32(res_lo_3), dp::bf16_to_f32(v1_lo_3));
                const auto sum_hi_3 = dp::add(dp::bf16_to_f32(res_hi_3), dp::bf16_to_f32(v1_hi_3));
                dp::store_bf16(res_vec.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_3));
                dp::store_bf16(
                    res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_3));
            }

#pragma omp for
            for (std::size_t i = limit4; i < limit2; i += BLOCK2)
            {
                const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
                const auto v1_raw_0             = dp::load_bf16_raw(vec1.data() + i);
                const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
                const auto [v1_lo_0, v1_hi_0]   = dp::split_bf16(v1_raw_0);
                const auto sum_lo_0 = dp::add(dp::bf16_to_f32(res_lo_0), dp::bf16_to_f32(v1_lo_0));
                const auto sum_hi_0 = dp::add(dp::bf16_to_f32(res_hi_0), dp::bf16_to_f32(v1_hi_0));
                dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
                dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

                const auto res_raw_1 = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
                const auto v1_raw_1  = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
                const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
                const auto [v1_lo_1, v1_hi_1]   = dp::split_bf16(v1_raw_1);
                const auto sum_lo_1 = dp::add(dp::bf16_to_f32(res_lo_1), dp::bf16_to_f32(v1_lo_1));
                const auto sum_hi_1 = dp::add(dp::bf16_to_f32(res_hi_1), dp::bf16_to_f32(v1_hi_1));
                dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH + FP32_WIDTH,
                    dp::f32_to_bf16(sum_hi_1));
            }

#pragma omp for
            for (std::size_t i = limit2; i < limit1; i += BF16_WIDTH)
            {
                const auto res_raw          = dp::load_bf16_raw(res_vec.data() + i);
                const auto v1_raw           = dp::load_bf16_raw(vec1.data() + i);
                const auto [res_lo, res_hi] = dp::split_bf16(res_raw);
                const auto [v1_lo, v1_hi]   = dp::split_bf16(v1_raw);
                const auto sum_lo = dp::add(dp::bf16_to_f32(res_lo), dp::bf16_to_f32(v1_lo));
                const auto sum_hi = dp::add(dp::bf16_to_f32(res_hi), dp::bf16_to_f32(v1_hi));
                dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo));
                dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi));
            }

#pragma omp for
            for (std::size_t i = limit1; i < size; ++i)
            {
                res_vec[i] = static_cast<__bf16>(
                    static_cast<float>(res_vec[i]) + static_cast<float>(vec1[i]));
            }
        }
    }
    /**
     * @brief OpenMP-parallel @c res_vec += vec1 for fp32 buffers.
     *
     * @param res_vec Buffer accumulated into (read-modify-write)
     * @param vec1 Buffer to add
     */
    inline void accumulate_parallel(std::span<float> res_vec, std::span<const float> vec1) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = res_vec.size();

        const std::size_t WIDTH  = dp::FP32_LANE_WIDTH;
        const std::size_t BLOCK8 = WIDTH * 8;
        const std::size_t BLOCK4 = WIDTH * 4;
        const std::size_t BLOCK2 = WIDTH * 2;

        const std::size_t limit8 = size - (size % BLOCK8);
        const std::size_t limit4 = limit8 + (((size - limit8) / BLOCK4) * BLOCK4);
        const std::size_t limit2 = limit4 + (((size - limit4) / BLOCK2) * BLOCK2);
        const std::size_t limit1 = limit2 + (((size - limit2) / WIDTH) * WIDTH);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
#pragma omp for
            for (std::size_t i = 0; i < limit8; i += BLOCK8)
            {
                const auto res_0 = dp::load(res_vec.data() + i);
                const auto v1_0  = dp::load(vec1.data() + i);
                dp::store(res_vec.data() + i, dp::add(res_0, v1_0));

                const auto res_1 = dp::load(res_vec.data() + i + WIDTH);
                const auto v1_1  = dp::load(vec1.data() + i + WIDTH);
                dp::store(res_vec.data() + i + WIDTH, dp::add(res_1, v1_1));

                const auto res_2 = dp::load(res_vec.data() + i + (2 * WIDTH));
                const auto v1_2  = dp::load(vec1.data() + i + (2 * WIDTH));
                dp::store(res_vec.data() + i + (2 * WIDTH), dp::add(res_2, v1_2));

                const auto res_3 = dp::load(res_vec.data() + i + (3 * WIDTH));
                const auto v1_3  = dp::load(vec1.data() + i + (3 * WIDTH));
                dp::store(res_vec.data() + i + (3 * WIDTH), dp::add(res_3, v1_3));

                const auto res_4 = dp::load(res_vec.data() + i + (4 * WIDTH));
                const auto v1_4  = dp::load(vec1.data() + i + (4 * WIDTH));
                dp::store(res_vec.data() + i + (4 * WIDTH), dp::add(res_4, v1_4));

                const auto res_5 = dp::load(res_vec.data() + i + (5 * WIDTH));
                const auto v1_5  = dp::load(vec1.data() + i + (5 * WIDTH));
                dp::store(res_vec.data() + i + (5 * WIDTH), dp::add(res_5, v1_5));

                const auto res_6 = dp::load(res_vec.data() + i + (6 * WIDTH));
                const auto v1_6  = dp::load(vec1.data() + i + (6 * WIDTH));
                dp::store(res_vec.data() + i + (6 * WIDTH), dp::add(res_6, v1_6));

                const auto res_7 = dp::load(res_vec.data() + i + (7 * WIDTH));
                const auto v1_7  = dp::load(vec1.data() + i + (7 * WIDTH));
                dp::store(res_vec.data() + i + (7 * WIDTH), dp::add(res_7, v1_7));
            }

#pragma omp for
            for (std::size_t i = limit8; i < limit4; i += BLOCK4)
            {
                const auto res_0 = dp::load(res_vec.data() + i);
                const auto v1_0  = dp::load(vec1.data() + i);
                dp::store(res_vec.data() + i, dp::add(res_0, v1_0));

                const auto res_1 = dp::load(res_vec.data() + i + WIDTH);
                const auto v1_1  = dp::load(vec1.data() + i + WIDTH);
                dp::store(res_vec.data() + i + WIDTH, dp::add(res_1, v1_1));

                const auto res_2 = dp::load(res_vec.data() + i + (2 * WIDTH));
                const auto v1_2  = dp::load(vec1.data() + i + (2 * WIDTH));
                dp::store(res_vec.data() + i + (2 * WIDTH), dp::add(res_2, v1_2));

                const auto res_3 = dp::load(res_vec.data() + i + (3 * WIDTH));
                const auto v1_3  = dp::load(vec1.data() + i + (3 * WIDTH));
                dp::store(res_vec.data() + i + (3 * WIDTH), dp::add(res_3, v1_3));
            }

#pragma omp for
            for (std::size_t i = limit4; i < limit2; i += BLOCK2)
            {
                const auto res_0 = dp::load(res_vec.data() + i);
                const auto v1_0  = dp::load(vec1.data() + i);
                dp::store(res_vec.data() + i, dp::add(res_0, v1_0));

                const auto res_1 = dp::load(res_vec.data() + i + WIDTH);
                const auto v1_1  = dp::load(vec1.data() + i + WIDTH);
                dp::store(res_vec.data() + i + WIDTH, dp::add(res_1, v1_1));
            }

#pragma omp for
            for (std::size_t i = limit2; i < limit1; i += WIDTH)
            {
                const auto res_0 = dp::load(res_vec.data() + i);
                const auto v1_0  = dp::load(vec1.data() + i);
                dp::store(res_vec.data() + i, dp::add(res_0, v1_0));
            }

#pragma omp for
            for (std::size_t i = limit1; i < size; ++i) { res_vec[i] += vec1[i]; }
        }
    }

    /**
     * @brief OpenMP-parallel @c res_vec += vec1 with an fp32 addend into a bf16 sink.
     *
     * @c res_vec is read as bf16, up-cast to fp32, summed with the matching
     * fp32 lane of @c vec1 , and stored back rounded to bf16.
     *
     * @param res_vec bf16 buffer accumulated into
     * @param vec1 fp32 buffer to add
     */
    inline void accumulate_parallel(std::span<__bf16> res_vec, std::span<const float> vec1) noexcept
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = res_vec.size();

        const std::size_t BF16_WIDTH = dp::BF16_LANE_WIDTH;
        const std::size_t FP32_WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = BF16_WIDTH * 8;
        const std::size_t BLOCK4 = BF16_WIDTH * 4;
        const std::size_t BLOCK2 = BF16_WIDTH * 2;

        const std::size_t limit8 = size - (size % BLOCK8);
        const std::size_t limit4 = limit8 + (((size - limit8) / BLOCK4) * BLOCK4);
        const std::size_t limit2 = limit4 + (((size - limit4) / BLOCK2) * BLOCK2);
        const std::size_t limit1 = limit2 + (((size - limit2) / BF16_WIDTH) * BF16_WIDTH);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
#pragma omp for
            for (std::size_t i = 0; i < limit8; i += BLOCK8)
            {
                const auto r0             = dp::load_bf16_raw(res_vec.data() + i);
                const auto [r0_lo, r0_hi] = dp::split_bf16(r0);
                const auto v0_lo          = dp::load(vec1.data() + i);
                const auto v0_hi          = dp::load(vec1.data() + i + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r0_lo), v0_lo)));
                dp::store_bf16(
                    res_vec.data() + i + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r0_hi), v0_hi)));

                const auto r1             = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
                const auto [r1_lo, r1_hi] = dp::split_bf16(r1);
                const auto v1_lo          = dp::load(vec1.data() + i + BF16_WIDTH);
                const auto v1_hi          = dp::load(vec1.data() + i + BF16_WIDTH + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r1_lo), v1_lo)));
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r1_hi), v1_hi)));

                const auto r2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
                const auto [r2_lo, r2_hi] = dp::split_bf16(r2);
                const auto v2_lo          = dp::load(vec1.data() + i + (2 * BF16_WIDTH));
                const auto v2_hi = dp::load(vec1.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + (2 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r2_lo), v2_lo)));
                dp::store_bf16(
                    res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r2_hi), v2_hi)));

                const auto r3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
                const auto [r3_lo, r3_hi] = dp::split_bf16(r3);
                const auto v3_lo          = dp::load(vec1.data() + i + (3 * BF16_WIDTH));
                const auto v3_hi = dp::load(vec1.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + (3 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r3_lo), v3_lo)));
                dp::store_bf16(
                    res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r3_hi), v3_hi)));

                const auto r4 = dp::load_bf16_raw(res_vec.data() + i + (4 * BF16_WIDTH));
                const auto [r4_lo, r4_hi] = dp::split_bf16(r4);
                const auto v4_lo          = dp::load(vec1.data() + i + (4 * BF16_WIDTH));
                const auto v4_hi = dp::load(vec1.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + (4 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r4_lo), v4_lo)));
                dp::store_bf16(
                    res_vec.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r4_hi), v4_hi)));

                const auto r5 = dp::load_bf16_raw(res_vec.data() + i + (5 * BF16_WIDTH));
                const auto [r5_lo, r5_hi] = dp::split_bf16(r5);
                const auto v5_lo          = dp::load(vec1.data() + i + (5 * BF16_WIDTH));
                const auto v5_hi = dp::load(vec1.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + (5 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r5_lo), v5_lo)));
                dp::store_bf16(
                    res_vec.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r5_hi), v5_hi)));

                const auto r6 = dp::load_bf16_raw(res_vec.data() + i + (6 * BF16_WIDTH));
                const auto [r6_lo, r6_hi] = dp::split_bf16(r6);
                const auto v6_lo          = dp::load(vec1.data() + i + (6 * BF16_WIDTH));
                const auto v6_hi = dp::load(vec1.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + (6 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r6_lo), v6_lo)));
                dp::store_bf16(
                    res_vec.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r6_hi), v6_hi)));

                const auto r7 = dp::load_bf16_raw(res_vec.data() + i + (7 * BF16_WIDTH));
                const auto [r7_lo, r7_hi] = dp::split_bf16(r7);
                const auto v7_lo          = dp::load(vec1.data() + i + (7 * BF16_WIDTH));
                const auto v7_hi = dp::load(vec1.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i + (7 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r7_lo), v7_lo)));
                dp::store_bf16(
                    res_vec.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r7_hi), v7_hi)));
            }
#pragma omp for
            for (std::size_t i = limit8; i < limit4; i += BLOCK4)
            {
                const auto r0             = dp::load_bf16_raw(res_vec.data() + i);
                const auto v0             = dp::load_bf16_raw(vec1.data() + i);
                const auto [r0_lo, r0_hi] = dp::split_bf16(r0);
                const auto [v0_lo, v0_hi] = dp::split_bf16(v0);
                dp::store_bf16(
                    res_vec.data() + i,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r0_lo), dp::bf16_to_f32(v0_lo))));
                dp::store_bf16(
                    res_vec.data() + i + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r0_hi), dp::bf16_to_f32(v0_hi))));

                const auto r1             = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
                const auto v1             = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
                const auto [r1_lo, r1_hi] = dp::split_bf16(r1);
                const auto [v1_lo, v1_hi] = dp::split_bf16(v1);
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r1_lo), dp::bf16_to_f32(v1_lo))));
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r1_hi), dp::bf16_to_f32(v1_hi))));

                const auto r2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
                const auto v2 = dp::load_bf16_raw(vec1.data() + i + (2 * BF16_WIDTH));
                const auto [r2_lo, r2_hi] = dp::split_bf16(r2);
                const auto [v2_lo, v2_hi] = dp::split_bf16(v2);
                dp::store_bf16(
                    res_vec.data() + i + (2 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r2_lo), dp::bf16_to_f32(v2_lo))));
                dp::store_bf16(
                    res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r2_hi), dp::bf16_to_f32(v2_hi))));

                const auto r3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
                const auto v3 = dp::load_bf16_raw(vec1.data() + i + (3 * BF16_WIDTH));
                const auto [r3_lo, r3_hi] = dp::split_bf16(r3);
                const auto [v3_lo, v3_hi] = dp::split_bf16(v3);
                dp::store_bf16(
                    res_vec.data() + i + (3 * BF16_WIDTH),
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r3_lo), dp::bf16_to_f32(v3_lo))));
                dp::store_bf16(
                    res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r3_hi), dp::bf16_to_f32(v3_hi))));
            }
#pragma omp for
            for (std::size_t i = limit4; i < limit2; i += BLOCK2)
            {
                const auto r0             = dp::load_bf16_raw(res_vec.data() + i);
                const auto v0             = dp::load_bf16_raw(vec1.data() + i);
                const auto [r0_lo, r0_hi] = dp::split_bf16(r0);
                const auto [v0_lo, v0_hi] = dp::split_bf16(v0);
                dp::store_bf16(
                    res_vec.data() + i,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r0_lo), dp::bf16_to_f32(v0_lo))));
                dp::store_bf16(
                    res_vec.data() + i + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r0_hi), dp::bf16_to_f32(v0_hi))));

                const auto r1             = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
                const auto v1             = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
                const auto [r1_lo, r1_hi] = dp::split_bf16(r1);
                const auto [v1_lo, v1_hi] = dp::split_bf16(v1);
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r1_lo), dp::bf16_to_f32(v1_lo))));
                dp::store_bf16(
                    res_vec.data() + i + BF16_WIDTH + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r1_hi), dp::bf16_to_f32(v1_hi))));
            }
#pragma omp for
            for (std::size_t i = limit2; i < limit1; i += BF16_WIDTH)
            {
                const auto r            = dp::load_bf16_raw(res_vec.data() + i);
                const auto [r_lo, r_hi] = dp::split_bf16(r);
                const auto v_lo         = dp::load(vec1.data() + i);
                const auto v_hi         = dp::load(vec1.data() + i + FP32_WIDTH);
                dp::store_bf16(
                    res_vec.data() + i,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r_lo), v_lo)));
                dp::store_bf16(
                    res_vec.data() + i + FP32_WIDTH,
                    dp::f32_to_bf16(dp::add(dp::bf16_to_f32(r_hi), v_hi)));
            }

#pragma omp for
            for (std::size_t i = limit1; i < size; ++i)
            {
                res_vec[i] = static_cast<__bf16>(
                    static_cast<float>(res_vec[i]) + static_cast<float>(vec1[i]));
            }
        }
    }
    /**
     * @brief Serial single-thread @c res_vec += vec1 for bf16 buffers.
     *
     * Same math as @ref accumulate_parallel ; use this overload when the caller
     * is already inside an OpenMP region.
     *
     * @param res_vec bf16 buffer accumulated into
     * @param vec1 bf16 buffer to add
     */
    inline void accumulate(std::span<__bf16> res_vec, std::span<const __bf16> vec1) noexcept
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = res_vec.size();
        std::size_t i          = 0;

        const std::size_t BF16_WIDTH = dp::BF16_LANE_WIDTH;
        const std::size_t FP32_WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = BF16_WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
            const auto v1_raw_0             = dp::load_bf16_raw(vec1.data() + i);
            const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
            const auto [v1_lo_0, v1_hi_0]   = dp::split_bf16(v1_raw_0);
            const auto sum_lo_0 = dp::add(dp::bf16_to_f32(res_lo_0), dp::bf16_to_f32(v1_lo_0));
            const auto sum_hi_0 = dp::add(dp::bf16_to_f32(res_hi_0), dp::bf16_to_f32(v1_hi_0));
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

            const auto res_raw_1            = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
            const auto v1_raw_1             = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
            const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
            const auto [v1_lo_1, v1_hi_1]   = dp::split_bf16(v1_raw_1);
            const auto sum_lo_1 = dp::add(dp::bf16_to_f32(res_lo_1), dp::bf16_to_f32(v1_lo_1));
            const auto sum_hi_1 = dp::add(dp::bf16_to_f32(res_hi_1), dp::bf16_to_f32(v1_hi_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH + FP32_WIDTH, dp::f32_to_bf16(sum_hi_1));

            const auto res_raw_2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
            const auto v1_raw_2  = dp::load_bf16_raw(vec1.data() + i + (2 * BF16_WIDTH));
            const auto [res_lo_2, res_hi_2] = dp::split_bf16(res_raw_2);
            const auto [v1_lo_2, v1_hi_2]   = dp::split_bf16(v1_raw_2);
            const auto sum_lo_2 = dp::add(dp::bf16_to_f32(res_lo_2), dp::bf16_to_f32(v1_lo_2));
            const auto sum_hi_2 = dp::add(dp::bf16_to_f32(res_hi_2), dp::bf16_to_f32(v1_hi_2));
            dp::store_bf16(res_vec.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_2));
            dp::store_bf16(
                res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_2));

            const auto res_raw_3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
            const auto v1_raw_3  = dp::load_bf16_raw(vec1.data() + i + (3 * BF16_WIDTH));
            const auto [res_lo_3, res_hi_3] = dp::split_bf16(res_raw_3);
            const auto [v1_lo_3, v1_hi_3]   = dp::split_bf16(v1_raw_3);
            const auto sum_lo_3 = dp::add(dp::bf16_to_f32(res_lo_3), dp::bf16_to_f32(v1_lo_3));
            const auto sum_hi_3 = dp::add(dp::bf16_to_f32(res_hi_3), dp::bf16_to_f32(v1_hi_3));
            dp::store_bf16(res_vec.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_3));
            dp::store_bf16(
                res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_3));

            const auto res_raw_4 = dp::load_bf16_raw(res_vec.data() + i + (4 * BF16_WIDTH));
            const auto v1_raw_4  = dp::load_bf16_raw(vec1.data() + i + (4 * BF16_WIDTH));
            const auto [res_lo_4, res_hi_4] = dp::split_bf16(res_raw_4);
            const auto [v1_lo_4, v1_hi_4]   = dp::split_bf16(v1_raw_4);
            const auto sum_lo_4 = dp::add(dp::bf16_to_f32(res_lo_4), dp::bf16_to_f32(v1_lo_4));
            const auto sum_hi_4 = dp::add(dp::bf16_to_f32(res_hi_4), dp::bf16_to_f32(v1_hi_4));
            dp::store_bf16(res_vec.data() + i + (4 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_4));
            dp::store_bf16(
                res_vec.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_4));

            const auto res_raw_5 = dp::load_bf16_raw(res_vec.data() + i + (5 * BF16_WIDTH));
            const auto v1_raw_5  = dp::load_bf16_raw(vec1.data() + i + (5 * BF16_WIDTH));
            const auto [res_lo_5, res_hi_5] = dp::split_bf16(res_raw_5);
            const auto [v1_lo_5, v1_hi_5]   = dp::split_bf16(v1_raw_5);
            const auto sum_lo_5 = dp::add(dp::bf16_to_f32(res_lo_5), dp::bf16_to_f32(v1_lo_5));
            const auto sum_hi_5 = dp::add(dp::bf16_to_f32(res_hi_5), dp::bf16_to_f32(v1_hi_5));
            dp::store_bf16(res_vec.data() + i + (5 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_5));
            dp::store_bf16(
                res_vec.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_5));

            const auto res_raw_6 = dp::load_bf16_raw(res_vec.data() + i + (6 * BF16_WIDTH));
            const auto v1_raw_6  = dp::load_bf16_raw(vec1.data() + i + (6 * BF16_WIDTH));
            const auto [res_lo_6, res_hi_6] = dp::split_bf16(res_raw_6);
            const auto [v1_lo_6, v1_hi_6]   = dp::split_bf16(v1_raw_6);
            const auto sum_lo_6 = dp::add(dp::bf16_to_f32(res_lo_6), dp::bf16_to_f32(v1_lo_6));
            const auto sum_hi_6 = dp::add(dp::bf16_to_f32(res_hi_6), dp::bf16_to_f32(v1_hi_6));
            dp::store_bf16(res_vec.data() + i + (6 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_6));
            dp::store_bf16(
                res_vec.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_6));

            const auto res_raw_7 = dp::load_bf16_raw(res_vec.data() + i + (7 * BF16_WIDTH));
            const auto v1_raw_7  = dp::load_bf16_raw(vec1.data() + i + (7 * BF16_WIDTH));
            const auto [res_lo_7, res_hi_7] = dp::split_bf16(res_raw_7);
            const auto [v1_lo_7, v1_hi_7]   = dp::split_bf16(v1_raw_7);
            const auto sum_lo_7 = dp::add(dp::bf16_to_f32(res_lo_7), dp::bf16_to_f32(v1_lo_7));
            const auto sum_hi_7 = dp::add(dp::bf16_to_f32(res_hi_7), dp::bf16_to_f32(v1_hi_7));
            dp::store_bf16(res_vec.data() + i + (7 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_7));
            dp::store_bf16(
                res_vec.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_7));
        }

        const std::size_t BLOCK4 = BF16_WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
            const auto v1_raw_0             = dp::load_bf16_raw(vec1.data() + i);
            const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
            const auto [v1_lo_0, v1_hi_0]   = dp::split_bf16(v1_raw_0);
            const auto sum_lo_0 = dp::add(dp::bf16_to_f32(res_lo_0), dp::bf16_to_f32(v1_lo_0));
            const auto sum_hi_0 = dp::add(dp::bf16_to_f32(res_hi_0), dp::bf16_to_f32(v1_hi_0));
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

            const auto res_raw_1            = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
            const auto v1_raw_1             = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
            const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
            const auto [v1_lo_1, v1_hi_1]   = dp::split_bf16(v1_raw_1);
            const auto sum_lo_1 = dp::add(dp::bf16_to_f32(res_lo_1), dp::bf16_to_f32(v1_lo_1));
            const auto sum_hi_1 = dp::add(dp::bf16_to_f32(res_hi_1), dp::bf16_to_f32(v1_hi_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH + FP32_WIDTH, dp::f32_to_bf16(sum_hi_1));

            const auto res_raw_2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
            const auto v1_raw_2  = dp::load_bf16_raw(vec1.data() + i + (2 * BF16_WIDTH));
            const auto [res_lo_2, res_hi_2] = dp::split_bf16(res_raw_2);
            const auto [v1_lo_2, v1_hi_2]   = dp::split_bf16(v1_raw_2);
            const auto sum_lo_2 = dp::add(dp::bf16_to_f32(res_lo_2), dp::bf16_to_f32(v1_lo_2));
            const auto sum_hi_2 = dp::add(dp::bf16_to_f32(res_hi_2), dp::bf16_to_f32(v1_hi_2));
            dp::store_bf16(res_vec.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_2));
            dp::store_bf16(
                res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_2));

            const auto res_raw_3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
            const auto v1_raw_3  = dp::load_bf16_raw(vec1.data() + i + (3 * BF16_WIDTH));
            const auto [res_lo_3, res_hi_3] = dp::split_bf16(res_raw_3);
            const auto [v1_lo_3, v1_hi_3]   = dp::split_bf16(v1_raw_3);
            const auto sum_lo_3 = dp::add(dp::bf16_to_f32(res_lo_3), dp::bf16_to_f32(v1_lo_3));
            const auto sum_hi_3 = dp::add(dp::bf16_to_f32(res_hi_3), dp::bf16_to_f32(v1_hi_3));
            dp::store_bf16(res_vec.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_3));
            dp::store_bf16(
                res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_3));
        }

        const std::size_t BLOCK2 = BF16_WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
            const auto v1_raw_0             = dp::load_bf16_raw(vec1.data() + i);
            const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
            const auto [v1_lo_0, v1_hi_0]   = dp::split_bf16(v1_raw_0);
            const auto sum_lo_0 = dp::add(dp::bf16_to_f32(res_lo_0), dp::bf16_to_f32(v1_lo_0));
            const auto sum_hi_0 = dp::add(dp::bf16_to_f32(res_hi_0), dp::bf16_to_f32(v1_hi_0));
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

            const auto res_raw_1            = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
            const auto v1_raw_1             = dp::load_bf16_raw(vec1.data() + i + BF16_WIDTH);
            const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
            const auto [v1_lo_1, v1_hi_1]   = dp::split_bf16(v1_raw_1);
            const auto sum_lo_1 = dp::add(dp::bf16_to_f32(res_lo_1), dp::bf16_to_f32(v1_lo_1));
            const auto sum_hi_1 = dp::add(dp::bf16_to_f32(res_hi_1), dp::bf16_to_f32(v1_hi_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH + FP32_WIDTH, dp::f32_to_bf16(sum_hi_1));
        }

        for (; i + BF16_WIDTH <= size; i += BF16_WIDTH)
        {
            const auto res_raw          = dp::load_bf16_raw(res_vec.data() + i);
            const auto v1_raw           = dp::load_bf16_raw(vec1.data() + i);
            const auto [res_lo, res_hi] = dp::split_bf16(res_raw);
            const auto [v1_lo, v1_hi]   = dp::split_bf16(v1_raw);
            const auto sum_lo           = dp::add(dp::bf16_to_f32(res_lo), dp::bf16_to_f32(v1_lo));
            const auto sum_hi           = dp::add(dp::bf16_to_f32(res_hi), dp::bf16_to_f32(v1_hi));
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi));
        }

        for (; i < size; ++i)
        {
            res_vec[i] =
                static_cast<__bf16>(static_cast<float>(res_vec[i]) + static_cast<float>(vec1[i]));
        }
    }
    /**
     * @brief Serial single-thread @c res_vec += vec1 for fp32 buffers.
     *
     * @param res_vec fp32 buffer accumulated into
     * @param vec1 fp32 buffer to add
     */
    inline void accumulate(std::span<float> res_vec, std::span<const float> vec1) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = res_vec.size();
        std::size_t i          = 0;

        const std::size_t WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto res_0 = dp::load(res_vec.data() + i);
            const auto v1_0  = dp::load(vec1.data() + i);
            dp::store(res_vec.data() + i, dp::add(res_0, v1_0));

            const auto res_1 = dp::load(res_vec.data() + i + WIDTH);
            const auto v1_1  = dp::load(vec1.data() + i + WIDTH);
            dp::store(res_vec.data() + i + WIDTH, dp::add(res_1, v1_1));

            const auto res_2 = dp::load(res_vec.data() + i + (2 * WIDTH));
            const auto v1_2  = dp::load(vec1.data() + i + (2 * WIDTH));
            dp::store(res_vec.data() + i + (2 * WIDTH), dp::add(res_2, v1_2));

            const auto res_3 = dp::load(res_vec.data() + i + (3 * WIDTH));
            const auto v1_3  = dp::load(vec1.data() + i + (3 * WIDTH));
            dp::store(res_vec.data() + i + (3 * WIDTH), dp::add(res_3, v1_3));

            const auto res_4 = dp::load(res_vec.data() + i + (4 * WIDTH));
            const auto v1_4  = dp::load(vec1.data() + i + (4 * WIDTH));
            dp::store(res_vec.data() + i + (4 * WIDTH), dp::add(res_4, v1_4));

            const auto res_5 = dp::load(res_vec.data() + i + (5 * WIDTH));
            const auto v1_5  = dp::load(vec1.data() + i + (5 * WIDTH));
            dp::store(res_vec.data() + i + (5 * WIDTH), dp::add(res_5, v1_5));

            const auto res_6 = dp::load(res_vec.data() + i + (6 * WIDTH));
            const auto v1_6  = dp::load(vec1.data() + i + (6 * WIDTH));
            dp::store(res_vec.data() + i + (6 * WIDTH), dp::add(res_6, v1_6));

            const auto res_7 = dp::load(res_vec.data() + i + (7 * WIDTH));
            const auto v1_7  = dp::load(vec1.data() + i + (7 * WIDTH));
            dp::store(res_vec.data() + i + (7 * WIDTH), dp::add(res_7, v1_7));
        }

        const std::size_t BLOCK4 = WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto res_0 = dp::load(res_vec.data() + i);
            const auto v1_0  = dp::load(vec1.data() + i);
            dp::store(res_vec.data() + i, dp::add(res_0, v1_0));

            const auto res_1 = dp::load(res_vec.data() + i + WIDTH);
            const auto v1_1  = dp::load(vec1.data() + i + WIDTH);
            dp::store(res_vec.data() + i + WIDTH, dp::add(res_1, v1_1));

            const auto res_2 = dp::load(res_vec.data() + i + (2 * WIDTH));
            const auto v1_2  = dp::load(vec1.data() + i + (2 * WIDTH));
            dp::store(res_vec.data() + i + (2 * WIDTH), dp::add(res_2, v1_2));

            const auto res_3 = dp::load(res_vec.data() + i + (3 * WIDTH));
            const auto v1_3  = dp::load(vec1.data() + i + (3 * WIDTH));
            dp::store(res_vec.data() + i + (3 * WIDTH), dp::add(res_3, v1_3));
        }

        const std::size_t BLOCK2 = WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto res_0 = dp::load(res_vec.data() + i);
            const auto v1_0  = dp::load(vec1.data() + i);
            dp::store(res_vec.data() + i, dp::add(res_0, v1_0));

            const auto res_1 = dp::load(res_vec.data() + i + WIDTH);
            const auto v1_1  = dp::load(vec1.data() + i + WIDTH);
            dp::store(res_vec.data() + i + WIDTH, dp::add(res_1, v1_1));
        }

        for (; i + WIDTH <= size; i += WIDTH)
        {
            const auto res_0 = dp::load(res_vec.data() + i);
            const auto v1_0  = dp::load(vec1.data() + i);
            dp::store(res_vec.data() + i, dp::add(res_0, v1_0));
        }

        for (; i < size; ++i) { res_vec[i] += vec1[i]; }
    }
    /**
     * @brief Serial single-thread @c res_vec += vec1 with an fp32 addend into a bf16 sink.
     *
     * @param res_vec bf16 buffer accumulated into
     * @param vec1 fp32 buffer to add
     */
    inline void accumulate(std::span<__bf16> res_vec, std::span<const float> vec1) noexcept
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = res_vec.size();
        std::size_t i          = 0;

        const std::size_t BF16_WIDTH = dp::BF16_LANE_WIDTH;
        const std::size_t FP32_WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = BF16_WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
            const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
            const auto v1_lo_0              = dp::load(vec1.data() + i);
            const auto v1_hi_0              = dp::load(vec1.data() + i + FP32_WIDTH);
            const auto sum_lo_0             = dp::add(dp::bf16_to_f32(res_lo_0), v1_lo_0);
            const auto sum_hi_0             = dp::add(dp::bf16_to_f32(res_hi_0), v1_hi_0);
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

            const auto res_raw_1            = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
            const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
            const auto v1_lo_1              = dp::load(vec1.data() + i + BF16_WIDTH);
            const auto v1_hi_1              = dp::load(vec1.data() + i + BF16_WIDTH + FP32_WIDTH);
            const auto sum_lo_1             = dp::add(dp::bf16_to_f32(res_lo_1), v1_lo_1);
            const auto sum_hi_1             = dp::add(dp::bf16_to_f32(res_hi_1), v1_hi_1);
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH + FP32_WIDTH, dp::f32_to_bf16(sum_hi_1));

            const auto res_raw_2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
            const auto [res_lo_2, res_hi_2] = dp::split_bf16(res_raw_2);
            const auto v1_lo_2              = dp::load(vec1.data() + i + (2 * BF16_WIDTH));
            const auto v1_hi_2  = dp::load(vec1.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_2 = dp::add(dp::bf16_to_f32(res_lo_2), v1_lo_2);
            const auto sum_hi_2 = dp::add(dp::bf16_to_f32(res_hi_2), v1_hi_2);
            dp::store_bf16(res_vec.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_2));
            dp::store_bf16(
                res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_2));

            const auto res_raw_3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
            const auto [res_lo_3, res_hi_3] = dp::split_bf16(res_raw_3);
            const auto v1_lo_3              = dp::load(vec1.data() + i + (3 * BF16_WIDTH));
            const auto v1_hi_3  = dp::load(vec1.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_3 = dp::add(dp::bf16_to_f32(res_lo_3), v1_lo_3);
            const auto sum_hi_3 = dp::add(dp::bf16_to_f32(res_hi_3), v1_hi_3);
            dp::store_bf16(res_vec.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_3));
            dp::store_bf16(
                res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_3));

            const auto res_raw_4 = dp::load_bf16_raw(res_vec.data() + i + (4 * BF16_WIDTH));
            const auto [res_lo_4, res_hi_4] = dp::split_bf16(res_raw_4);
            const auto v1_lo_4              = dp::load(vec1.data() + i + (4 * BF16_WIDTH));
            const auto v1_hi_4  = dp::load(vec1.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_4 = dp::add(dp::bf16_to_f32(res_lo_4), v1_lo_4);
            const auto sum_hi_4 = dp::add(dp::bf16_to_f32(res_hi_4), v1_hi_4);
            dp::store_bf16(res_vec.data() + i + (4 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_4));
            dp::store_bf16(
                res_vec.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_4));

            const auto res_raw_5 = dp::load_bf16_raw(res_vec.data() + i + (5 * BF16_WIDTH));
            const auto [res_lo_5, res_hi_5] = dp::split_bf16(res_raw_5);
            const auto v1_lo_5              = dp::load(vec1.data() + i + (5 * BF16_WIDTH));
            const auto v1_hi_5  = dp::load(vec1.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_5 = dp::add(dp::bf16_to_f32(res_lo_5), v1_lo_5);
            const auto sum_hi_5 = dp::add(dp::bf16_to_f32(res_hi_5), v1_hi_5);
            dp::store_bf16(res_vec.data() + i + (5 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_5));
            dp::store_bf16(
                res_vec.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_5));

            const auto res_raw_6 = dp::load_bf16_raw(res_vec.data() + i + (6 * BF16_WIDTH));
            const auto [res_lo_6, res_hi_6] = dp::split_bf16(res_raw_6);
            const auto v1_lo_6              = dp::load(vec1.data() + i + (6 * BF16_WIDTH));
            const auto v1_hi_6  = dp::load(vec1.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_6 = dp::add(dp::bf16_to_f32(res_lo_6), v1_lo_6);
            const auto sum_hi_6 = dp::add(dp::bf16_to_f32(res_hi_6), v1_hi_6);
            dp::store_bf16(res_vec.data() + i + (6 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_6));
            dp::store_bf16(
                res_vec.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_6));

            const auto res_raw_7 = dp::load_bf16_raw(res_vec.data() + i + (7 * BF16_WIDTH));
            const auto [res_lo_7, res_hi_7] = dp::split_bf16(res_raw_7);
            const auto v1_lo_7              = dp::load(vec1.data() + i + (7 * BF16_WIDTH));
            const auto v1_hi_7  = dp::load(vec1.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_7 = dp::add(dp::bf16_to_f32(res_lo_7), v1_lo_7);
            const auto sum_hi_7 = dp::add(dp::bf16_to_f32(res_hi_7), v1_hi_7);
            dp::store_bf16(res_vec.data() + i + (7 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_7));
            dp::store_bf16(
                res_vec.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_7));
        }

        const std::size_t BLOCK4 = BF16_WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
            const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
            const auto v1_lo_0              = dp::load(vec1.data() + i);
            const auto v1_hi_0              = dp::load(vec1.data() + i + FP32_WIDTH);
            const auto sum_lo_0             = dp::add(dp::bf16_to_f32(res_lo_0), v1_lo_0);
            const auto sum_hi_0             = dp::add(dp::bf16_to_f32(res_hi_0), v1_hi_0);
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

            const auto res_raw_1            = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
            const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
            const auto v1_lo_1              = dp::load(vec1.data() + i + BF16_WIDTH);
            const auto v1_hi_1              = dp::load(vec1.data() + i + BF16_WIDTH + FP32_WIDTH);
            const auto sum_lo_1             = dp::add(dp::bf16_to_f32(res_lo_1), v1_lo_1);
            const auto sum_hi_1             = dp::add(dp::bf16_to_f32(res_hi_1), v1_hi_1);
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH + FP32_WIDTH, dp::f32_to_bf16(sum_hi_1));

            const auto res_raw_2 = dp::load_bf16_raw(res_vec.data() + i + (2 * BF16_WIDTH));
            const auto [res_lo_2, res_hi_2] = dp::split_bf16(res_raw_2);
            const auto v1_lo_2              = dp::load(vec1.data() + i + (2 * BF16_WIDTH));
            const auto v1_hi_2  = dp::load(vec1.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_2 = dp::add(dp::bf16_to_f32(res_lo_2), v1_lo_2);
            const auto sum_hi_2 = dp::add(dp::bf16_to_f32(res_hi_2), v1_hi_2);
            dp::store_bf16(res_vec.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_2));
            dp::store_bf16(
                res_vec.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_2));

            const auto res_raw_3 = dp::load_bf16_raw(res_vec.data() + i + (3 * BF16_WIDTH));
            const auto [res_lo_3, res_hi_3] = dp::split_bf16(res_raw_3);
            const auto v1_lo_3              = dp::load(vec1.data() + i + (3 * BF16_WIDTH));
            const auto v1_hi_3  = dp::load(vec1.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH);
            const auto sum_lo_3 = dp::add(dp::bf16_to_f32(res_lo_3), v1_lo_3);
            const auto sum_hi_3 = dp::add(dp::bf16_to_f32(res_hi_3), v1_hi_3);
            dp::store_bf16(res_vec.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(sum_lo_3));
            dp::store_bf16(
                res_vec.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                dp::f32_to_bf16(sum_hi_3));
        }

        const std::size_t BLOCK2 = BF16_WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto res_raw_0            = dp::load_bf16_raw(res_vec.data() + i);
            const auto [res_lo_0, res_hi_0] = dp::split_bf16(res_raw_0);
            const auto v1_lo_0              = dp::load(vec1.data() + i);
            const auto v1_hi_0              = dp::load(vec1.data() + i + FP32_WIDTH);
            const auto sum_lo_0             = dp::add(dp::bf16_to_f32(res_lo_0), v1_lo_0);
            const auto sum_hi_0             = dp::add(dp::bf16_to_f32(res_hi_0), v1_hi_0);
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo_0));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi_0));

            const auto res_raw_1            = dp::load_bf16_raw(res_vec.data() + i + BF16_WIDTH);
            const auto [res_lo_1, res_hi_1] = dp::split_bf16(res_raw_1);
            const auto v1_lo_1              = dp::load(vec1.data() + i + BF16_WIDTH);
            const auto v1_hi_1              = dp::load(vec1.data() + i + BF16_WIDTH + FP32_WIDTH);
            const auto sum_lo_1             = dp::add(dp::bf16_to_f32(res_lo_1), v1_lo_1);
            const auto sum_hi_1             = dp::add(dp::bf16_to_f32(res_hi_1), v1_hi_1);
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH, dp::f32_to_bf16(sum_lo_1));
            dp::store_bf16(res_vec.data() + i + BF16_WIDTH + FP32_WIDTH, dp::f32_to_bf16(sum_hi_1));
        }

        for (; i + BF16_WIDTH <= size; i += BF16_WIDTH)
        {
            const auto res_raw          = dp::load_bf16_raw(res_vec.data() + i);
            const auto [res_lo, res_hi] = dp::split_bf16(res_raw);
            const auto v1_lo            = dp::load(vec1.data() + i);
            const auto v1_hi            = dp::load(vec1.data() + i + FP32_WIDTH);
            const auto sum_lo           = dp::add(dp::bf16_to_f32(res_lo), v1_lo);
            const auto sum_hi           = dp::add(dp::bf16_to_f32(res_hi), v1_hi);
            dp::store_bf16(res_vec.data() + i, dp::f32_to_bf16(sum_lo));
            dp::store_bf16(res_vec.data() + i + FP32_WIDTH, dp::f32_to_bf16(sum_hi));
        }

        for (; i < size; ++i)
        {
            res_vec[i] = static_cast<__bf16>(static_cast<float>(res_vec[i]) + vec1[i]);
        }
    }
    /**
     * @brief Up-convert a bf16 array to fp32 elementwise.
     *
     * @param bf16_arr Source bf16 buffer
     * @param fp32_arr Destination fp32 buffer; must be at least @c bf16_arr.size() elements long
     */
    inline void bf16_to_fp32(std::span<const __bf16> bf16_arr, std::span<float> fp32_arr) noexcept
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = bf16_arr.size();
        std::size_t i          = 0;

        const std::size_t BF16_WIDTH = dp::BF16_LANE_WIDTH;
        const std::size_t FP32_WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = BF16_WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            for (std::size_t k = 0; k < 8; ++k)
            {
                const auto raw      = dp::load_bf16_raw(bf16_arr.data() + i + (k * BF16_WIDTH));
                const auto [lo, hi] = dp::split_bf16(raw);
                const auto fp32_lo  = dp::bf16_to_f32(lo);
                const auto fp32_hi  = dp::bf16_to_f32(hi);
                dp::store(fp32_arr.data() + i + (k * BF16_WIDTH), fp32_lo);
                dp::store(fp32_arr.data() + i + (k * BF16_WIDTH) + FP32_WIDTH, fp32_hi);
            }
        }

        const std::size_t BLOCK4 = BF16_WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            for (std::size_t k = 0; k < 4; ++k)
            {
                const auto raw      = dp::load_bf16_raw(bf16_arr.data() + i + (k * BF16_WIDTH));
                const auto [lo, hi] = dp::split_bf16(raw);
                const auto fp32_lo  = dp::bf16_to_f32(lo);
                const auto fp32_hi  = dp::bf16_to_f32(hi);
                dp::store(fp32_arr.data() + i + (k * BF16_WIDTH), fp32_lo);
                dp::store(fp32_arr.data() + i + (k * BF16_WIDTH) + FP32_WIDTH, fp32_hi);
            }
        }

        const std::size_t BLOCK2 = BF16_WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            for (std::size_t k = 0; k < 2; ++k)
            {
                const auto raw      = dp::load_bf16_raw(bf16_arr.data() + i + (k * BF16_WIDTH));
                const auto [lo, hi] = dp::split_bf16(raw);
                const auto fp32_lo  = dp::bf16_to_f32(lo);
                const auto fp32_hi  = dp::bf16_to_f32(hi);
                dp::store(fp32_arr.data() + i + (k * BF16_WIDTH), fp32_lo);
                dp::store(fp32_arr.data() + i + (k * BF16_WIDTH) + FP32_WIDTH, fp32_hi);
            }
        }

        for (; i + BF16_WIDTH <= size; i += BF16_WIDTH)
        {
            const auto raw      = dp::load_bf16_raw(bf16_arr.data() + i);
            const auto [lo, hi] = dp::split_bf16(raw);
            const auto fp32_lo  = dp::bf16_to_f32(lo);
            const auto fp32_hi  = dp::bf16_to_f32(hi);
            dp::store(fp32_arr.data() + i, fp32_lo);
            dp::store(fp32_arr.data() + i + FP32_WIDTH, fp32_hi);
        }

        for (; i < size; ++i) { fp32_arr[i] = static_cast<float>(bf16_arr[i]); }
    }

    /**
     * @brief Dot product of two fp32 vectors: @c sum(vec1[i] * vec2[i]) .
     *
     * Uses eight independent accumulators to hide FMA latency, then a tree-add
     * collapse plus a scalar tail.
     *
     * @param vec1 Left operand
     * @param vec2 Right operand (same length as @c vec1 )
     * @return The dot product as @c float .
     */
    inline auto
    elementwise_multiply_reduce(std::span<const float> vec1, std::span<const float> vec2) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = vec1.size();
        std::size_t i          = 0;

        const std::size_t WIDTH = dp::FP32_LANE_WIDTH;

        auto acc0 = dp::zero();
        auto acc1 = dp::zero();
        auto acc2 = dp::zero();
        auto acc3 = dp::zero();
        auto acc4 = dp::zero();
        auto acc5 = dp::zero();
        auto acc6 = dp::zero();
        auto acc7 = dp::zero();

        const std::size_t BLOCK8 = WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto mul_0   = dp::mul(data1_0, data2_0);
            acc0               = dp::add(acc0, mul_0);

            const auto data1_1 = dp::load(vec1.data() + i + WIDTH);
            const auto data2_1 = dp::load(vec2.data() + i + WIDTH);
            const auto mul_1   = dp::mul(data1_1, data2_1);
            acc1               = dp::add(acc1, mul_1);

            const auto data1_2 = dp::load(vec1.data() + i + (2 * WIDTH));
            const auto data2_2 = dp::load(vec2.data() + i + (2 * WIDTH));
            const auto mul_2   = dp::mul(data1_2, data2_2);
            acc2               = dp::add(acc2, mul_2);

            const auto data1_3 = dp::load(vec1.data() + i + (3 * WIDTH));
            const auto data2_3 = dp::load(vec2.data() + i + (3 * WIDTH));
            const auto mul_3   = dp::mul(data1_3, data2_3);
            acc3               = dp::add(acc3, mul_3);

            const auto data1_4 = dp::load(vec1.data() + i + (4 * WIDTH));
            const auto data2_4 = dp::load(vec2.data() + i + (4 * WIDTH));
            const auto mul_4   = dp::mul(data1_4, data2_4);
            acc4               = dp::add(acc4, mul_4);

            const auto data1_5 = dp::load(vec1.data() + i + (5 * WIDTH));
            const auto data2_5 = dp::load(vec2.data() + i + (5 * WIDTH));
            const auto mul_5   = dp::mul(data1_5, data2_5);
            acc5               = dp::add(acc5, mul_5);

            const auto data1_6 = dp::load(vec1.data() + i + (6 * WIDTH));
            const auto data2_6 = dp::load(vec2.data() + i + (6 * WIDTH));
            const auto mul_6   = dp::mul(data1_6, data2_6);
            acc6               = dp::add(acc6, mul_6);

            const auto data1_7 = dp::load(vec1.data() + i + (7 * WIDTH));
            const auto data2_7 = dp::load(vec2.data() + i + (7 * WIDTH));
            const auto mul_7   = dp::mul(data1_7, data2_7);
            acc7               = dp::add(acc7, mul_7);
        }

        acc0 = dp::add(acc0, acc1);
        acc2 = dp::add(acc2, acc3);
        acc4 = dp::add(acc4, acc5);
        acc6 = dp::add(acc6, acc7);

        acc0 = dp::add(acc0, acc2);
        acc4 = dp::add(acc4, acc6);

        acc0 = dp::add(acc0, acc4);

        const std::size_t BLOCK4 = WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto mul_0   = dp::mul(data1_0, data2_0);
            acc0               = dp::add(acc0, mul_0);

            const auto data1_1 = dp::load(vec1.data() + i + WIDTH);
            const auto data2_1 = dp::load(vec2.data() + i + WIDTH);
            const auto mul_1   = dp::mul(data1_1, data2_1);
            acc0               = dp::add(acc0, mul_1);

            const auto data1_2 = dp::load(vec1.data() + i + (2 * WIDTH));
            const auto data2_2 = dp::load(vec2.data() + i + (2 * WIDTH));
            const auto mul_2   = dp::mul(data1_2, data2_2);
            acc0               = dp::add(acc0, mul_2);

            const auto data1_3 = dp::load(vec1.data() + i + (3 * WIDTH));
            const auto data2_3 = dp::load(vec2.data() + i + (3 * WIDTH));
            const auto mul_3   = dp::mul(data1_3, data2_3);
            acc0               = dp::add(acc0, mul_3);
        }

        const std::size_t BLOCK2 = WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto mul_0   = dp::mul(data1_0, data2_0);
            acc0               = dp::add(acc0, mul_0);

            const auto data1_1 = dp::load(vec1.data() + i + WIDTH);
            const auto data2_1 = dp::load(vec2.data() + i + WIDTH);
            const auto mul_1   = dp::mul(data1_1, data2_1);
            acc0               = dp::add(acc0, mul_1);
        }

        for (; i + WIDTH <= size; i += WIDTH)
        {
            const auto data1_0 = dp::load(vec1.data() + i);
            const auto data2_0 = dp::load(vec2.data() + i);
            const auto mul_0   = dp::mul(data1_0, data2_0);
            acc0               = dp::add(acc0, mul_0);
        }

        float sum = dp::reduce_add(acc0);

        for (; i < size; ++i) { sum += vec1[i] * vec2[i]; }

        return sum;
    }

    /**
     * @brief Dot product of two bf16 vectors, accumulated in fp32 and returned as @c float .
     *
     * The bf16 lanes are up-cast to fp32 before each multiply-add, so the
     * accumulator has fp32 precision throughout.
     *
     * @param vec1 Left operand
     * @param vec2 Right operand (same length as @c vec1 )
     * @return The dot product as @c float .
     */
    inline auto
    elementwise_multiply_reduce(std::span<const __bf16> vec1, std::span<const __bf16> vec2) noexcept
        -> float
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = vec1.size();
        std::size_t i          = 0;

        const std::size_t WIDTH = dp::BF16_LANE_WIDTH; // 32

        auto acc0 = dp::zero();
        auto acc1 = dp::zero();
        auto acc2 = dp::zero();
        auto acc3 = dp::zero();
        auto acc4 = dp::zero();
        auto acc5 = dp::zero();
        auto acc6 = dp::zero();
        auto acc7 = dp::zero();

        const std::size_t BLOCK8 = WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto raw1_0             = dp::load_bf16_raw(vec1.data() + i);
            const auto raw2_0             = dp::load_bf16_raw(vec2.data() + i);
            const auto [v1_lo_0, v1_hi_0] = dp::split_bf16(raw1_0);
            const auto [v2_lo_0, v2_hi_0] = dp::split_bf16(raw2_0);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_0), dp::bf16_to_f32(v2_lo_0)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_0), dp::bf16_to_f32(v2_hi_0)));

            const auto raw1_1             = dp::load_bf16_raw(vec1.data() + i + WIDTH);
            const auto raw2_1             = dp::load_bf16_raw(vec2.data() + i + WIDTH);
            const auto [v1_lo_1, v1_hi_1] = dp::split_bf16(raw1_1);
            const auto [v2_lo_1, v2_hi_1] = dp::split_bf16(raw2_1);
            acc1 = dp::add(acc1, dp::mul(dp::bf16_to_f32(v1_lo_1), dp::bf16_to_f32(v2_lo_1)));
            acc1 = dp::add(acc1, dp::mul(dp::bf16_to_f32(v1_hi_1), dp::bf16_to_f32(v2_hi_1)));

            const auto raw1_2             = dp::load_bf16_raw(vec1.data() + i + (2 * WIDTH));
            const auto raw2_2             = dp::load_bf16_raw(vec2.data() + i + (2 * WIDTH));
            const auto [v1_lo_2, v1_hi_2] = dp::split_bf16(raw1_2);
            const auto [v2_lo_2, v2_hi_2] = dp::split_bf16(raw2_2);
            acc2 = dp::add(acc2, dp::mul(dp::bf16_to_f32(v1_lo_2), dp::bf16_to_f32(v2_lo_2)));
            acc2 = dp::add(acc2, dp::mul(dp::bf16_to_f32(v1_hi_2), dp::bf16_to_f32(v2_hi_2)));

            const auto raw1_3             = dp::load_bf16_raw(vec1.data() + i + (3 * WIDTH));
            const auto raw2_3             = dp::load_bf16_raw(vec2.data() + i + (3 * WIDTH));
            const auto [v1_lo_3, v1_hi_3] = dp::split_bf16(raw1_3);
            const auto [v2_lo_3, v2_hi_3] = dp::split_bf16(raw2_3);
            acc3 = dp::add(acc3, dp::mul(dp::bf16_to_f32(v1_lo_3), dp::bf16_to_f32(v2_lo_3)));
            acc3 = dp::add(acc3, dp::mul(dp::bf16_to_f32(v1_hi_3), dp::bf16_to_f32(v2_hi_3)));

            const auto raw1_4             = dp::load_bf16_raw(vec1.data() + i + (4 * WIDTH));
            const auto raw2_4             = dp::load_bf16_raw(vec2.data() + i + (4 * WIDTH));
            const auto [v1_lo_4, v1_hi_4] = dp::split_bf16(raw1_4);
            const auto [v2_lo_4, v2_hi_4] = dp::split_bf16(raw2_4);
            acc4 = dp::add(acc4, dp::mul(dp::bf16_to_f32(v1_lo_4), dp::bf16_to_f32(v2_lo_4)));
            acc4 = dp::add(acc4, dp::mul(dp::bf16_to_f32(v1_hi_4), dp::bf16_to_f32(v2_hi_4)));

            const auto raw1_5             = dp::load_bf16_raw(vec1.data() + i + (5 * WIDTH));
            const auto raw2_5             = dp::load_bf16_raw(vec2.data() + i + (5 * WIDTH));
            const auto [v1_lo_5, v1_hi_5] = dp::split_bf16(raw1_5);
            const auto [v2_lo_5, v2_hi_5] = dp::split_bf16(raw2_5);
            acc5 = dp::add(acc5, dp::mul(dp::bf16_to_f32(v1_lo_5), dp::bf16_to_f32(v2_lo_5)));
            acc5 = dp::add(acc5, dp::mul(dp::bf16_to_f32(v1_hi_5), dp::bf16_to_f32(v2_hi_5)));

            const auto raw1_6             = dp::load_bf16_raw(vec1.data() + i + (6 * WIDTH));
            const auto raw2_6             = dp::load_bf16_raw(vec2.data() + i + (6 * WIDTH));
            const auto [v1_lo_6, v1_hi_6] = dp::split_bf16(raw1_6);
            const auto [v2_lo_6, v2_hi_6] = dp::split_bf16(raw2_6);
            acc6 = dp::add(acc6, dp::mul(dp::bf16_to_f32(v1_lo_6), dp::bf16_to_f32(v2_lo_6)));
            acc6 = dp::add(acc6, dp::mul(dp::bf16_to_f32(v1_hi_6), dp::bf16_to_f32(v2_hi_6)));

            const auto raw1_7             = dp::load_bf16_raw(vec1.data() + i + (7 * WIDTH));
            const auto raw2_7             = dp::load_bf16_raw(vec2.data() + i + (7 * WIDTH));
            const auto [v1_lo_7, v1_hi_7] = dp::split_bf16(raw1_7);
            const auto [v2_lo_7, v2_hi_7] = dp::split_bf16(raw2_7);
            acc7 = dp::add(acc7, dp::mul(dp::bf16_to_f32(v1_lo_7), dp::bf16_to_f32(v2_lo_7)));
            acc7 = dp::add(acc7, dp::mul(dp::bf16_to_f32(v1_hi_7), dp::bf16_to_f32(v2_hi_7)));
        }

        acc0 = dp::add(acc0, acc1);
        acc2 = dp::add(acc2, acc3);
        acc4 = dp::add(acc4, acc5);
        acc6 = dp::add(acc6, acc7);
        acc0 = dp::add(acc0, acc2);
        acc4 = dp::add(acc4, acc6);
        acc0 = dp::add(acc0, acc4);

        const std::size_t BLOCK4 = WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto raw1_0             = dp::load_bf16_raw(vec1.data() + i);
            const auto raw2_0             = dp::load_bf16_raw(vec2.data() + i);
            const auto [v1_lo_0, v1_hi_0] = dp::split_bf16(raw1_0);
            const auto [v2_lo_0, v2_hi_0] = dp::split_bf16(raw2_0);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_0), dp::bf16_to_f32(v2_lo_0)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_0), dp::bf16_to_f32(v2_hi_0)));

            const auto raw1_1             = dp::load_bf16_raw(vec1.data() + i + WIDTH);
            const auto raw2_1             = dp::load_bf16_raw(vec2.data() + i + WIDTH);
            const auto [v1_lo_1, v1_hi_1] = dp::split_bf16(raw1_1);
            const auto [v2_lo_1, v2_hi_1] = dp::split_bf16(raw2_1);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_1), dp::bf16_to_f32(v2_lo_1)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_1), dp::bf16_to_f32(v2_hi_1)));

            const auto raw1_2             = dp::load_bf16_raw(vec1.data() + i + (2 * WIDTH));
            const auto raw2_2             = dp::load_bf16_raw(vec2.data() + i + (2 * WIDTH));
            const auto [v1_lo_2, v1_hi_2] = dp::split_bf16(raw1_2);
            const auto [v2_lo_2, v2_hi_2] = dp::split_bf16(raw2_2);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_2), dp::bf16_to_f32(v2_lo_2)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_2), dp::bf16_to_f32(v2_hi_2)));

            const auto raw1_3             = dp::load_bf16_raw(vec1.data() + i + (3 * WIDTH));
            const auto raw2_3             = dp::load_bf16_raw(vec2.data() + i + (3 * WIDTH));
            const auto [v1_lo_3, v1_hi_3] = dp::split_bf16(raw1_3);
            const auto [v2_lo_3, v2_hi_3] = dp::split_bf16(raw2_3);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_3), dp::bf16_to_f32(v2_lo_3)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_3), dp::bf16_to_f32(v2_hi_3)));
        }

        const std::size_t BLOCK2 = WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto raw1_0             = dp::load_bf16_raw(vec1.data() + i);
            const auto raw2_0             = dp::load_bf16_raw(vec2.data() + i);
            const auto [v1_lo_0, v1_hi_0] = dp::split_bf16(raw1_0);
            const auto [v2_lo_0, v2_hi_0] = dp::split_bf16(raw2_0);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_0), dp::bf16_to_f32(v2_lo_0)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_0), dp::bf16_to_f32(v2_hi_0)));

            const auto raw1_1             = dp::load_bf16_raw(vec1.data() + i + WIDTH);
            const auto raw2_1             = dp::load_bf16_raw(vec2.data() + i + WIDTH);
            const auto [v1_lo_1, v1_hi_1] = dp::split_bf16(raw1_1);
            const auto [v2_lo_1, v2_hi_1] = dp::split_bf16(raw2_1);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo_1), dp::bf16_to_f32(v2_lo_1)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi_1), dp::bf16_to_f32(v2_hi_1)));
        }

        for (; i + WIDTH <= size; i += WIDTH)
        {
            const auto raw1           = dp::load_bf16_raw(vec1.data() + i);
            const auto raw2           = dp::load_bf16_raw(vec2.data() + i);
            const auto [v1_lo, v1_hi] = dp::split_bf16(raw1);
            const auto [v2_lo, v2_hi] = dp::split_bf16(raw2);
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_lo), dp::bf16_to_f32(v2_lo)));
            acc0 = dp::add(acc0, dp::mul(dp::bf16_to_f32(v1_hi), dp::bf16_to_f32(v2_hi)));
        }

        float sum = dp::reduce_add(acc0);

        for (; i < size; ++i) { sum += static_cast<float>(vec1[i]) * static_cast<float>(vec2[i]); }

        return sum;
    }
    /**
     * @brief OpenMP-parallel in-place scale: @c data[i] *= scale_val (fp32).
     *
     * @param data Buffer to scale in place
     * @param scale_val Scalar multiplier broadcast across all lanes
     */
    inline void scale_parallel(std::span<float> data, const float scale_val) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = data.size();

        const std::size_t WIDTH  = dp::FP32_LANE_WIDTH;
        const std::size_t BLOCK8 = WIDTH * 8;
        const std::size_t BLOCK4 = WIDTH * 4;
        const std::size_t BLOCK2 = WIDTH * 2;

        const std::size_t limit8 = size - (size % BLOCK8);
        const std::size_t limit4 = limit8 + (((size - limit8) / BLOCK4) * BLOCK4);
        const std::size_t limit2 = limit4 + (((size - limit4) / BLOCK2) * BLOCK2);
        const std::size_t limit1 = limit2 + (((size - limit2) / WIDTH) * WIDTH);

        const auto scale_vec = dp::set1(scale_val);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
#pragma omp for
            for (std::size_t i = 0; i < limit8; i += BLOCK8)
            {
                const auto data_0 = dp::load(data.data() + i + (0 * WIDTH));
                const auto res_0  = dp::mul(data_0, scale_vec);
                dp::store(data.data() + i + (0 * WIDTH), res_0);

                const auto data_1 = dp::load(data.data() + i + (1 * WIDTH));
                const auto res_1  = dp::mul(data_1, scale_vec);
                dp::store(data.data() + i + (1 * WIDTH), res_1);

                const auto data_2 = dp::load(data.data() + i + (2 * WIDTH));
                const auto res_2  = dp::mul(data_2, scale_vec);
                dp::store(data.data() + i + (2 * WIDTH), res_2);

                const auto data_3 = dp::load(data.data() + i + (3 * WIDTH));
                const auto res_3  = dp::mul(data_3, scale_vec);
                dp::store(data.data() + i + (3 * WIDTH), res_3);

                const auto data_4 = dp::load(data.data() + i + (4 * WIDTH));
                const auto res_4  = dp::mul(data_4, scale_vec);
                dp::store(data.data() + i + (4 * WIDTH), res_4);

                const auto data_5 = dp::load(data.data() + i + (5 * WIDTH));
                const auto res_5  = dp::mul(data_5, scale_vec);
                dp::store(data.data() + i + (5 * WIDTH), res_5);

                const auto data_6 = dp::load(data.data() + i + (6 * WIDTH));
                const auto res_6  = dp::mul(data_6, scale_vec);
                dp::store(data.data() + i + (6 * WIDTH), res_6);

                const auto data_7 = dp::load(data.data() + i + (7 * WIDTH));
                const auto res_7  = dp::mul(data_7, scale_vec);
                dp::store(data.data() + i + (7 * WIDTH), res_7);
            }

#pragma omp for
            for (std::size_t i = limit8; i < limit4; i += BLOCK4)
            {
                const auto data_0 = dp::load(data.data() + i + (0 * WIDTH));
                const auto res_0  = dp::mul(data_0, scale_vec);
                dp::store(data.data() + i + (0 * WIDTH), res_0);

                const auto data_1 = dp::load(data.data() + i + (1 * WIDTH));
                const auto res_1  = dp::mul(data_1, scale_vec);
                dp::store(data.data() + i + (1 * WIDTH), res_1);

                const auto data_2 = dp::load(data.data() + i + (2 * WIDTH));
                const auto res_2  = dp::mul(data_2, scale_vec);
                dp::store(data.data() + i + (2 * WIDTH), res_2);

                const auto data_3 = dp::load(data.data() + i + (3 * WIDTH));
                const auto res_3  = dp::mul(data_3, scale_vec);
                dp::store(data.data() + i + (3 * WIDTH), res_3);
            }

#pragma omp for
            for (std::size_t i = limit4; i < limit2; i += BLOCK2)
            {
                const auto data_0 = dp::load(data.data() + i + (0 * WIDTH));
                const auto res_0  = dp::mul(data_0, scale_vec);
                dp::store(data.data() + i + (0 * WIDTH), res_0);

                const auto data_1 = dp::load(data.data() + i + (1 * WIDTH));
                const auto res_1  = dp::mul(data_1, scale_vec);
                dp::store(data.data() + i + (1 * WIDTH), res_1);
            }

#pragma omp for
            for (std::size_t i = limit2; i < limit1; i += WIDTH)
            {
                const auto vec = dp::load(data.data() + i);
                const auto res = dp::mul(vec, scale_vec);

                dp::store(data.data() + i, res);
            }

#pragma omp for
            for (std::size_t i = limit1; i < size; ++i) { data[i] *= scale_val; }
        }
    }
    /**
     * @brief OpenMP-parallel in-place scale: @c data[i] *= scale_val (bf16).
     *
     * Each lane is up-cast to fp32 for the multiply and down-cast back to bf16
     * on store.
     *
     * @param data bf16 buffer to scale in place
     * @param scale_val Scalar multiplier broadcast across all lanes
     */
    inline void scale_parallel(std::span<__bf16> data, const float scale_val) noexcept
    {
        using dp = simd::dispatch::default_bf16_ops;

        const std::size_t size = data.size();

        const std::size_t BF16_WIDTH = dp::BF16_LANE_WIDTH;
        const std::size_t FP32_WIDTH = dp::FP32_LANE_WIDTH;

        const std::size_t BLOCK8 = BF16_WIDTH * 8;
        const std::size_t BLOCK4 = BF16_WIDTH * 4;
        const std::size_t BLOCK2 = BF16_WIDTH * 2;

        const std::size_t limit8 = size - (size % BLOCK8);
        const std::size_t limit4 = limit8 + (((size - limit8) / BLOCK4) * BLOCK4);
        const std::size_t limit2 = limit4 + (((size - limit4) / BLOCK2) * BLOCK2);
        const std::size_t limit1 = limit2 + (((size - limit2) / BF16_WIDTH) * BF16_WIDTH);

        const auto scale_vec = dp::set1(scale_val);

#pragma omp parallel num_threads(model_planner::max_threads)
        {
#pragma omp for
            for (std::size_t i = 0; i < limit8; i += BLOCK8)
            {
                const auto raw_0        = dp::load_bf16_raw(data.data() + i + (0 * BF16_WIDTH));
                const auto [lo_0, hi_0] = dp::split_bf16(raw_0);
                const auto lo_fp32_0    = dp::mul(dp::bf16_to_f32(lo_0), scale_vec);
                const auto hi_fp32_0    = dp::mul(dp::bf16_to_f32(hi_0), scale_vec);
                dp::store_bf16(data.data() + i + (0 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_0));
                dp::store_bf16(
                    data.data() + i + (0 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_0));

                const auto raw_1        = dp::load_bf16_raw(data.data() + i + (1 * BF16_WIDTH));
                const auto [lo_1, hi_1] = dp::split_bf16(raw_1);
                const auto lo_fp32_1    = dp::mul(dp::bf16_to_f32(lo_1), scale_vec);
                const auto hi_fp32_1    = dp::mul(dp::bf16_to_f32(hi_1), scale_vec);
                dp::store_bf16(data.data() + i + (1 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_1));
                dp::store_bf16(
                    data.data() + i + (1 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_1));

                const auto raw_2        = dp::load_bf16_raw(data.data() + i + (2 * BF16_WIDTH));
                const auto [lo_2, hi_2] = dp::split_bf16(raw_2);
                const auto lo_fp32_2    = dp::mul(dp::bf16_to_f32(lo_2), scale_vec);
                const auto hi_fp32_2    = dp::mul(dp::bf16_to_f32(hi_2), scale_vec);
                dp::store_bf16(data.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_2));
                dp::store_bf16(
                    data.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_2));

                const auto raw_3        = dp::load_bf16_raw(data.data() + i + (3 * BF16_WIDTH));
                const auto [lo_3, hi_3] = dp::split_bf16(raw_3);
                const auto lo_fp32_3    = dp::mul(dp::bf16_to_f32(lo_3), scale_vec);
                const auto hi_fp32_3    = dp::mul(dp::bf16_to_f32(hi_3), scale_vec);
                dp::store_bf16(data.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_3));
                dp::store_bf16(
                    data.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_3));

                const auto raw_4        = dp::load_bf16_raw(data.data() + i + (4 * BF16_WIDTH));
                const auto [lo_4, hi_4] = dp::split_bf16(raw_4);
                const auto lo_fp32_4    = dp::mul(dp::bf16_to_f32(lo_4), scale_vec);
                const auto hi_fp32_4    = dp::mul(dp::bf16_to_f32(hi_4), scale_vec);
                dp::store_bf16(data.data() + i + (4 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_4));
                dp::store_bf16(
                    data.data() + i + (4 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_4));

                const auto raw_5        = dp::load_bf16_raw(data.data() + i + (5 * BF16_WIDTH));
                const auto [lo_5, hi_5] = dp::split_bf16(raw_5);
                const auto lo_fp32_5    = dp::mul(dp::bf16_to_f32(lo_5), scale_vec);
                const auto hi_fp32_5    = dp::mul(dp::bf16_to_f32(hi_5), scale_vec);
                dp::store_bf16(data.data() + i + (5 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_5));
                dp::store_bf16(
                    data.data() + i + (5 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_5));

                const auto raw_6        = dp::load_bf16_raw(data.data() + i + (6 * BF16_WIDTH));
                const auto [lo_6, hi_6] = dp::split_bf16(raw_6);
                const auto lo_fp32_6    = dp::mul(dp::bf16_to_f32(lo_6), scale_vec);
                const auto hi_fp32_6    = dp::mul(dp::bf16_to_f32(hi_6), scale_vec);
                dp::store_bf16(data.data() + i + (6 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_6));
                dp::store_bf16(
                    data.data() + i + (6 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_6));

                const auto raw_7        = dp::load_bf16_raw(data.data() + i + (7 * BF16_WIDTH));
                const auto [lo_7, hi_7] = dp::split_bf16(raw_7);
                const auto lo_fp32_7    = dp::mul(dp::bf16_to_f32(lo_7), scale_vec);
                const auto hi_fp32_7    = dp::mul(dp::bf16_to_f32(hi_7), scale_vec);
                dp::store_bf16(data.data() + i + (7 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_7));
                dp::store_bf16(
                    data.data() + i + (7 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_7));
            }

#pragma omp for
            for (std::size_t i = limit8; i < limit4; i += BLOCK4)
            {
                const auto raw_0        = dp::load_bf16_raw(data.data() + i + (0 * BF16_WIDTH));
                const auto [lo_0, hi_0] = dp::split_bf16(raw_0);
                const auto lo_fp32_0    = dp::mul(dp::bf16_to_f32(lo_0), scale_vec);
                const auto hi_fp32_0    = dp::mul(dp::bf16_to_f32(hi_0), scale_vec);
                dp::store_bf16(data.data() + i + (0 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_0));
                dp::store_bf16(
                    data.data() + i + (0 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_0));

                const auto raw_1        = dp::load_bf16_raw(data.data() + i + (1 * BF16_WIDTH));
                const auto [lo_1, hi_1] = dp::split_bf16(raw_1);
                const auto lo_fp32_1    = dp::mul(dp::bf16_to_f32(lo_1), scale_vec);
                const auto hi_fp32_1    = dp::mul(dp::bf16_to_f32(hi_1), scale_vec);
                dp::store_bf16(data.data() + i + (1 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_1));
                dp::store_bf16(
                    data.data() + i + (1 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_1));

                const auto raw_2        = dp::load_bf16_raw(data.data() + i + (2 * BF16_WIDTH));
                const auto [lo_2, hi_2] = dp::split_bf16(raw_2);
                const auto lo_fp32_2    = dp::mul(dp::bf16_to_f32(lo_2), scale_vec);
                const auto hi_fp32_2    = dp::mul(dp::bf16_to_f32(hi_2), scale_vec);
                dp::store_bf16(data.data() + i + (2 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_2));
                dp::store_bf16(
                    data.data() + i + (2 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_2));

                const auto raw_3        = dp::load_bf16_raw(data.data() + i + (3 * BF16_WIDTH));
                const auto [lo_3, hi_3] = dp::split_bf16(raw_3);
                const auto lo_fp32_3    = dp::mul(dp::bf16_to_f32(lo_3), scale_vec);
                const auto hi_fp32_3    = dp::mul(dp::bf16_to_f32(hi_3), scale_vec);
                dp::store_bf16(data.data() + i + (3 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_3));
                dp::store_bf16(
                    data.data() + i + (3 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_3));
            }

#pragma omp for
            for (std::size_t i = limit4; i < limit2; i += BLOCK2)
            {
                const auto raw_0        = dp::load_bf16_raw(data.data() + i + (0 * BF16_WIDTH));
                const auto [lo_0, hi_0] = dp::split_bf16(raw_0);
                const auto lo_fp32_0    = dp::mul(dp::bf16_to_f32(lo_0), scale_vec);
                const auto hi_fp32_0    = dp::mul(dp::bf16_to_f32(hi_0), scale_vec);
                dp::store_bf16(data.data() + i + (0 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_0));
                dp::store_bf16(
                    data.data() + i + (0 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_0));

                const auto raw_1        = dp::load_bf16_raw(data.data() + i + (1 * BF16_WIDTH));
                const auto [lo_1, hi_1] = dp::split_bf16(raw_1);
                const auto lo_fp32_1    = dp::mul(dp::bf16_to_f32(lo_1), scale_vec);
                const auto hi_fp32_1    = dp::mul(dp::bf16_to_f32(hi_1), scale_vec);
                dp::store_bf16(data.data() + i + (1 * BF16_WIDTH), dp::f32_to_bf16(lo_fp32_1));
                dp::store_bf16(
                    data.data() + i + (1 * BF16_WIDTH) + FP32_WIDTH,
                    dp::f32_to_bf16(hi_fp32_1));
            }

#pragma omp for
            for (std::size_t i = limit2; i < limit1; i += BF16_WIDTH)
            {
                const auto raw = dp::load_bf16_raw(data.data() + i);

                const auto [lo, hi] = dp::split_bf16(raw);

                const auto lo_fp32 = dp::mul(dp::bf16_to_f32(lo), scale_vec);
                const auto hi_fp32 = dp::mul(dp::bf16_to_f32(hi), scale_vec);

                dp::store_bf16(data.data() + i, dp::f32_to_bf16(lo_fp32));
                dp::store_bf16(data.data() + i + FP32_WIDTH, dp::f32_to_bf16(hi_fp32));
            }

#pragma omp for
            for (std::size_t i = limit1; i < size; ++i)
            {
                data[i] = dp::scalar_to_bf16(dp::scalar_to_float(data[i]) * scale_val);
            }
        }
    }

    inline auto accumulate(
        std::vector<tiled::row_row_major_numa_bf16>& output,
        const std::vector<tiled::row_row_major_numa_bf16>& input,
        configs::batch_config& batch) noexcept -> std::expected<void, status::error>
    {
        for (auto&& [a, b] : std::views::zip(output, input))
        {
            if (a.rows() != b.rows() || a.cols() != b.cols())
            {
                return status::error::construct(status::error_code::invalid_dimensions);
            }
        }
        auto total_padded_tokens  = batch.prompt_at(0).input_size();
        auto x_partition          = model_planner::partition::input_x_parts;
        auto core_x_partition     = model_planner::partition::core_tiling::sz_x_row_M;
        auto tokens_per_part      = ceil_divide(total_padded_tokens, x_partition);
        auto tokens_at_first_part = std::min(
            total_padded_tokens,
            core_x_partition * ceil_divide(tokens_per_part, core_x_partition));
        std::size_t tokens_at_last_part = tokens_at_first_part;
        if (x_partition > 1) { tokens_at_last_part = total_padded_tokens - tokens_at_first_part; }

        auto k_partition               = model_planner::partition::core_tiling::sz_cache_k_col_tile;
        auto active_tile_in_first_part = ceil_divide(tokens_per_part, k_partition);
        auto active_tile_in_last_part  = ceil_divide(tokens_at_last_part, k_partition);

        for (auto i = 0; i < output.size(); ++i)
        {
            auto actual_tiles = active_tile_in_first_part;
            if ((i % x_partition) != 0) { actual_tiles = active_tile_in_last_part; }
            auto tile_size = output[i].tile(0, 0).data_size();
            kernel::accumulate_parallel(
                std::span(output[i].data()).subspan(0, actual_tiles * tile_size),
                std::span(input[i].data()).subspan(0, actual_tiles * tile_size));
        }
        return {};
    }

    /**
     * @brief Elementwise @c span1[i] += span2[i] for int32 buffers (serial).
     *
     * Same BLOCK8/BLOCK4/BLOCK2/WIDTH unroll ladder as the fp32 kernels, using
     * @c _mm512_add_epi32 (NEON @c vaddq_s32 ) via the dispatcher. Wrap-around on
     * overflow follows the usual two's-complement int32 semantics. @c span1 must
     * be at least as long as @c span2 ; no bounds checking is performed.
     *
     * @param span1 Accumulator buffer (read-modify-write)
     * @param span2 Buffer to add
     */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

    inline void
    accumulate(std::span<std::int32_t> span1, std::span<const std::int32_t> span2) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = span1.size();
        std::size_t i          = 0;

        const std::size_t WIDTH = dp::INT32_LANE_WIDTH;

        constexpr std::size_t BLOCK8 = WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto acc_0 =
                dp::add_i32(dp::load_i32(span1.data() + i), dp::load_i32(span2.data() + i));
            dp::store_i32(span1.data() + i, acc_0);

            const auto acc_1 = dp::add_i32(
                dp::load_i32(span1.data() + i + WIDTH),
                dp::load_i32(span2.data() + i + WIDTH));
            dp::store_i32(span1.data() + i + WIDTH, acc_1);

            const auto acc_2 = dp::add_i32(
                dp::load_i32(span1.data() + i + (2 * WIDTH)),
                dp::load_i32(span2.data() + i + (2 * WIDTH)));
            dp::store_i32(span1.data() + i + (2 * WIDTH), acc_2);

            const auto acc_3 = dp::add_i32(
                dp::load_i32(span1.data() + i + (3 * WIDTH)),
                dp::load_i32(span2.data() + i + (3 * WIDTH)));
            dp::store_i32(span1.data() + i + (3 * WIDTH), acc_3);

            const auto acc_4 = dp::add_i32(
                dp::load_i32(span1.data() + i + (4 * WIDTH)),
                dp::load_i32(span2.data() + i + (4 * WIDTH)));
            dp::store_i32(span1.data() + i + (4 * WIDTH), acc_4);

            const auto acc_5 = dp::add_i32(
                dp::load_i32(span1.data() + i + (5 * WIDTH)),
                dp::load_i32(span2.data() + i + (5 * WIDTH)));
            dp::store_i32(span1.data() + i + (5 * WIDTH), acc_5);

            const auto acc_6 = dp::add_i32(
                dp::load_i32(span1.data() + i + (6 * WIDTH)),
                dp::load_i32(span2.data() + i + (6 * WIDTH)));
            dp::store_i32(span1.data() + i + (6 * WIDTH), acc_6);

            const auto acc_7 = dp::add_i32(
                dp::load_i32(span1.data() + i + (7 * WIDTH)),
                dp::load_i32(span2.data() + i + (7 * WIDTH)));
            dp::store_i32(span1.data() + i + (7 * WIDTH), acc_7);
        }

        constexpr std::size_t BLOCK4 = WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto acc_0 =
                dp::add_i32(dp::load_i32(span1.data() + i), dp::load_i32(span2.data() + i));
            dp::store_i32(span1.data() + i, acc_0);

            const auto acc_1 = dp::add_i32(
                dp::load_i32(span1.data() + i + WIDTH),
                dp::load_i32(span2.data() + i + WIDTH));
            dp::store_i32(span1.data() + i + WIDTH, acc_1);

            const auto acc_2 = dp::add_i32(
                dp::load_i32(span1.data() + i + (2 * WIDTH)),
                dp::load_i32(span2.data() + i + (2 * WIDTH)));
            dp::store_i32(span1.data() + i + (2 * WIDTH), acc_2);

            const auto acc_3 = dp::add_i32(
                dp::load_i32(span1.data() + i + (3 * WIDTH)),
                dp::load_i32(span2.data() + i + (3 * WIDTH)));
            dp::store_i32(span1.data() + i + (3 * WIDTH), acc_3);
        }

        constexpr std::size_t BLOCK2 = WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto acc_0 =
                dp::add_i32(dp::load_i32(span1.data() + i), dp::load_i32(span2.data() + i));
            dp::store_i32(span1.data() + i, acc_0);

            const auto acc_1 = dp::add_i32(
                dp::load_i32(span1.data() + i + WIDTH),
                dp::load_i32(span2.data() + i + WIDTH));
            dp::store_i32(span1.data() + i + WIDTH, acc_1);
        }

        for (; i + WIDTH <= size; i += WIDTH)
        {
            const auto acc =
                dp::add_i32(dp::load_i32(span1.data() + i), dp::load_i32(span2.data() + i));
            dp::store_i32(span1.data() + i, acc);
        }

        for (; i < size; ++i) { span1[i] += span2[i]; }
    }

    /**
     * @brief Sum @p count int32 partial buffers element-wise over the index
     *        range [@p begin, @p end) into @p out.
     *
     * Every @c srcs[k] points to a buffer of identical length; @c out[i] becomes
     * @c sum_k srcs[k][i]. @p out may alias @c srcs[0]. This is the per-core
     * worker for a fan-in reduction (e.g. collapsing the NUMA-partitioned GEMM
     * partials of a down-projection): callers slice the element range across
     * cores so each element is written exactly once after a single streaming
     * pass over all @p count sources. Total traffic is @c count*n reads +
     * @c n writes regardless of @p count, versus a binary tree whose critical
     * path rereads the full buffer @c log2(count) times while half the cores sit
     * idle. The four independent accumulators give load/add ILP on a kernel that
     * is otherwise memory-bandwidth bound.
     *
     * @param out   Destination buffer (may alias @c srcs[0])
     * @param srcs  Array of @p count pointers to the partial buffers
     * @param count Number of partial buffers (>= 1)
     * @param begin First element index this call reduces (inclusive)
     * @param end   One past the last element index this call reduces
     */
    inline void accumulate_partials_range(
        std::int32_t* out,
        const std::int32_t* const* srcs,
        std::size_t count,
        std::size_t begin,
        std::size_t end) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        constexpr std::size_t WIDTH  = dp::INT32_LANE_WIDTH;
        constexpr std::size_t BLOCK4 = WIDTH * 4;

        const std::int32_t* s0 = srcs[0];
        std::size_t i          = begin;

        for (; i + BLOCK4 <= end; i += BLOCK4)
        {
            auto a0 = dp::load_i32(s0 + i);
            auto a1 = dp::load_i32(s0 + i + WIDTH);
            auto a2 = dp::load_i32(s0 + i + (2 * WIDTH));
            auto a3 = dp::load_i32(s0 + i + (3 * WIDTH));
            for (std::size_t k = 1; k < count; ++k)
            {
                const std::int32_t* sk = srcs[k];
                a0                     = dp::add_i32(a0, dp::load_i32(sk + i));
                a1                     = dp::add_i32(a1, dp::load_i32(sk + i + WIDTH));
                a2                     = dp::add_i32(a2, dp::load_i32(sk + i + (2 * WIDTH)));
                a3                     = dp::add_i32(a3, dp::load_i32(sk + i + (3 * WIDTH)));
            }
            dp::store_i32(out + i, a0);
            dp::store_i32(out + i + WIDTH, a1);
            dp::store_i32(out + i + (2 * WIDTH), a2);
            dp::store_i32(out + i + (3 * WIDTH), a3);
        }

        for (; i + WIDTH <= end; i += WIDTH)
        {
            auto acc = dp::load_i32(s0 + i);
            for (std::size_t k = 1; k < count; ++k)
            {
                acc = dp::add_i32(acc, dp::load_i32(srcs[k] + i));
            }
            dp::store_i32(out + i, acc);
        }

        for (; i < end; ++i)
        {
            std::int32_t acc = s0[i];
            for (std::size_t k = 1; k < count; ++k) { acc += srcs[k][i]; }
            out[i] = acc;
        }
    }

    /**
     * @brief Convenience wrapper around @ref accumulate_partials_range that
     *        assigns thread @p thread_id its even slice of @p total_elems.
     *
     * Call once per OpenMP thread inside the parallel region. The slices tile
     * @c [0, total_elems) exactly and disjointly, so the SIMD stores of one
     * thread never overlap another's range (no false sharing of written lines
     * beyond a single boundary cache line). @p out may alias @c srcs[0].
     */
    inline void accumulate_partials_slice(
        std::int32_t* out,
        const std::int32_t* const* srcs,
        std::size_t count,
        std::size_t total_elems,
        std::size_t thread_id,
        std::size_t num_threads) noexcept
    {
        const std::size_t begin = (total_elems * thread_id) / num_threads;
        const std::size_t end   = (total_elems * (thread_id + 1)) / num_threads;
        accumulate_partials_range(out, srcs, count, begin, end);
    }

    inline void copy(std::span<std::int32_t> span1, std::span<const std::int32_t> span2) noexcept
    {
        using dp = simd::dispatch::default_fp32_ops;

        const std::size_t size = span1.size();
        std::size_t i          = 0;

        constexpr std::size_t WIDTH = dp::INT32_LANE_WIDTH;

        constexpr std::size_t BLOCK8 = WIDTH * 8;
        for (; i + BLOCK8 <= size; i += BLOCK8)
        {
            const auto acc_0 = dp::load_i32(span2.data() + i);
            dp::store_i32(span1.data() + i, acc_0);

            const auto acc_1 = dp::load_i32(span2.data() + i + WIDTH);
            dp::store_i32(span1.data() + i + WIDTH, acc_1);

            const auto acc_2 = dp::load_i32(span2.data() + i + (2 * WIDTH));
            dp::store_i32(span1.data() + i + (2 * WIDTH), acc_2);

            const auto acc_3 = dp::load_i32(span2.data() + i + (3 * WIDTH));
            dp::store_i32(span1.data() + i + (3 * WIDTH), acc_3);

            const auto acc_4 = dp::load_i32(span2.data() + i + (4 * WIDTH));
            dp::store_i32(span1.data() + i + (4 * WIDTH), acc_4);

            const auto acc_5 = dp::load_i32(span2.data() + i + (5 * WIDTH));
            dp::store_i32(span1.data() + i + (5 * WIDTH), acc_5);

            const auto acc_6 = dp::load_i32(span2.data() + i + (6 * WIDTH));
            dp::store_i32(span1.data() + i + (6 * WIDTH), acc_6);

            const auto acc_7 = dp::load_i32(span2.data() + i + (7 * WIDTH));
            dp::store_i32(span1.data() + i + (7 * WIDTH), acc_7);
        }

        constexpr std::size_t BLOCK4 = WIDTH * 4;
        for (; i + BLOCK4 <= size; i += BLOCK4)
        {
            const auto acc_0 = dp::load_i32(span2.data() + i);
            dp::store_i32(span1.data() + i, acc_0);

            const auto acc_1 = dp::load_i32(span2.data() + i + WIDTH);
            dp::store_i32(span1.data() + i + WIDTH, acc_1);

            const auto acc_2 = dp::load_i32(span2.data() + i + (2 * WIDTH));
            dp::store_i32(span1.data() + i + (2 * WIDTH), acc_2);

            const auto acc_3 = dp::load_i32(span2.data() + i + (3 * WIDTH));
            dp::store_i32(span1.data() + i + (3 * WIDTH), acc_3);
        }

        constexpr std::size_t BLOCK2 = WIDTH * 2;
        for (; i + BLOCK2 <= size; i += BLOCK2)
        {
            const auto acc_0 = dp::load_i32(span2.data() + i);
            dp::store_i32(span1.data() + i, acc_0);

            const auto acc_1 = dp::load_i32(span2.data() + i + WIDTH);
            dp::store_i32(span1.data() + i + WIDTH, acc_1);
        }

        for (; i + WIDTH <= size; i += WIDTH)
        {
            const auto acc = dp::load_i32(span2.data() + i);
            dp::store_i32(span1.data() + i, acc);
        }

        for (; i < size; ++i) { span1[i] += span2[i]; }
    }
#endif
} // namespace kernel