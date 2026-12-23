#pragma once

#include "core/kernel/approximation.hpp"
#include "core/kernel/conversions.hpp"
#include "core/kernel/row_ops.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/conversions.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

/**
 * @file fusion.hpp
 * @brief Inline fused activation / masking / bias kernels.
 *
 * These kernels combine two or more elementwise stages into a single pass over
 * the data so that intermediate results stay in registers and bandwidth-bound
 * MLP / attention paths avoid an extra round trip through memory. fp32
 * accumulators feed bf16 stores at the end of each loop.
 *
 * Function families:
 *  - @c fused_swiglu_*       : SwiGLU activation @c silu(gate) * up , used by
 *                              Llama-style MLP blocks. Computes @c silu via
 *                              @c calculate_exp_m512 from approximation.hpp .
 *  - @c fused_gated_gelu_*   : Tanh-approx GELU times an up projection. The
 *                              tanh input is clamped to @c [-10, 10] to keep
 *                              the polynomial expansion numerically stable
 *                              while the raw @c x feeds the output scale.
 *  - @c fused_*softmax       : Row-wise softmax for attention scores with
 *                              optional causal mask, sliding-window mask, or
 *                              softcap clipping. Softmax always runs in fp32
 *                              for numerical stability and is cast back to
 *                              bf16 on store.
 *  - @c fused_bias_*         : Bias add fused with GELU or with the bf16 cast.
 *
 * Variants suffixed with @c _parallel partition tiles across cores via
 * @c model_planner::get_gemm_block_indices ; @c _merging variants additionally
 * write to a column offset @c partition_id * tile_cols + tn * block_cols ,
 * letting two partitions (e.g. gate / up projections) share one output buffer.
 */
namespace kernel {

    using tiled_matrix      = tiled::matrix_view<__bf16, row_major, row_major>;
    using tiled_matrix_fp32 = tiled::matrix_view<float, row_major, row_major>;

    /**
     * @brief Fused SwiGLU activation: @c result = silu(input1) * input2 .
     *
     * Computes @c silu(x) = x / (1 + exp(-x)) on @c input1 and multiplies by
     * @c input2 in a single pass. Inputs are fp32; result is rounded to bf16.
     *
     * @param input1 Gate projection output (fp32)
     * @param input2 Up projection output (fp32)
     * @param result Destination buffer (bf16), same length as the inputs
     */
    inline void fused_swiglu_elementwise_multiply(
    std::span<const float> input1,
    std::span<const float> input2,
    std::span<__bf16> result)
{
    using dp = simd::dispatch::default_bf16_ops;

    auto one_broadcast = dp::set1(1.0F);
    auto negate        = dp::set1(-1.0F);
    auto pos_clamp      = dp::set1(20.0F);   // ADDED
    auto neg_clamp      = dp::set1(-20.0F);  // ADDED
    for (std::size_t idx = 0; idx < input1.size(); idx = idx + dp::BF16_LANE_WIDTH)
    {
        /*Apply swiglu*/
        const auto data_float1       = dp::load(input1.data() + idx);
        const auto data_float2       = dp::load(input1.data() + idx + dp::FP32_LANE_WIDTH);

        // ADDED: clamp before the exponential — sigmoid saturates to 0/1 well
        // before ±20, so this is numerically a no-op except where gate has
        // already overflowed (which the unclamped exp/div traps on).
        const auto clamped1 = dp::min(dp::max(data_float1, neg_clamp), pos_clamp);
        const auto clamped2 = dp::min(dp::max(data_float2, neg_clamp), pos_clamp);

        auto negative_data_float1    = dp::mul(clamped1, negate);   // was data_float1
        auto negative_data_float2    = dp::mul(clamped2, negate);   // was data_float2
        auto exp_value1              = kernel::calculate_exp_m512(negative_data_float1);
        auto exp_value2              = kernel::calculate_exp_m512(negative_data_float2);
        auto exp_value_plus_one1     = dp::add(one_broadcast, exp_value1);
        auto exp_value_plus_one2     = dp::add(one_broadcast, exp_value2);
        auto exp_value_plus_one_inv1 = dp::div(one_broadcast, exp_value_plus_one1);
        auto exp_value_plus_one_inv2 = dp::div(one_broadcast, exp_value_plus_one2);
            auto result_float1           = dp::mul(data_float1, exp_value_plus_one_inv1);
            auto result_float2           = dp::mul(data_float2, exp_value_plus_one_inv2);

            /*Element-wise-mulitply*/
            const auto mat2_fp32_chunk1 = dp::load(input2.data() + idx);
            const auto mat2_fp32_chunk2 = dp::load(input2.data() + idx + dp::FP32_LANE_WIDTH);

            const auto product1 = dp::mul(result_float1, mat2_fp32_chunk1);
            const auto product2 = dp::mul(result_float2, mat2_fp32_chunk2);

            const auto bf16_chunk1 = dp::f32_to_bf16(product1);
            const auto bf16_chunk2 = dp::f32_to_bf16(product2);

            dp::store_bf16(result.data() + idx, bf16_chunk1);
            dp::store_bf16(result.data() + idx + dp::FP32_LANE_WIDTH, bf16_chunk2);
        }
    }

    /**
     * @brief Tile-parallel @ref fused_swiglu_elementwise_multiply .
     *
     * Each core handles a disjoint set of @c (tm,tn) tiles selected by
     * @c model_planner::get_gemm_block_indices ; the inner kernel is the same
     * SIMD pass per tile.
     *
     * @param input1 Tiled gate projection output (fp32)
     * @param input2 Tiled up projection output (fp32)
     * @param result Tiled destination (bf16)
     * @param total_cores Size of the worker pool
     * @param core_id Index of the calling core in @c [0, total_cores)
     */
    [[maybe_unused]] inline void fused_swiglu_elementwise_multiply_parallel(
        tiled_matrix_fp32 input1,
        tiled_matrix_fp32 input2,
        tiled_matrix result,
        std::size_t total_cores,
        std::size_t core_id)
    {
        auto result1 = model_planner::get_gemm_block_indices(
            total_cores,
            core_id,
            input1.horizontal_tiles(),
            input1.vertical_tiles());

        auto block_indices_vector = std::move(result1).value();
        for (auto& index_pair : block_indices_vector)
        {
            auto tm = index_pair.first;
            auto tn = index_pair.second;

            fused_swiglu_elementwise_multiply(
                input1.tile(tm, tn).data(),
                input2.tile(tm, tn).data(),
                result.tile(tm, tn).data());
        }
    }

    /**
     * @brief @ref fused_swiglu_elementwise_multiply_parallel writing into a partitioned output.
     *
     * Each row is processed in @c block_cols -wide chunks; the destination
     * offset is @c partition_id * tile_cols + tn * block_cols , so two
     * partitions writing with different @c partition_id values share one
     * contiguous result buffer side-by-side.
     *
     * @param input1 Tiled gate projection output (fp32)
     * @param input2 Tiled up projection output (fp32)
     * @param result Tiled destination (bf16) wide enough to hold every partition
     * @param total_cores Size of the worker pool
     * @param core_id Index of the calling core
     * @param partition_id Index of the partition this call writes into
     * @param node_vert_blocks Number of column-blocks per row in this partition
     * @param block_cols Width (in elements) of each column block
     */
    inline void fused_swiglu_elementwise_multiply_parallel_merging(
        tiled_matrix_fp32 input1,
        tiled_matrix_fp32 input2,
        tiled_matrix result,
        std::size_t total_cores,
        std::size_t core_id,
        std::size_t partition_id,
        std::size_t node_vert_blocks,
        std::size_t block_cols,
        std::size_t actual_tiles)
    {
        if (actual_tiles == 0) { return; }
        auto result1 = model_planner::get_gemm_block_indices(
            total_cores,
            core_id,
            actual_tiles,
            node_vert_blocks);

        auto block_indices_vector = std::move(result1).value();
        for (auto& index_pair : block_indices_vector)
        {
            auto tm        = index_pair.first;
            auto tn        = index_pair.second;
            auto skip_cols = tn * block_cols;
            for (std::size_t row_idx = 0; row_idx < input1.tile(tm, 0).rows(); ++row_idx)
            {
                fused_swiglu_elementwise_multiply(
                    input1.tile(tm, 0).ith_row(row_idx).subspan(skip_cols, block_cols),
                    input2.tile(tm, 0).ith_row(row_idx).subspan(skip_cols, block_cols),
                    result.tile(tm, 0).ith_row(row_idx).subspan(
                        (partition_id * input1.tile(tm, 0).cols()) + skip_cols,
                        block_cols));
            }
        }
    }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

    /**
     * @brief Fused int32 dequant -> bf16 round -> SwiGLU(gate)*up -> bf16 store
     * over one @c num_cols -wide row, entirely in registers (no scratch buffer).
     *
     * Collapses @ref dequantize_row_int32_to_bf16 + @c bf16_to_fp32 +
     * @ref fused_swiglu_elementwise_multiply into a single SIMD pass: each
     * 16-lane chunk is dequantized ( @c int32 * scale_a * scale_w ), rounded to
     * bf16 and expanded back to fp32, fed through @c silu(gate) * up , and
     * stored as bf16. The gate/up projections never touch memory as fp32/bf16
     * intermediates, so the caller needs no per-row scratch at all.
     *
     * On AVX512-BF16 hardware (which the @c int32 quantized path already
     * requires) the @c f32_to_bf16 / @c bf16_to_f32 round-trip and the
     * @c calculate_exp_m512 sigmoid are the same ops the two-step path used, so
     * the result is bit-identical to it.
     *
     * @c num_cols must be a multiple of the fp32 lane width (16); callers pass
     * @c block_cols , which is already a multiple of 32.
     */
    inline void fused_dequant_swiglu_row(
        __bf16* __restrict__ dst,
        const std::int32_t* __restrict__ gate_i32,
        const std::int32_t* __restrict__ up_i32,
        const float* __restrict__ scale_w1,
        const float* __restrict__ scale_w2,
        std::size_t num_cols,
        float scale_a)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto sa_vec  = dp::set1(scale_a);
        const auto one     = dp::set1(1.0F);
        const auto neg_one = dp::set1(-1.0F);
        for (std::size_t n = 0; n < num_cols; n += dp::FP32_LANE_WIDTH)
        {
            // Dequantize gate/up and round through bf16 without spilling to memory.
            const auto gate_deq = dp::mul(
                dp::mul(dp::cvt_i32_f32(dp::load_i32(gate_i32 + n)), sa_vec),
                dp::load(scale_w1 + n));
            const auto gate = dp::bf16_to_f32(dp::f32_to_bf16(gate_deq));

            const auto up_deq = dp::mul(
                dp::mul(dp::cvt_i32_f32(dp::load_i32(up_i32 + n)), sa_vec),
                dp::load(scale_w2 + n));
            const auto up = dp::bf16_to_f32(dp::f32_to_bf16(up_deq));

            // silu(gate) * up  ==  gate * sigmoid(gate) * up
            const auto sigmoid =
                dp::div(one, dp::add(one, calculate_exp_m512(dp::mul(gate, neg_one))));
            const auto prod = dp::mul(dp::mul(gate, sigmoid), up);

            dp::store_bf16(dst + n, dp::f32_to_bf16(prod));
        }
    }

    /**
     * @brief int32 SwiGLU merge with no per-row scratch buffers.
     *
     * Each core owns a disjoint set of @c (tm,tn) blocks (via
     * @c get_gemm_block_indices , the same partition the producing GEMM used).
     * Every block is dequantized, activated and stored in a single register-only
     * pass by @ref fused_dequant_swiglu_row , so this kernel keeps zero
     * intermediate memory: the earlier node-sized shared @c xw1 / @c xw2 (fp32)
     * and @c xw1_bf16 / @c xw2_bf16 matrices, and the per-core scratch rows that
     * replaced them, are both gone. Only @c result (consumed by a later region)
     * and the @c int32 inputs remain live.
     *
     * Numerically identical to the buffered version on AVX512-BF16 hardware: the
     * bf16 round-trip and sigmoid are computed with the same ops, just in
     * registers instead of via memory.
     */
    inline void fused_swiglu_elementwise_multiply_parallel_merging(
        tiled::row_row_major_numa_int32& input1,
        tiled::row_row_major_numa_int32& input2,
        std::span<float> scale_a,
        std::span<float> scale_w1,
        std::span<float> scale_w2,
        tiled_matrix result,
        std::size_t total_cores,
        std::size_t core_id,
        std::size_t partition_id,
        std::size_t node_vert_blocks,
        std::size_t block_cols,
        std::size_t actual_tiles,
        std::size_t actual_tile_start)
    {
        if (actual_tiles == 0) { return; }
        auto result1 = model_planner::get_gemm_block_indices(
            total_cores,
            core_id,
            actual_tiles,
            node_vert_blocks);

        auto block_indices_vector = std::move(result1).value();

        for (auto& index_pair : block_indices_vector)
        {
            auto tm        = index_pair.first + actual_tile_start;
            auto tn        = index_pair.second;
            auto skip_cols = tn * block_cols;

            auto in1_tile        = input1.tile(tm, 0);
            auto in2_tile        = input2.tile(tm, 0);
            auto res_tile        = result.tile(tm, 0);
            const auto tile_rows = in1_tile.rows();
            const auto merge_off = partition_id * in1_tile.cols();
            const auto* sw1      = scale_w1.subspan(skip_cols, block_cols).data();
            const auto* sw2      = scale_w2.subspan(skip_cols, block_cols).data();

            for (std::size_t row_idx = 0; row_idx < tile_rows; ++row_idx)
            {
                fused_dequant_swiglu_row(
                    res_tile.ith_row(row_idx).subspan(merge_off + skip_cols, block_cols).data(),
                    in1_tile.ith_row(row_idx).subspan(skip_cols, block_cols).data(),
                    in2_tile.ith_row(row_idx).subspan(skip_cols, block_cols).data(),
                    sw1,
                    sw2,
                    block_cols,
                    scale_a[(tm * tile_rows) + row_idx]);
            }
        }
    }

    /**
     * @brief Single-row (decode / M == 1) fused dequantize + SwiGLU multiply.
     *
     * Specialization of the int32 @ref fused_swiglu_elementwise_multiply_parallel_merging
     * for the single-token decode path. Because there is exactly one row of
     * work, the per-core assignment is a contiguous range of output
     * column-blocks, which is computed inline instead of materializing the
     * index vector via @c get_gemm_block_indices — that avoids a heap
     * allocation on every call inside the OMP region (which contends the
     * allocator across all cores on the decode critical path).
     *
     * @c actual_tiles selects the active tile-row count (1 for decode); 0 is a
     * no-op. The output is bit-identical to the general overload run with a
     * single row.
     */
    [[maybe_unused]] inline void fused_swiglu_elementwise_multiply_parallel_merging_row(
        tiled::row_row_major_numa_int32& input1,
        tiled::row_row_major_numa_int32& input2,
        std::span<float> scale_a,
        std::span<float> scale_w1,
        std::span<float> scale_w2,
        tiled_matrix_fp32 xw1,
        tiled_matrix_fp32 xw2,
        tiled_matrix xw1_bf16,
        tiled_matrix xw2_bf16,
        tiled_matrix result,
        std::size_t total_cores,
        std::size_t core_id,
        std::size_t partition_id,
        std::size_t node_vert_blocks,
        std::size_t block_cols,
        std::size_t actual_tiles)
    {
        if (actual_tiles == 0) { return; }

        // rows == 1: tile-row and row index are always 0. Work is the contiguous
        // block range [start, end) plus one remainder block handed to the
        // lowest-numbered cores, matching get_gemm_block_indices(rows == 1).
        const std::size_t per_core = node_vert_blocks / total_cores;
        const std::size_t rem      = node_vert_blocks % total_cores;
        const std::size_t start    = core_id * per_core;
        const std::size_t end      = start + per_core;

        auto in1_tile         = input1.tile(0, 0);
        auto in2_tile         = input2.tile(0, 0);
        auto xw1_tile         = xw1.tile(0, 0);
        auto xw2_tile         = xw2.tile(0, 0);
        auto xw1b_tile        = xw1_bf16.tile(0, 0);
        auto xw2b_tile        = xw2_bf16.tile(0, 0);
        auto res_tile         = result.tile(0, 0);
        const auto merge_skip = partition_id * in1_tile.cols();
        const auto sa_vec     = scale_a[0];

        auto process_block = [&](std::size_t tn)
        {
            const auto skip_cols = tn * block_cols;

            auto xw1b_row = xw1b_tile.ith_row(0).subspan(skip_cols, block_cols);
            auto xw2b_row = xw2b_tile.ith_row(0).subspan(skip_cols, block_cols);
            auto xw1_row  = xw1_tile.ith_row(0).subspan(skip_cols, block_cols);
            auto xw2_row  = xw2_tile.ith_row(0).subspan(skip_cols, block_cols);
            // dequantize_row(
            //     xw1_row.data(),
            //     in1_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
            //     scale_w1.subspan(skip_cols, block_cols).data(),
            //     block_cols,
            //     sa_vec);
            // dequantize_row(
            //     xw2_row.data(),
            //     in2_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
            //     scale_w2.subspan(skip_cols, block_cols).data(),
            //     block_cols,
            //     sa_vec);

            dequantize_row_int32_to_bf16(
                xw1b_row.data(),
                in1_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
                scale_w1.subspan(skip_cols, block_cols).data(),
                block_cols,
                sa_vec);
            bf16_to_fp32(xw1b_row, xw1_row);

            dequantize_row_int32_to_bf16(
                xw2b_row.data(),
                in2_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
                scale_w2.subspan(skip_cols, block_cols).data(),
                block_cols,
                sa_vec);
            bf16_to_fp32(xw2b_row, xw2_row);

            fused_swiglu_elementwise_multiply(
                xw1_row,
                xw2_row,
                res_tile.ith_row(0).subspan(merge_skip + skip_cols, block_cols));
        };

        for (std::size_t tn = start; tn < end; ++tn) { process_block(tn); }
        if (core_id < rem) { process_block((total_cores * per_core) + core_id); }
    }
#endif
    /**
     * @brief Fused gated GELU: @c result = gelu_tanh(input1) * input2 .
     *
     * Uses the tanh approximation @c gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/π) *
     * (x + 0.044715 * x^3))) . Internally, the tanh argument is computed from
     * @c x clamped to @c [-10, 10] (the polynomial expansion needed by
     * @c calculate_tanh_m512 is only stable in that range), while the raw
     * unclamped @c x is used for the output scale so that extreme values still
     * pass through with the correct sign / magnitude.
     *
     * @param input1 Gate projection output (fp32)
     * @param input2 Up projection output (fp32)
     * @param result Destination buffer (bf16), same length as the inputs
     */
    inline void fused_gated_gelu_elementwise_multiply(
        std::span<const float> input1,
        std::span<const float> input2,
        std::span<__bf16> result)
    {
        using dp = simd::dispatch::default_bf16_ops;
        /* * GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³))) */
        const auto half    = dp::set1(0.5F);
        const auto one     = dp::set1(1.0F);
        const auto k0      = dp::set1(0.7978845608F);
        const auto k1      = dp::set1(0.044715F);
        const auto pos_ten = dp::set1(10.0F);
        const auto neg_ten = dp::set1(-10.0F);

        for (std::size_t idx = 0; idx < input1.size(); idx += dp::BF16_LANE_WIDTH)
        {
            // load raw x — used for output scaling (never clamped)
            auto x1 = dp::load(input1.data() + idx);
            auto x2 = dp::load(input1.data() + idx + dp::FP32_LANE_WIDTH);

            // clamp x for tanh path only — guarantees inner stays within safe range for exp()
            auto x1_tanh = dp::min(dp::max(x1, neg_ten), pos_ten);
            auto x2_tanh = dp::min(dp::max(x2, neg_ten), pos_ten);

            auto x1_tanh_sq = dp::mul(x1_tanh, x1_tanh);
            auto x2_tanh_sq = dp::mul(x2_tanh, x2_tanh);

            // x³ from clamped x — feeds tanh gate only
            auto x1_cube = dp::mul(x1_tanh_sq, x1_tanh);
            auto x2_cube = dp::mul(x2_tanh_sq, x2_tanh);

            // tanh input — guaranteed |inner| <= 43.65, no overflow possible
            auto inner1 = dp::mul(k0, dp::add(x1_tanh, dp::mul(k1, x1_cube)));
            auto inner2 = dp::mul(k0, dp::add(x2_tanh, dp::mul(k1, x2_cube)));

            auto tanh1 = kernel::calculate_tanh_m512(inner1);
            auto tanh2 = kernel::calculate_tanh_m512(inner2);

            // GELU output — raw x used here for correct output scaling
            auto gelu1 = dp::mul(half, dp::mul(x1, dp::add(one, tanh1)));
            auto gelu2 = dp::mul(half, dp::mul(x2, dp::add(one, tanh2)));

            // elementwise multiply with up projection
            auto gate1 = dp::load(input2.data() + idx);
            auto gate2 = dp::load(input2.data() + idx + dp::FP32_LANE_WIDTH);

            auto prod1 = dp::mul(gelu1, gate1);
            auto prod2 = dp::mul(gelu2, gate2);

            dp::store_bf16(result.data() + idx, dp::f32_to_bf16(prod1));
            dp::store_bf16(result.data() + idx + dp::FP32_LANE_WIDTH, dp::f32_to_bf16(prod2));
        }
    }
    /**
     * @brief Tile-parallel @ref fused_gated_gelu_elementwise_multiply .
     *
     * @param input1 Tiled gate projection output (fp32)
     * @param input2 Tiled up projection output (fp32)
     * @param result Tiled destination (bf16)
     * @param total_cores Size of the worker pool
     * @param core_id Index of the calling core
     */
    [[maybe_unused]] inline void fused_gated_gelu_elementwise_multiply_parallel(
        tiled_matrix_fp32 input1,
        tiled_matrix_fp32 input2,
        tiled_matrix result,
        std::size_t total_cores,
        std::size_t core_id)
    {
        auto result1 = model_planner::get_gemm_block_indices(
            total_cores,
            core_id,
            input1.horizontal_tiles(),
            input1.vertical_tiles());

        auto block_indices_vector = std::move(result1).value();
        for (auto& index_pair : block_indices_vector)
        {
            auto tm = index_pair.first;
            auto tn = index_pair.second;

            fused_gated_gelu_elementwise_multiply(
                input1.tile(tm, tn).data(),
                input2.tile(tm, tn).data(),
                result.tile(tm, tn).data());
        }
    }

    /**
     * @brief @ref fused_gated_gelu_elementwise_multiply_parallel writing into a partitioned output.
     *
     * Mirrors @ref fused_swiglu_elementwise_multiply_parallel_merging — see
     * that function's docs for the partition-offset semantics.
     *
     * @param input1 Tiled gate projection output (fp32)
     * @param input2 Tiled up projection output (fp32)
     * @param result Tiled destination (bf16) wide enough to hold every partition
     * @param total_cores Size of the worker pool
     * @param core_id Index of the calling core
     * @param partition_id Index of the partition this call writes into
     * @param node_vert_blocks Number of column-blocks per row in this partition
     * @param block_cols Width (in elements) of each column block
     */
    inline void fused_gated_gelu_elementwise_multiply_parallel_merging(
        tiled_matrix_fp32 input1,
        tiled_matrix_fp32 input2,
        tiled_matrix result,
        std::size_t total_cores,
        std::size_t core_id,
        std::size_t partition_id,
        std::size_t node_vert_blocks,
        std::size_t block_cols,
        std::size_t actual_tiles)
    {
        if (actual_tiles == 0) { return; }
        auto result1 = model_planner::get_gemm_block_indices(
            total_cores,
            core_id,
            actual_tiles,
            node_vert_blocks);

        auto block_indices_vector = std::move(result1).value();
        for (auto& index_pair : block_indices_vector)
        {
            auto tm        = index_pair.first;
            auto tn        = index_pair.second;
            auto skip_cols = tn * block_cols;

            for (std::size_t row_idx = 0; row_idx < input1.tile(tm, 0).rows(); ++row_idx)
            {
                fused_gated_gelu_elementwise_multiply(
                    input1.tile(tm, 0).ith_row(row_idx).subspan(skip_cols, block_cols),
                    input2.tile(tm, 0).ith_row(row_idx).subspan(skip_cols, block_cols),
                    result.tile(tm, 0).ith_row(row_idx).subspan(
                        (partition_id * input1.tile(tm, 0).cols()) + skip_cols,
                        block_cols));
            }
        }
    }

    /**
     * @brief Fused causal-mask + softmax for attention scores (bf16 in-place).
     *
     * For each row @c i , only columns @c [0 .. i + partition_stride] are
     * active (unmasked) and have softmax applied; the trailing columns are
     * zeroed (the post-softmax value for @c -inf inputs). Softmax runs in fp32
     * via a scratch buffer for numerical stability, then casts back to bf16.
     *
     * @param input_mat Attention score matrix (bf16, read-modify-write)
     * @param rows Actual sequence length; may be smaller than @c input_mat.rows()
     *             when the matrix is padded
     * @param partition_stride Column offset of this tile within the full
     *                         sequence — added to @c i to obtain the causal
     *                         upper bound for row @c i
     */
    inline void fused_causal_mask_softmax(
        basic::matrix_view<__bf16, row_major> input_mat,
        std::size_t rows,
        std::size_t partition_stride)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = std::max(input_mat.cols(), rows);

        // Single scratch buffer reused across all rows — avoids per-row heap allocation
        std::vector<float> fp32_scratch(col_count);

        const std::size_t BF16_VEC_WIDTH = dp::BF16_STORE_WIDTH;
        const auto zero_vec                         = dp::zero_bf16();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto bf16_row          = input_mat.ith_row(i);
            const auto active_cols = std::min(i + 1 + partition_stride, col_count);
            auto fp32_span         = std::span<float>(fp32_scratch.data(), active_cols);

            bf16_to_fp32(std::span<const __bf16>(bf16_row.data(), active_cols), fp32_span);

            auto max_ele = row_max_simd(fp32_span, active_cols);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, active_cols);
            exp_div_simd(fp32_span, sum, active_cols);

            fp32_to_bf16(fp32_span, std::span<__bf16>(bf16_row.data(), active_cols));

            // SIMD-zero masked (future) positions
            __bf16* __restrict__ mask_ptr       = bf16_row.data() + active_cols;
            const std::size_t masked_count      = col_count - active_cols;
            const std::size_t masked_vector_end = masked_count - (masked_count % BF16_VEC_WIDTH);

            for (std::size_t j = 0; j < masked_vector_end; j += BF16_VEC_WIDTH)
            {
                dp::store_bf16_raw(mask_ptr + j, zero_vec);
            }
            for (std::size_t j = masked_vector_end; j < masked_count; ++j)
            {
                mask_ptr[j] = dp::scalar_to_bf16(0.0F);
            }
        }
    }
    /**
     * @brief fp32 overload of @ref fused_causal_mask_softmax .
     *
     * Same masking and softmax behavior, but inputs are already fp32 so no
     * scratch buffer / cast is needed.
     *
     * @param input_mat Attention score matrix (fp32, read-modify-write)
     * @param rows Actual sequence length
     * @param partition_stride Column offset of this tile within the full sequence
     */
    inline void fused_causal_mask_softmax(
        basic::matrix_view<float, row_major> input_mat,
        std::size_t rows,
        std::size_t partition_stride)
    {
        using dp = simd::dispatch::default_fp32_ops;

        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = std::max(input_mat.cols(), rows);

        // Single scratch buffer reused across all rows — avoids per-row heap allocation
        std::vector<float> fp32_scratch(col_count);

        const std::size_t BF16_VEC_WIDTH = dp::FP32_LANE_WIDTH;
        const auto zero_vec                         = dp::zero();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto fp32_span         = input_mat.ith_row(i);
            const auto active_cols = std::min(i + 1 + partition_stride, col_count);

            auto max_ele = row_max_simd(fp32_span, active_cols);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, active_cols);
            exp_div_simd(fp32_span, sum, active_cols);

            float* __restrict__ mask_ptr        = fp32_span.data() + active_cols;
            const std::size_t masked_count      = col_count - active_cols;
            const std::size_t masked_vector_end = masked_count - (masked_count % BF16_VEC_WIDTH);

            for (std::size_t j = 0; j < masked_vector_end; j += BF16_VEC_WIDTH)
            {
                dp::store(mask_ptr + j, zero_vec);
            }
            for (std::size_t j = masked_vector_end; j < masked_count; ++j) { mask_ptr[j] = 0.0F; }
        }
    }

    [[maybe_unused]] inline void fused_causal_mask_softmax_batch(
        basic::matrix_view<float, row_major> input_mat,
        std::size_t rows,
        std::size_t start_cols)
    {
        using dp = simd::dispatch::default_fp32_ops;

        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = input_mat.cols();

        const std::size_t BF16_VEC_WIDTH = dp::FP32_LANE_WIDTH;
        const auto zero_vec                         = dp::zero();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto fp32_span         = input_mat.ith_row(i);
            const auto active_cols = start_cols + i + 1;

            auto max_ele = row_max_simd(fp32_span, active_cols);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, active_cols);
            exp_div_simd(fp32_span, sum, active_cols);

            float* __restrict__ mask_ptr        = fp32_span.data() + active_cols;
            const std::size_t masked_count      = col_count - active_cols;
            const std::size_t masked_vector_end = masked_count - (masked_count % BF16_VEC_WIDTH);

            for (std::size_t j = 0; j < masked_vector_end; j += BF16_VEC_WIDTH)
            {
                dp::store(mask_ptr + j, zero_vec);
            }
            for (std::size_t j = masked_vector_end; j < masked_count; ++j) { mask_ptr[j] = 0.0F; }
        }
    }

    /**
     * @brief Fused scale + causal-mask + softmax + bf16 conversion for one score tile.
     *
     * Output-typed, fully fused counterpart of @ref fused_causal_mask_softmax_batch :
     * it folds the @c 1/sqrt(dk) scaling and the fp32→bf16 conversion into the
     * softmax itself, so the whole tile is touched in three AVX-512 passes per
     * row (max / exp+sum / normalise+convert) instead of the five-pass
     * @c div_by_root_dk → @c fused_causal_mask_softmax_batch → @c fp32_to_bf16
     * sequence. For row @c i the active range is @c [0, start_cols + i + 1) ;
     * the masked (future) columns are written as bf16 zeros.
     *
     * @param input_mat Attention scores (fp32); doubles as scratch and is
     *                  overwritten with the un-normalised exponentials
     * @param output_mat Destination scores (bf16); same tile shape as @c input_mat
     * @param scale Logit scale folded into the exponent (e.g. @c 1/sqrt(dk) )
     * @param rows Actual sequence length; rows beyond it are left untouched
     * @param start_cols Column offset of this tile within the full sequence —
     *                   added to @c i to obtain the causal upper bound for row @c i
     * @param valid_cols Downstream read horizon: masked columns are zeroed only
     *                   up to here, not to the buffer's capacity width. The
     *                   score x V gemm skips key tiles past the causal bound, so
     *                   only the ragged edge of the last active tile is ever
     *                   read — pass the causal bound rounded up to the key-tile
     *                   width. Zeroing to capacity instead is correct but wrote
     *                   ~capacity dead bf16 per row on long contexts.
     */
    inline void fused_causal_mask_softmax_scale_to_bf16_batch(
        basic::matrix_view<float, row_major> input_mat,
        basic::matrix_view<__bf16, row_major> output_mat,
        float scale,
        std::size_t rows,
        std::size_t start_cols,
        std::size_t valid_cols)
    {
        using cvt = simd::dispatch::default_bf16_ops;

        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = std::min(input_mat.cols(), valid_cols);

        const std::size_t BF16_VEC_WIDTH = cvt::BF16_STORE_WIDTH;
        const auto zero_vec                         = cvt::zero_bf16();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto in_row            = input_mat.ith_row(i);
            auto out_row           = output_mat.ith_row(i);
            const auto active_cols = start_cols + i + 1;

            // Scaled softmax of the active range straight into bf16 (scale folded
            // into the exponent, conversion folded into the normalise pass).
            kernel::softmax_scale_to_bf16(
                std::span<float>(in_row.data(), active_cols),
                std::span<__bf16>(out_row.data(), active_cols),
                scale,
                active_cols);

            // SIMD-zero the masked (future) bf16 positions up to the read horizon.
            __bf16* __restrict__ mask_ptr  = out_row.data() + active_cols;
            const std::size_t masked_count = col_count > active_cols ? col_count - active_cols : 0;
            const std::size_t masked_vector_end = masked_count - (masked_count % BF16_VEC_WIDTH);

            for (std::size_t j = 0; j < masked_vector_end; j += BF16_VEC_WIDTH)
            {
                cvt::store_bf16_raw(mask_ptr + j, zero_vec);
            }
            for (std::size_t j = masked_vector_end; j < masked_count; ++j)
            {
                mask_ptr[j] = cvt::scalar_to_bf16(0.0F);
            }
        }
    }

    /**
     * @brief Plain row-wise softmax over the first @c valid_cols columns (no mask).
     *
     * Used for non-causal attention paths (e.g. encoder, cross-attention).
     * fp32 scratch internally; bf16 in-place output.
     *
     * @param input_mat Score matrix (bf16, read-modify-write)
     * @param rows Actual sequence length; may be smaller than @c input_mat.rows()
     * @param valid_cols Number of columns per row to include in the softmax
     */
    inline void fused_softmax(
        basic::matrix_view<__bf16, row_major> input_mat,
        std::size_t rows,
        std::size_t valid_cols)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = valid_cols;

        // Single scratch buffer reused across all rows — avoids per-row heap allocation
        std::vector<float> fp32_scratch(col_count);

        const std::size_t BF16_VEC_WIDTH = dp::BF16_STORE_WIDTH;
        const auto zero_vec                         = dp::zero_bf16();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto bf16_row          = input_mat.ith_row(i);
            const auto active_cols = col_count;

            auto fp32_span = std::span<float>(fp32_scratch.data(), active_cols);

            bf16_to_fp32(std::span<const __bf16>(bf16_row.data(), active_cols), fp32_span);

            auto max_ele = row_max_simd(fp32_span, active_cols);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, active_cols);
            exp_div_simd(fp32_span, sum, active_cols);

            fp32_to_bf16(fp32_span, std::span<__bf16>(bf16_row.data(), active_cols));

            // SIMD-zero masked (future) positions
            __bf16* __restrict__ mask_ptr       = bf16_row.data() + active_cols;
            const std::size_t masked_count      = col_count - active_cols;
            const std::size_t masked_vector_end = masked_count - (masked_count % BF16_VEC_WIDTH);

            for (std::size_t j = 0; j < masked_vector_end; j += BF16_VEC_WIDTH)
            {
                dp::store_bf16_raw(mask_ptr + j, zero_vec);
            }
            for (std::size_t j = masked_vector_end; j < masked_count; ++j)
            {
                mask_ptr[j] = dp::scalar_to_bf16(0.0F);
            }
        }
    }

    /**
     * @brief Softcap clip + causal mask + softmax (Gemma-style scaled attention).
     *
     * For each row @c i , values are clamped to @c [-softcap, softcap] ,
     * positions past the causal limit @c i + 1 + partition_stride are set to
     * @c -inf , then softmax is applied. The clamping step is what
     * distinguishes the softcap variant from @ref fused_causal_mask_softmax .
     *
     * @param input_mat Score matrix (bf16, read-modify-write)
     * @param rows Actual sequence length
     * @param partition_stride Column offset of this tile within the full sequence
     * @param softcap Symmetric clip magnitude; entries are clamped to @c [-softcap, softcap]
     *                before the @c -inf mask is applied
     */
    inline void fused_softcap_mask_softmax(
        basic::matrix_view<__bf16, row_major> input_mat,
        std::size_t rows,
        std::size_t partition_stride,
        float softcap)
    {
        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = input_mat.cols();

        std::vector<float> fp32_scratch(col_count);

        const float pos_cap = softcap;
        const float neg_cap = -softcap;
        const float neg_inf = -std::numeric_limits<float>::infinity();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto bf16_row  = input_mat.ith_row(i);
            auto fp32_span = std::span<float>(fp32_scratch.data(), col_count);

            bf16_to_fp32(std::span<const __bf16>(bf16_row.data(), col_count), fp32_span);

            const std::size_t causal_limit = std::min(i + 1 + partition_stride, col_count);

            for (std::size_t j = 0; j < col_count; ++j)
            {
                float val = fp32_span[j];

                val = std::min(val, pos_cap);
                val = std::max(val, neg_cap);

                if (j >= causal_limit) { val = neg_inf; }

                fp32_span[j] = val;
            }

            auto max_ele = row_max_simd(fp32_span, col_count);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, col_count);
            exp_div_simd(fp32_span, sum, col_count);
            fp32_to_bf16(fp32_span, std::span<__bf16>(bf16_row.data(), col_count));
        }
    }

    /**
     * @brief fp32 overload of @ref fused_softcap_mask_softmax .
     *
     * @param input_mat Score matrix (fp32, read-modify-write)
     * @param rows Actual sequence length
     * @param partition_stride Column offset of this tile within the full sequence
     * @param softcap Symmetric clip magnitude
     */
    inline void fused_softcap_mask_softmax(
        basic::matrix_view<float, row_major> input_mat,
        std::size_t rows,
        std::size_t partition_stride,
        float softcap)
    {
        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = input_mat.cols();

        const float pos_cap = softcap;
        const float neg_cap = -softcap;
        const float neg_inf = -std::numeric_limits<float>::infinity();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto fp32_span = input_mat.ith_row(i);

            const std::size_t causal_limit = std::min(i + 1 + partition_stride, col_count);

            for (std::size_t j = 0; j < col_count; ++j)
            {
                float val = fp32_span[j];

                val = std::min(val, pos_cap);
                val = std::max(val, neg_cap);

                if (j >= causal_limit) { val = neg_inf; }

                fp32_span[j] = val;
            }

            auto max_ele = row_max_simd(fp32_span, col_count);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, col_count);
            exp_div_simd(fp32_span, sum, col_count);
        }
    }

    /**
     * @brief Fused sliding-window causal mask + softmax for attention scores.
     *
     * Each row @c i can only attend to a window of the most recent
     * @c window_size tokens ending at the current position
     * @c (i + partition_stride) :
     *
     *     active columns = [max(0, i + partition_stride - window_size + 1)
     *                       .. i + partition_stride]
     *
     * Positions before the window start (too old) and after the causal
     * position (future) are zeroed; softmax runs over the active range only.
     *
     * @param input_mat Score matrix (bf16, read-modify-write)
     * @param rows Actual sequence length; may be smaller than @c input_mat.rows()
     * @param partition_stride Token offset of this tile within the full sequence
     * @param window_size Maximum number of tokens each position can attend to (e.g. 512)
     */

    /*
    this is what i want the two matrices are one when combined.
    input is 768 x 768 split into two partition, 384 x 768 and part 2 384 x 768
    there are two partitions seperated by a partition stride a matrix A part [0] and a matrix A part
    [1] SLW = 512 so part 1 will have min(0 - SLW or mat.cols (if mat.cols < SLW)) cols active and
    512 - 768 inactive and it has 384 rows so all of the rest rows will be active and rows didnt
    cross window. in part 2 first row will have till 512 masked all the cols 0 to 512 is active
    then sec row will have 1 to 513 nasked next row will have 2 to 514 and so on until 768 - 512 to
    768 i.e the last row

    */
    inline void fused_sliding_window_causal_mask_softmax(
        basic::matrix_view<__bf16, row_major> input_mat,
        std::size_t rows,
        std::size_t partition_stride,
        std::size_t window_size)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto row_count = std::min(input_mat.rows(), rows);
        const auto col_count = input_mat.cols();

        // Single scratch buffer reused across all rows — avoids per-row heap allocation
        std::vector<float> fp32_scratch(col_count);

        const std::size_t BF16_VEC_WIDTH = dp::BF16_STORE_WIDTH;
        const auto zero_vec                         = dp::zero_bf16();

        for (std::size_t i = 0; i < row_count; ++i)
        {
            auto bf16_row = input_mat.ith_row(i);

            // Causal upper bound: same as the non-sliding version
            const auto causal_end = std::min(i + 1 + partition_stride, col_count);

            // Sliding window lower bound: drop tokens older than window_size
            const auto window_start = (causal_end >= window_size) ? (causal_end - window_size) : 0;

            const auto active_cols = causal_end - window_start;
            auto fp32_span         = std::span<float>(fp32_scratch.data(), active_cols);

            bf16_to_fp32(
                std::span<const __bf16>(bf16_row.data() + window_start, active_cols),
                fp32_span);

            auto max_ele = row_max_simd(fp32_span, active_cols);
            auto sum     = exp_subtract_simd(fp32_span, max_ele, active_cols);
            exp_div_simd(fp32_span, sum, active_cols);

            fp32_to_bf16(fp32_span, std::span<__bf16>(bf16_row.data() + window_start, active_cols));

            // Zero everything BEFORE the window (tokens too old to attend to)
            {
                __bf16* __restrict__ pre_ptr     = bf16_row.data();
                const std::size_t pre_count      = window_start;
                const std::size_t pre_vector_end = pre_count - (pre_count % BF16_VEC_WIDTH);

                for (std::size_t j = 0; j < pre_vector_end; j += BF16_VEC_WIDTH)
                {
                    dp::store_bf16_raw(pre_ptr + j, zero_vec);
                }
                for (std::size_t j = pre_vector_end; j < pre_count; ++j)
                {
                    pre_ptr[j] = dp::scalar_to_bf16(0.0F);
                }
            }

            // Zero everything AFTER the causal position (future tokens)
            {
                __bf16* __restrict__ post_ptr     = bf16_row.data() + causal_end;
                const std::size_t post_count      = col_count - causal_end;
                const std::size_t post_vector_end = post_count - (post_count % BF16_VEC_WIDTH);

                for (std::size_t j = 0; j < post_vector_end; j += BF16_VEC_WIDTH)
                {
                    dp::store_bf16_raw(post_ptr + j, zero_vec);
                }
                for (std::size_t j = post_vector_end; j < post_count; ++j)
                {
                    post_ptr[j] = dp::scalar_to_bf16(0.0F);
                }
            }
        }
    }

    /**
     * @brief Fused bias add + tanh-approx GELU.
     *
     * Computes @c result = gelu_tanh(input + bias) using the same clamping
     * strategy as @ref fused_gated_gelu_elementwise_multiply (raw @c x for
     * the output scale, clamped @c x for the tanh polynomial).
     *
     * @param input Pre-bias activations (fp32)
     * @param bias Per-feature bias (fp32, same length as @c input )
     * @param result Destination buffer (bf16), same length as @c input
     */
    inline void fused_bias_gelu(
        std::span<const float> input,
        std::span<const float> bias,
        std::span<__bf16> result)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto half    = dp::set1(0.5F);
        const auto one     = dp::set1(1.0F);
        const auto k0      = dp::set1(0.7978845608F);
        const auto k1      = dp::set1(0.044715F);
        const auto pos_ten = dp::set1(10.0F);
        const auto neg_ten = dp::set1(-10.0F);

        for (std::size_t idx = 0; idx < input.size(); idx += dp::BF16_LANE_WIDTH)
        {
            auto x1 = dp::load(input.data() + idx);
            auto x2 = dp::load(input.data() + idx + dp::FP32_LANE_WIDTH);

            auto b1 = dp::load(bias.data() + idx);
            auto b2 = dp::load(bias.data() + idx + dp::FP32_LANE_WIDTH);

            x1 = dp::add(x1, b1);
            x2 = dp::add(x2, b2);

            // clamp x for tanh path only — guarantees inner stays within safe range for exp()
            auto x1_tanh = dp::min(dp::max(x1, neg_ten), pos_ten);
            auto x2_tanh = dp::min(dp::max(x2, neg_ten), pos_ten);

            auto x1_tanh_sq = dp::mul(x1_tanh, x1_tanh);
            auto x2_tanh_sq = dp::mul(x2_tanh, x2_tanh);

            // x³ from clamped x — feeds tanh gate only
            auto x1_cube = dp::mul(x1_tanh_sq, x1_tanh);
            auto x2_cube = dp::mul(x2_tanh_sq, x2_tanh);

            // tanh input — guaranteed |inner| <= 43.65, no overflow possible
            auto inner1 = dp::mul(k0, dp::add(x1_tanh, dp::mul(k1, x1_cube)));
            auto inner2 = dp::mul(k0, dp::add(x2_tanh, dp::mul(k1, x2_cube)));

            auto tanh1 = kernel::calculate_tanh_m512(inner1);
            auto tanh2 = kernel::calculate_tanh_m512(inner2);

            // GELU output — raw x used here for correct output scaling
            auto gelu1 = dp::mul(half, dp::mul(x1, dp::add(one, tanh1)));
            auto gelu2 = dp::mul(half, dp::mul(x2, dp::add(one, tanh2)));

            dp::store_bf16(result.data() + idx, dp::f32_to_bf16(gelu1));
            dp::store_bf16(result.data() + idx + dp::FP32_LANE_WIDTH, dp::f32_to_bf16(gelu2));
        }
    }

    /**
     * @brief Tiled @ref fused_bias_gelu over the first @c rows_to_process rows.
     *
     * Iterates every @c (tm,tn) tile, applies @ref fused_bias_gelu row-by-row,
     * and stops once the global row index reaches @c rows_to_process (used to
     * mask padding rows beyond the real sequence length). Not parallelized
     * across cores — call from inside a higher-level parallel region.
     *
     * @param input Tiled fp32 input
     * @param bias Single-row fp32 bias broadcast across every input row
     * @param result Tiled bf16 destination
     * @param rows_to_process Number of leading rows to compute; rows past this
     *                       index are left untouched
     */
    [[maybe_unused]] inline void fused_bias_gelu_t(
        tiled_matrix_fp32 input,
        basic::matrix<float, row_major>& bias,
        tiled_matrix result,
        std::size_t rows_to_process)
    {
        for (std::size_t tm = 0; tm < input.horizontal_tiles(); ++tm)
        {
            for (std::size_t tn = 0; tn < input.vertical_tiles(); ++tn)
            {
                auto in_tile  = input.tile(tm, tn);
                auto out_tile = result.tile(tm, tn);

                for (std::size_t r = 0; r < in_tile.rows(); ++r)
                {
                    const std::size_t global_row = (tm * in_tile.rows()) + r;

                    if (global_row >= rows_to_process) { break; }

                    fused_bias_gelu(in_tile.ith_row(r), bias.data(), out_tile.ith_row(r));
                }
            }
        }
    }

    /**
     * @brief Tiled bias add + fp32 -> bf16 cast (no activation).
     *
     * Same loop structure as @ref fused_bias_gelu_t but skips the GELU stage —
     * use this when the next op consumes the linear bias output directly.
     *
     * @param input Tiled fp32 input
     * @param bias Single-row fp32 bias broadcast across every input row
     * @param result Tiled bf16 destination
     * @param rows_to_process Number of leading rows to compute
     */
    [[maybe_unused]] inline void fused_bias_convert(
        tiled_matrix_fp32 input,
        basic::matrix<float, row_major>& bias,
        tiled_matrix result,
        std::size_t rows_to_process)
    {
        using dp = simd::dispatch::default_bf16_ops;

        auto bias_row = bias.ith_row(0);

        for (std::size_t tm = 0; tm < input.horizontal_tiles(); ++tm)
        {
            for (std::size_t tn = 0; tn < input.vertical_tiles(); ++tn)
            {
                auto in_tile  = input.tile(tm, tn);
                auto out_tile = result.tile(tm, tn);

                const auto cols = in_tile.cols();

                for (std::size_t r = 0; r < in_tile.rows(); ++r)
                {
                    const std::size_t global_row = (tm * in_tile.rows()) + r;

                    if (global_row >= rows_to_process) { break; }

                    auto in_row  = in_tile.ith_row(r);
                    auto out_row = out_tile.ith_row(r);

                    for (std::size_t idx = 0; idx < cols; idx += dp::BF16_LANE_WIDTH)
                    {
                        auto x1 = dp::load(in_row.data() + idx);
                        auto x2 = dp::load(in_row.data() + idx + dp::FP32_LANE_WIDTH);

                        auto b1 = dp::load(bias_row.data() + idx);
                        auto b2 = dp::load(bias_row.data() + idx + dp::FP32_LANE_WIDTH);

                        x1 = dp::add(x1, b1);
                        x2 = dp::add(x2, b2);

                        dp::store_bf16(out_row.data() + idx, dp::f32_to_bf16(x1));
                        dp::store_bf16(out_row.data() + idx + dp::FP32_LANE_WIDTH, dp::f32_to_bf16(x2));
                    }
                }
            }
        }
    }

    /**
     * @brief Scalar bias add + fp32 -> bf16 cast for a single span.
     *
     * Despite the name, this is a plain serial loop; it's the per-row primitive
     * called by the GEMM+bias kernels in @c gemm_parallel.hpp on each row of a
     * tile already partitioned across cores.
     *
     * @param input fp32 source row
     * @param bias fp32 bias row, same length as @c input
     * @param result bf16 destination row, same length as @c input
     */
    inline void fused_parallel_bias_convert(
        std::span<const float> input,
        std::span<const float> bias,
        std::span<__bf16> result)
    {
        // Go through the dispatcher's scalar converter rather than a plain
        // static_cast: on SVE the cast auto-vectorises into an nxv4f32 ->
        // nxv4bf16 fp_round that AArch64 ISel cannot select.
        using cvt = simd::dispatch::default_bf16_ops;

        for (std::size_t i = 0; i < input.size(); i++)
        {
            result[i] = cvt::scalar_to_bf16(input[i] + bias[i]);
        }
    }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)

    inline void activate_and_element_wise_multiply_dp(
        std::span<__bf16> ele_out_bf16,
        std::span<std::int32_t> sum_xw1,
        std::span<std::int32_t> sum_xw2,
        std::span<float> scale_x_chunk,
        std::span<float> scale_w1_chunk,
        std::span<float> scale_w2_chunk,
        std::size_t active_rows,
        std::size_t active_columns)
    {
        using dp = simd::dispatch::default_bf16_ops;

        const auto one_broadcast = dp::set1(1.0F);
        const auto negate        = dp::set1(-1.0F);
        for (std::size_t row_index = 0; row_index < active_rows; row_index++)
        {
            const auto scale_x_broadcast = dp::set1(scale_x_chunk[row_index]);
            for (std::size_t column_index = 0; column_index < active_columns;
                 column_index += dp::FP32_LANE_WIDTH)
            {
                /*Apply scaling factor*/
                const auto fp32_vec = dp::cvt_i32_f32(dp::load_i32(sum_xw1.data() + column_index));
                const auto sb_vec   = dp::load(scale_w1_chunk.data() + column_index);
                const auto data1    = dp::mul(dp::mul(fp32_vec, scale_x_broadcast), sb_vec);

                const auto fp32_vec2 = dp::cvt_i32_f32(dp::load_i32(sum_xw2.data() + column_index));
                const auto sb_vec2   = dp::load(scale_w2_chunk.data() + column_index);
                const auto data2     = dp::mul(dp::mul(fp32_vec2, scale_x_broadcast), sb_vec2);

                /*Apply swiglu*/
                auto negative_data_float1    = dp::mul(data1, negate);
                auto exp_value1              = kernel::calculate_exp_m512(negative_data_float1);
                auto exp_value_plus_one1     = dp::add(one_broadcast, exp_value1);
                auto exp_value_plus_one_inv1 = dp::div(one_broadcast, exp_value_plus_one1);
                auto result_float1           = dp::mul(data1, exp_value_plus_one_inv1);

                /*Element-wise-mulitply*/

                const auto product1 = dp::mul(result_float1, data2);

                const auto bf16_chunk1 = dp::f32_to_bf16(product1);

                dp::store_bf16(ele_out_bf16.data() + column_index, bf16_chunk1);
            }
        }
    }
#endif
    inline auto max_abs_simd_float_out(std::span<__bf16> row, std::size_t size) -> float
    {
        using dp = simd::dispatch::default_bf16_ops;

        auto maxv = dp::set1(0.0F); // |x| >= 0, so zero is a safe seed
        size_t i  = 0;
        for (; i + dp::BF16_LANE_WIDTH <= size; i += dp::BF16_LANE_WIDTH)
        {
            const auto raw      = dp::load_bf16_raw(row.data() + i);
            const auto [lo, hi] = dp::split_bf16(raw);
            maxv                = dp::max(maxv, dp::abs(dp::bf16_to_f32(lo)));
            maxv                = dp::max(maxv, dp::abs(dp::bf16_to_f32(hi)));
        }
        auto max_ele = dp::reduce_max(maxv);
        while (i < size)
        {
            max_ele = std::max(max_ele, std::abs(dp::scalar_to_float(row[i])));
            i++;
        }
        return max_ele;
    }

} // namespace kernel