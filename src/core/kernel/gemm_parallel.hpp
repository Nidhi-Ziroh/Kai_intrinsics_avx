#pragma once

#include "components/config/batch.hpp"
#include "components/rope/rope.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <omp.h>
#include <span>
#include <vector>

namespace kernel {

    namespace gemm_parallel {
        using row_major_matrix_fp32 = basic::matrix_view<float, row_major>;
        using row_major_matrix      = basic::matrix_view<__bf16, row_major>;
        using tiled_matrix_fp32     = tiled::matrix_view<float, row_major, row_major>;
        using tiled_matrix          = tiled::matrix_view<__bf16, row_major, row_major>;

        /**
         * @brief Multiply two tile major matrices and store the result in row_major format.
         *
         * @param c_mat Row major output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Row major Input matrix A
         * @param b_mat Tiled Input matrix B
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief Multiply actual tiles of two tile major matrices and store the result in row_major
         * format.
         *
         * @param c_mat
         * @param c_buff_mat
         * @param a_mat
         * @param b_mat
         * @param total_cores
         * @param core_id
         * @param actual_tiles tm to be multiplied
         * @return std::expected<void, status::error>
         */

        auto gemm_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        /**
         * @brief GEMV variant of @ref gemm_parallel_rm_rm_tm (single activation row).
         *
         * @param c_mat Row major output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Row major Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief Overload of @ref gemm_parallel_rm_rm_tm taking plain row-major @c A and @c C
         * views.
         *
         * Used when the activation matrix is small enough to live outside the tiled layout.
         *
         * @param c_mat Row major output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Row major Input matrix A
         * @param b_mat Tiled Input matrix B
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_rm_rm_tm(
            row_major_matrix c_mat,
            row_major_matrix_fp32 c_buff_mat,
            row_major_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief Multiply two tile major matrices and store the result in tile major format.
         *
         * Same math as @ref gemm_parallel_rm_rm_tm , but the output is written
         * per @c (tm,tn) tile instead of as a row-major strip — preferred when
         * the consumer is itself tile-aware.
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @return std::expected<void, status::error>
         */
        [[maybe_unused]] auto gemm_parallel_tm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief @ref gemm_parallel_tm_rm_tm with a fused bias add.
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias (one row of tiles, broadcast across rows of @c C )
         * @param actual_tiles Number of valid row-tiles in @c A ; tiles past this index are skipped
         *                     (used to mask padding rows beyond the real sequence length)
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_tm_rm_tm_bias(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t actual_tiles,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief @ref gemm_parallel_tm_rm_tm_bias with RoPE applied to the output.
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @param rope Rotary positional embedding operator
         * @param sequence_number Index of the first token in @c A within the global sequence
         * @param actual_tiles Number of valid row-tiles in @c A
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_tm_rm_tm_bias_rope(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            operations::rope& rope,
            std::size_t sequence_number,
            std::size_t actual_tiles,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief Batch variant of @ref gemm_parallel_tm_rm_tm_bias_rope .
         *
         * The padded prefill stream packs several prompts back to back, so a
         * single stream offset cannot drive RoPE: each row-tile belongs to a
         * distinct prompt and must be rotated by its own prompt-local position.
         * @c tile_rope_positions supplies that base position per row-tile,
         * indexed by the tile's local index within this partition's window
         * (entry @c tm is the prompt-local position of row-tile @c tm 's first
         * token); the remaining rows of the tile increment from there.
         *
         * @param tile_rope_positions Prompt-local RoPE base position per row-tile;
         *                            must hold at least @c actual_tiles entries.
         */
        auto gemm_parallel_tm_rm_tm_bias_rope_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            operations::rope& rope,
            std::span<const std::size_t> tile_rope_positions,
            std::size_t actual_tiles,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief GEMV variant of @ref gemm_parallel_tm_rm_tm_bias .
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_tm_rm_tm_bias(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief GEMV variant of @ref gemm_parallel_tm_rm_tm_bias_rope (single-token decode path).
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @param rope Rotary positional embedding operator
         * @param sequence_number Position of the decoded token within the global sequence
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_tm_rm_tm_bias_rope(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            operations::rope& rope,
            std::size_t sequence_number,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief @ref gemm_parallel_rm_rm_tm that writes into @c c_mat at column offset @c
         * merging_ptr .
         *
         * Used to concatenate the outputs of several GEMMs into a single wider
         * buffer (for example, when fusing the Q, K and V projections).
         *
         * @param c_mat Row major output matrix (wider than this kernel's contribution)
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param merging_ptr Column offset (in elements) into @c c_mat where this kernel's output
         * begins
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_rm_rm_tm_merging(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t merging_ptr,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        auto gemm_parallel_rm_rm_tm_merging(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t merging_ptr,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        /**
         * @brief GEMV variant of @ref gemm_parallel_rm_rm_tm_merging .
         *
         * @param c_mat Row major output matrix (wider than this kernel's contribution)
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param merging_ptr Column offset (in elements) into @c c_mat where this kernel's output
         * begins
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_rm_rm_tm_merging(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t merging_ptr,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief GEMV that leaves the result in the fp32 accumulator (no bf16 down-conversion).
         *
         * Used when a follow-up kernel will read directly from @c c_buff_mat
         * and the bf16 cast would be wasted work.
         *
         * @param c_buff_mat Intermediate float buffer (final output)
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_rm_rm_tm(
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief @ref gemm_parallel_rm_rm_tm_merging with a fused bias add.
         *
         * @param c_mat Row major output matrix (wider than this kernel's contribution)
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param bias_mat Tiled fp32 bias
         * @param merging_ptr Column offset (in elements) into @c c_mat where this kernel's output
         * begins
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_rm_rm_tm_merging_bias(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t merging_ptr,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        auto gemm_parallel_rm_rm_tm_merging_bias(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t merging_ptr,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        /**
         * @brief K-projection GEMM with fused RMS @c k_norm and RoPE.
         *
         * Computes @c C = A * B in tile-major layout, then applies a per-head
         * RMSNorm scaled by @c k_norm with epsilon @c rms_norm_eps and finally
         * RoPE — the standard Qwen-style key projection.
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B (key weights)
         * @param k_norm Per-feature RMSNorm scale for the key projection
         * @param rms_norm_eps Epsilon used inside the RMSNorm reciprocal
         * @param rope Rotary positional embedding operator
         * @param sequence_number Index of the first token in @c A within the global sequence
         * @param actual_tiles Number of valid row-tiles in @c A
         * @param tile_rope_positions Per-row-tile RoPE base position. Empty (the
         *        default) means one contiguous prompt, i.e. sequence_number +
         *        tm * tile_rows. Batched prefill packs several prompts into the
         *        same buffer, so each row-tile rotates from its own prompt's base.
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_tm_rm_tm_k_norm_rope(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            const std::vector<__bf16>& k_norm,
            const float rms_norm_eps,
            operations::rope& rope,
            std::size_t sequence_number,
            std::size_t actual_tiles,
            std::size_t total_cores,
            std::size_t core_id,
            std::span<const std::size_t> tile_rope_positions = {})
            -> std::expected<void, status::error>;

        /**
         * @brief Q-projection counterpart of @ref gemm_parallel_tm_rm_tm_k_norm_rope .
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B (query weights)
         * @param q_norm Per-feature RMSNorm scale for the query projection
         * @param rms_norm_eps Epsilon used inside the RMSNorm reciprocal
         * @param rope Rotary positional embedding operator
         * @param sequence_number Index of the first token in @c A within the global sequence
         * @param actual_tiles Number of valid row-tiles in @c A
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_tm_rm_tm_q_norm_rope(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            const std::vector<__bf16>& q_norm,
            const float rms_norm_eps,
            operations::rope& rope,
            std::size_t sequence_number,
            std::size_t actual_tiles,
            std::size_t total_cores,
            std::size_t core_id,
            std::span<const std::size_t> tile_rope_positions = {})
            -> std::expected<void, status::error>;

        /**
         * @brief GEMV counterpart of @ref gemm_parallel_tm_rm_tm_q_norm_rope (decode path).
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param q_norm Per-feature RMSNorm scale (query or key, depending on the call site)
         * @param rms_norm_eps Epsilon used inside the RMSNorm reciprocal
         * @param rope Rotary positional embedding operator
         * @param sequence_number Position of the decoded token within the global sequence
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_tm_rm_tm_rope_with_QKnorm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            const std::vector<__bf16>& q_norm,
            const float rms_norm_eps,
            operations::rope& rope,
            std::size_t sequence_number,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief Qwen3-shaped GEMM that writes each (tm,tn) tile into the first
         *        @c tile_cols columns of @c c_mat.tile(tm,tn) .
         *
         * Matches the Qwen3 output addressing where each attention head occupies
         * a fixed-width slice within a per-row tile.
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param actual_tiles Number of valid row-tiles in @c A
         * @return std::expected<void, status::error>
         */
        auto gemm_parallel_rm_rm_tm_qwen3(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t actual_tiles,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief int8 quantized GEMV that accumulates into an int32 buffer.
         *
         * No bf16 down-conversion is performed; the int32 accumulator is the
         * final output and is consumed by a downstream dequantize step.
         *
         * @param c_buff_mat int32 accumulator (final output)
         * @param a_mat Tiled int8 Input matrix A (single row)
         * @param b_mat Tiled int8 Input matrix B
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;
        auto gemv_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& c_buff_mat1,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            tiled::row_row_major_numa_int8& b_mat1,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief int8 quantized GEMV using the merging output layout.
         *
         * @param c_mat bf16 output matrix view (held for layout / dequantize step)
         * @param c_buff_mat int32 accumulator
         * @param a_mat Tiled int8 Input matrix A (single row)
         * @param b_mat Tiled int8 Input matrix B
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_rm_rm_tm_merging_q(
            tiled_matrix c_mat,
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief @ref gemv_parallel_rm_rm_tm_merging_q with the int32 -> bf16
         * dequantize fused into the kernel.
         *
         * Each core dequantizes an output column-tile straight into @c c_mat as
         * soon as that tile's K-reduction completes, so the int32 accumulator is
         * consumed while still hot in cache and the previously separate, serial
         * dequantize pass is eliminated (and now runs across all cores). Results
         * are written at @c out_merging_ptr + tile_column_offset, letting two
         * partitions share one output buffer side-by-side.
         *
         * @param c_mat bf16 output (final, dequantized)
         * @param c_buff_mat int32 accumulator scratch
         * @param a_mat Tiled int8 input A (single row)
         * @param b_mat Tiled int8 input B
         * @param scale_a Activation (input) quantization scale
         * @param scale_b Per-output-column weight scales for this partition
         * @param out_merging_ptr Column offset into @c c_mat for this partition
         * @return std::expected<void, status::error>
         */
        [[maybe_unused]] auto gemv_parallel_rm_rm_tm_merging_dequant_q(
            tiled_matrix c_mat,
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            float scale_a,
            std::span<float> scale_b,
            std::size_t out_merging_ptr,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief Split-K variant of @ref gemv_parallel_rm_rm_tm_merging_dequant_q.
         *
         * For the down projection K (inner dim) is much larger than N (hidden),
         * so when there are fewer output column-tiles than cores the N-parallel
         * kernel leaves cores idle. This variant additionally splits the K
         * reduction across the spare cores: each (output-tile, k-group) pair
         * reduces a contiguous slice of the K tiles into its own private region
         * of @c partial_buff, then combines into the shared @c acc_buff under a
         * per-output-tile lock. The last contributor to a tile (the one that
         * brings the contribution count up to @c k_groups) dequantizes that tile
         * into @c c_mat. The split factor adapts as
         * @c k_groups = max(1, total_cores / n_tiles), clamped to fit the buffers.
         *
         * Unlike a barrier, the per-tile locks only serialize the cores that
         * share an output tile — cores on different tiles (or different NUMA
         * partitions) never wait on each other, and idle cores simply return.
         *
         * @warning Requires @c n_tiles < total_cores (otherwise use the
         * N-parallel @ref gemv_parallel_rm_rm_tm_merging_dequant_q). @c tile_locks
         * and @c filled must each have at least @c n_tiles entries, be shared
         * across the team, initialized (locks via @c omp_init_lock , @c filled to
         * 0) before the parallel region, and the caller must pass slices distinct
         * per NUMA partition.
         *
         * @param c_mat bf16 output (final, dequantized)
         * @param acc_buff shared per-output-tile int32 accumulator (>= N wide)
         * @param partial_buff per-core private int32 partials
         * @param a_mat Tiled int8 input A (single row)
         * @param b_mat Tiled int8 input B
         * @param scale_a Activation (input) quantization scale
         * @param scale_b Per-output-column weight scales for this partition
         * @param out_merging_ptr Column offset into @c c_mat for this partition
         * @param tile_locks Per-output-tile locks (>= n_tiles), one slice per partition
         * @param filled Per-output-tile contribution counters (>= n_tiles)
         * @return std::expected<void, status::error>
         */

        /**
         * @brief @ref gemv_parallel_rm_rm_tm_merging with a fused bias add.
         *
         * @param c_mat Row major output matrix (wider than this kernel's contribution)
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param bias_mat Tiled fp32 bias
         * @param merging_ptr Column offset (in elements) into @c c_mat where this kernel's output
         * begins
         * @return std::expected<void, status::error>
         */
        auto gemv_parallel_rm_rm_tm_merging_bias(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t merging_ptr,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief GEMM with fused bias and GELU activation (MLP up-projection).
         *
         * Writes the activated output into the slice of @c c_mat selected by
         * @c partition_id ; used by MLP layers that split the gate/up
         * projection across partitions in a single wide output.
         *
         * @param c_mat Tiled output matrix containing one or more partitions side by side
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @param partition_id Index of the partition within @c c_mat this kernel writes into
         * @return std::expected<void, status::error>
         */
        auto gemm_bias_gelu_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t partition_id) -> std::expected<void, status::error>;
        auto gemm_bias_gelu_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t partition_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        /**
         * @brief GEMV variant of @ref gemm_bias_gelu_parallel_rm_rm_tm .
         *
         * @param c_mat Tiled output matrix containing one or more partitions side by side
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @param partition_id Index of the partition within @c c_mat this kernel writes into
         * @return std::expected<void, status::error>
         */
        auto gemv_bias_gelu_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t partition_id) -> std::expected<void, status::error>;

        /**
         * @brief GEMM with fused bias add (no activation).
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @return std::expected<void, status::error>
         */
        [[maybe_unused]] auto gemm_bias_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        /**
         * @brief GEMV variant of @ref gemm_bias_parallel_rm_rm_tm .
         *
         * @param c_mat Tiled output matrix
         * @param c_buff_mat Intermediate float buffer
         * @param a_mat Tiled Input matrix A (single row)
         * @param b_mat Tiled Input matrix B
         * @param bias Tiled fp32 bias
         * @return std::expected<void, status::error>
         */
        [[maybe_unused]] auto gemv_bias_parallel_rm_rm_tm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        auto gemm_parallel_tm_rm_tm_bias_rope_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            operations::rope& rope,
            std::size_t total_cores,
            std::size_t core_id,
            configs::batch_config& batch,
            // Half-open request slice [batch_begin, batch_end) this call projects;
            // the defaults cover the whole batch. A restricted slice writes only
            // its own output rows, so two callers on disjoint slices of the same
            // tile never race.
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>;

        /** Qwen3 decode-batch Q: no bias, per-head RMSNorm before RoPE. */
        auto gemm_parallel_tm_rm_tm_q_norm_rope_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            operations::rope& rope,
            const std::vector<__bf16>& q_norm,
            const float rms_norm_eps,
            std::size_t total_cores,
            std::size_t core_id,
            configs::batch_config& batch,
            // Half-open request slice [batch_begin, batch_end) this call projects;
            // the defaults cover the whole batch. A restricted slice writes only
            // its own output rows, so two callers on disjoint slices of the same
            // tile never race.
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>;

        auto gemm_parallel_rm_rm_tm(
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        auto gemm_parallel_rm_rm_tm(
            tiled_matrix_fp32 c1_buff_mat,
            tiled_matrix_fp32 c2_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix c_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        auto gemm_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;
        auto gemm_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles,
            std::size_t actual_tile_start) -> std::expected<void, status::error>;

        auto gemm_swiglu_fused_q(
            tiled::row_row_major_numa_bf16& x_mat,
            tiled::row_row_major_numa_int8& w1_mat,
            tiled::row_row_major_numa_int8& w2_mat,
            std::span<float> scale_w1,
            std::span<float> scale_w2,
            tiled_matrix result,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t partition_id,
            std::size_t node_w1_cols,
            std::size_t block_cols,
            std::size_t actual_tiles,
            std::size_t actual_tile_start) -> std::expected<void, status::error>;

        auto gemm_dequant_fused_q(
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& w3_mat,
            std::span<float> scale_a,
            std::span<float> scale_w3,
            tiled::row_row_major_numa_bf16& result,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t out_col_offset,
            std::size_t block_cols,
            std::size_t num_valid_rows,
            std::size_t actual_tiles,
            std::size_t actual_tile_start) -> std::expected<void, status::error>;
        auto gemv_parallel_rm_rm_tm_merging_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& partial_buffer,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        [[maybe_unused]] auto gemv_parallel_rm_rm_tm_q_kblocked(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;
        auto gemv_parallel_tm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;
        [[maybe_unused]] auto gemm_parallel_tm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        auto gemm_parallel_tm_rm_tm_q_kblocking(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& partial_buffer,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles,
            omp_lock_t* head_locks,
            std::vector<std::uint8_t>& initialized) -> std::expected<void, status::error>;

        [[maybe_unused]] auto gemm_parallel_tm_rm_tm_q_partial(
            tiled::row_row_major_numa_int32& partial_buffer,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        [[maybe_unused]] auto gemm_reduce_partials_tm_tn(
            tiled::row_row_major_numa_int32& c_buff_mat,
            std::vector<tiled::row_row_major_numa_int32>& partial_buffers,
            std::size_t node_base,
            std::size_t group_size,
            std::size_t core_id,
            std::size_t tn_count,
            std::size_t actual_tiles) -> std::expected<void, status::error>;

        auto gemm_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& c_buff_mat1,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            tiled::row_row_major_numa_int8& b_mat1,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>;
        [[maybe_unused]] auto gemv_parallel_tm_rm_tm_q_kblocking(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& partial_buffer,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles,
            omp_lock_t* head_locks,
            std::vector<std::uint8_t>& initialized) -> std::expected<void, status::error>;

        auto gemv_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& c_buff_mat2,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            tiled::row_row_major_numa_int8& b_mat2,
            std::span<float> scale_a,
            std::span<float> scale_w1,
            std::span<float> scale_w2,
            tiled_matrix_fp32 xw1,
            tiled_matrix_fp32 xw2,
            tiled_matrix xw1_bf16,
            tiled_matrix xw2_bf16,
            tiled_matrix result_o1,
            std::size_t partition_id,
            std::size_t block_cols,
            std::size_t total_cores,
            std::size_t core_id) -> void;

        auto gemv_parallel_tm_tm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        auto gemv_parallel_tm_tm_tm_q(
            basic::matrix_view<std::int32_t, row_major> c_buff_tile,
            basic::matrix_view<std::int8_t, row_major> a_tile,
            basic::matrix_view<std::int8_t, row_major> b_tile)
            -> std::expected<void, status::error>;

        auto gemm_parallel_tm_rm_tm_q_padded(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t m_rows) -> std::expected<void, status::error>;
        auto gemm_parallel_tm_rm_tm_q_padded(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;

        auto gemm_parallel_tm_rm_tm_q_padded(
            basic::matrix_view<std::int32_t, row_major> c_buff_tile,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t m_rows) -> std::expected<void, status::error>;

        auto gemm_parallel_tm_tm_tm_q(
            basic::matrix_view<std::int32_t, row_major> c_buff_tile,
            basic::matrix_view<std::int8_t, row_major> a_tile,
            basic::matrix_view<std::int8_t, row_major> b_tile,
            std::size_t m_rows) -> std::expected<void, status::error>;
        auto gemm_parallel_rm_rm_tm(
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>;
        auto gemm_parallel_rm_rm_tm_q(
            tiled::row_row_major_numa_int32& c_buff_mat,
            tiled::row_row_major_numa_int32& c_buff_mat2,
            tiled::row_row_major_numa_int8& a_mat,
            tiled::row_row_major_numa_int8& b_mat,
            tiled::row_row_major_numa_int8& b_mat2,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles,
            std::size_t actual_tile_start) -> std::expected<void, status::error>;
    }; // namespace gemm_parallel
}; // namespace kernel