#pragma once

#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/simd/dispatcher.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace kernel {

    /**
     * @brief Pack a row-major B matrix into the backend's K-pair VNNI layout.
     *
     * Dispatches at runtime on the kHasAmxBf16 / kHasAvx512Bf16 flags and picks
     * the layout matching the strongest BF16 backend available on the running CPU:
     *
     *  - AMX BF16     — delegates to amx::rhs::matrix_view::align, which walks
     *                   each outer tile of src and re-sub-tiles it into the 32×16
     *                   AMX hardware tiles consumed by _tile_dpbf16ps.
     *  - AVX-512 BF16 — packs each tile via interleave_row_pair so the dpbf16
     *                   broadcast kernels can consume it.
     *  - AVX-512F     — no pre-packed B needed; the shim kernel interleaves
     *                   K-pairs inline during gemm.
     *
     * @param src Row-major B exposed through a tiled view
     * @param dst Destination tiled view; same outer dimensions as src
     */
    inline void pack_b(
        tiled::matrix_view<__bf16, row_major, row_major> src,
        tiled::matrix_view<__bf16, row_major, row_major> dst)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.align(dst);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            // Not implemented
            return;
        }
#endif
    namespace stdrv = std::ranges::views;
    for (auto ti : stdrv::iota(std::size_t{}, src.horizontal_tiles()))
        for (auto tj : stdrv::iota(std::size_t{}, src.vertical_tiles()))
        {
            auto input_tile  = src.tile(ti, tj);
            auto output_tile = dst.tile(ti, tj);
            std::ranges::copy(input_tile.data(), output_tile.data_handle());
        }

}

    inline void pack_b(tiled::matrix<__bf16, row_major, row_major>& src)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.align();
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.interleave_row_pair();
            return;
        }
#endif
#if defined(__ARM_FEATURE_SVE)
#elif defined(__ARM_NEON)
        src.interleave_row_pair();
#endif
    }

    inline void pack_b(tiled::row_row_major_numa_bf16& src)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.align();
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.interleave_row_pair();
            return;
        }
#endif
        // This is the overload production weight loading actually uses -- FFN
        // w1/w2/w3, lm_head, and GQA wq/wk/wv/wo are all row_row_major_numa_bf16.
        // NEON's gemm_rm_rm_pack walks B in row pairs, so the weights must be
        // interleaved here exactly as the tiled::matrix overload above does; SVE2
        // reads B row-major and correctly does nothing.
#if defined(__ARM_FEATURE_SVE)
#elif defined(__ARM_NEON)
        src.interleave_row_pair();
#endif
    }

    /** int8 variant: AMX machines get the AMX-INT8 tile layout, AVX-512
        machines the K-quad interleave consumed by the vpdpbusd kernels. */
    inline void pack_b(tiled::row_row_major_numa_int8& src)
    {
#ifdef __AMX_INT8__
        if (simd::dispatch::kHasAmxInt8)
        {
            amx::rhs::matrix_view<std::int8_t, row_major, row_major>{ src }.align();
            return;
        }
#endif
#ifdef __AVX512VNNI__
        if (simd::dispatch::kHasAvx512Vnni)
        {
            src.interleave_row_quad();
            return;
        }
#endif
    }

    inline void pack_b(
        tiled::row_row_major_numa_bf16& src,
        tiled::row_row_major_numa_bf16& dst,
        std::size_t merge_tile_index,
        std::size_t tiles_to_copy)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.align(
                dst,
                merge_tile_index,
                tiles_to_copy);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.interleave_row_pair(dst, merge_tile_index, tiles_to_copy);
            return;
        }
#endif
#if defined(__ARM_FEATURE_SVE)
        src.copy_tiles(dst, merge_tile_index, tiles_to_copy);
#elif defined(__ARM_NEON)
        src.interleave_row_pair(dst, merge_tile_index, tiles_to_copy);
        return;
#else
        namespace stdrv = std::ranges::views;
        for (auto ti : stdrv::iota(std::size_t{}, tiles_to_copy))
        {
            for (auto tj : stdrv::iota(std::size_t{}, src.vertical_tiles()))
            {
                auto input_tile  = src.tile(ti, tj);
                auto output_tile = dst.tile(ti + merge_tile_index, tj);
                std::ranges::copy(input_tile.data(), output_tile.data_handle());
            }
        }
#endif
    }
    

    /** Batch variant: copy tiles_to_copy tiles starting at src_tile_index of src
        into dst starting at merge_tile_index. */
    inline void pack_b(
        tiled::row_row_major_numa_bf16& src,
        tiled::row_row_major_numa_bf16& dst,
        std::size_t src_tile_index,
        std::size_t merge_tile_index,
        std::size_t tiles_to_copy)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }
                .align(dst, src_tile_index, merge_tile_index, tiles_to_copy);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.interleave_row_pair(dst, src_tile_index, merge_tile_index, tiles_to_copy);
            return;
        }
#endif
#if defined(__ARM_FEATURE_SVE)
        src.copy_tiles(dst, src_tile_index, merge_tile_index, tiles_to_copy);
#elif defined(__ARM_NEON)
        src.interleave_row_pair(dst, src_tile_index, merge_tile_index, tiles_to_copy);
        return;
#endif
    }

    /** Column-window variant: copy only source column tile src_col_tile (one KV
        head of a V_out part) into dst column tile dst_col_tile, so a head can
        land in a cache part holding fewer heads than the source part. */
    inline void pack_b(
        tiled::row_row_major_numa_bf16& src,
        tiled::row_row_major_numa_bf16& dst,
        std::size_t src_tile_index,
        std::size_t merge_tile_index,
        std::size_t tiles_to_copy,
        std::size_t src_col_tile,
        std::size_t dst_col_tile)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.align(
                dst,
                src_tile_index,
                merge_tile_index,
                tiles_to_copy,
                src_col_tile,
                dst_col_tile);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.interleave_row_pair(
                dst,
                src_tile_index,
                merge_tile_index,
                tiles_to_copy,
                src_col_tile,
                dst_col_tile);
            return;
        }
#endif
#if defined(__ARM_FEATURE_SVE)
        src.copy_tiles(
            dst,
            src_tile_index,
            merge_tile_index,
            tiles_to_copy,
            src_col_tile,
            dst_col_tile);
#elif defined(__ARM_NEON)
        src.interleave_row_pair(
            dst,
            src_tile_index,
            merge_tile_index,
            tiles_to_copy,
            src_col_tile,
            dst_col_tile);
        return;
#endif
    }

    inline void transpose_and_pack_b(
        tiled::row_row_major_numa_bf16& src,
        tiled::row_row_major_numa_bf16& dst,
        std::size_t merge_tile_index,
        std::size_t tiles_to_copy)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.transpose_and_align(
                dst,
                merge_tile_index,
                tiles_to_copy);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.transpose_and_interleave_row_pair(dst, merge_tile_index, tiles_to_copy);
            return;
        }
#endif

#if defined(__ARM_FEATURE_SVE)
        src.transpose_copy_tiles(dst, merge_tile_index, tiles_to_copy);
#elif defined(__ARM_NEON)
        src.transpose_and_interleave_row_pair(dst, merge_tile_index, tiles_to_copy);
        return;
#else
        src.transpose(dst, merge_tile_index, tiles_to_copy);
#endif
    }

    /** Batch variant: transpose tiles_to_copy tiles starting at src_tile_index of
        src into dst starting at merge_tile_index. */
    inline void transpose_and_pack_b(
        tiled::row_row_major_numa_bf16& src,
        tiled::row_row_major_numa_bf16& dst,
        std::size_t src_tile_index,
        std::size_t merge_tile_index,
        std::size_t tiles_to_copy)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }
                .transpose_and_align(dst, src_tile_index, merge_tile_index, tiles_to_copy);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.transpose_and_interleave_row_pair(
                dst,
                src_tile_index,
                merge_tile_index,
                tiles_to_copy);
            return;
        }
#endif
#if defined(__ARM_FEATURE_SVE)
        src.transpose_copy_tiles(dst, src_tile_index, merge_tile_index, tiles_to_copy);
#elif defined(__ARM_NEON)
        src.transpose_and_interleave_row_pair(dst, src_tile_index, merge_tile_index, tiles_to_copy);
#endif
    }

    /** Column-window variant: transpose only source column tile src_col_tile
        (one KV head of a K_out part) into dst row tile dst_row_tile, so a head
        can land in a cache part holding fewer heads than the source part. */
    inline void transpose_and_pack_b(
        tiled::row_row_major_numa_bf16& src,
        tiled::row_row_major_numa_bf16& dst,
        std::size_t src_tile_index,
        std::size_t merge_tile_index,
        std::size_t tiles_to_copy,
        std::size_t src_col_tile,
        std::size_t dst_row_tile)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.transpose_and_align(
                dst,
                src_tile_index,
                merge_tile_index,
                tiles_to_copy,
                src_col_tile,
                dst_row_tile);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.transpose_and_interleave_row_pair(
                dst,
                src_tile_index,
                merge_tile_index,
                tiles_to_copy,
                src_col_tile,
                dst_row_tile);
            return;
        }
#endif
#if defined(__ARM_FEATURE_SVE)
        src.transpose_copy_tiles(
            dst,
            src_tile_index,
            merge_tile_index,
            tiles_to_copy,
            src_col_tile,
            dst_row_tile);
#elif defined(__ARM_NEON)
        src.transpose_and_interleave_row_pair(
            dst,
            src_tile_index,
            merge_tile_index,
            tiles_to_copy,
            src_col_tile,
            dst_row_tile);
#endif
    }

    inline void update_column(
        tiled::matrix_view<__bf16, row_major, row_major> src,
        std::span<__bf16> column,
        std::size_t column_index,
        std::size_t horizontal_tile_index)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.update_column(
                column,
                column_index,
                horizontal_tile_index);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.update_column(column, column_index, horizontal_tile_index);
            return;
        }
#endif

#if defined(__ARM_FEATURE_SVE)
        src.update_column_linear(column, column_index, horizontal_tile_index);
#else
        src.update_column(column, column_index, horizontal_tile_index);
#endif
    }
    
    inline void update_row(
        tiled::matrix_view<__bf16, row_major, row_major> src,
        std::span<__bf16> row,
        std::size_t row_index,
        std::size_t vertical_tile_index)
    {
#ifdef __AMX_BF16__
        if (simd::dispatch::kHasAmxBf16)
        {
            amx::rhs::matrix_view<__bf16, row_major, row_major>{ src }.update_row(
                row,
                row_index,
                vertical_tile_index);
            return;
        }
#endif
#ifdef __AVX512BF16__
        if (simd::dispatch::kHasAvx512Bf16)
        {
            src.update_row(row, row_index, vertical_tile_index);
            return;
        }
#endif

#if defined(__ARM_FEATURE_SVE)
        src.update_row_linear(row, row_index, vertical_tile_index);
#else
        src.update_row(row, row_index, vertical_tile_index);
#endif
    }

} // namespace kernel
