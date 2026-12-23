#include "gemm_parallel.hpp"
#include "components/config/batch.hpp"
#include "components/rms/qk_norm.hpp"
#include "components/rope/rope.hpp"
#include "core/error/error.hpp"
#include "core/kernel/conversions.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/kernel/fusion.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/amx_ops.hpp"
#include "core/simd/avx512_ops.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/conversions.hpp"
#include "core/utils/logger.hpp"
#include "omp.h"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <expected>
#include <ranges>
#include <set>
#include <span>
#include <utility>
#include <vector>

auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();

#pragma message("Change when testing for AVX")
            // auto* a_ptr = a_mat.data_handle() + (tk * b_mat.tile_rows());

            auto* b_ptr = b_tile.data_handle();
            try
            {
#pragma message("review: a_col_capacity, b_col_capacity as capacity is invalid property for tiles")
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            fp32_to_bf16(
                c_buff_tile.ith_row(r).subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()),
                c_tile.ith_row(r).subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()));
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();

#pragma message("Change when testing for AVX")
            // auto* a_ptr = a_mat.data_handle() + (tk * b_mat.tile_rows());

            auto* b_ptr = b_tile.data_handle();
            try
            {
#pragma message("review: a_col_capacity, b_col_capacity as capacity is invalid property for tiles")
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            fp32_to_bf16(
                c_buff_tile.ith_row(r).subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()),
                c_tile.ith_row(r).subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()));
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    tiled_matrix_fp32 c1_buff_mat,
    tiled_matrix_fp32 c2_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix c_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm           = index_pair.first;
        auto tn           = index_pair.second;
        auto c1_buff_tile = c1_buff_mat.tile(tm, 0);
        auto c2_buff_tile = c2_buff_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile     = a_mat.tile(tm, tk);
            auto b_tile     = b_mat.tile(tk, tn);
            auto b1_tile    = c_mat.tile(tk, tn);
            auto* out_ptr_1 = c1_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* out_ptr_2 = c2_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr     = a_tile.data_handle();
            auto* b_ptr     = b_tile.data_handle();
            auto* b1_ptr    = b1_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr_1,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c1_buff_tile.capacity_col(),
                    tk > 0);
                simd::dispatch::gemm_bf16(
                    out_ptr_2,
                    a_ptr,
                    b1_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c2_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
#ifndef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemv_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        fp32_to_bf16(
            c_buff_tile.data().subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()),
            c_tile.data().subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()));
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm(
    row_major_matrix c_mat,
    row_major_matrix_fp32 c_buff_mat,
    row_major_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.horizontal_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tn     = index_pair.second;
        auto b_tile = b_mat.tile(0, tn);

        auto* out_ptr = c_buff_mat.data_handle() + (tn * b_tile.cols());
        auto* a_ptr   = a_mat.data_handle();
        auto* b_ptr   = b_tile.data_handle();

        try
        {
            simd::dispatch::gemm_bf16(
                out_ptr,
                a_ptr,
                b_ptr,
                a_mat.rows(),
                a_mat.cols(),
                b_tile.cols(),
                a_mat.capacity_col(),
                b_tile.capacity_col(),
                c_buff_mat.capacity_col(),
                false);
        }
        catch (std::exception& e)
        {
            return status::error::construct(status::error_code::invalid_operation, e.what());
        }
    }

    fp32_to_bf16(c_buff_mat.data(), c_mat.data());
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        auto c_tile      = c_mat.tile(tm, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        fp32_to_bf16(c_buff_tile.data(), c_tile.data());
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t actual_tiles,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
    float buff[N];
    float* out                = buff;
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {

        auto tm = index_pair.first;
        if (tm < actual_tiles)
        {
            memset(out, 0, N * sizeof(float));
            auto tn          = index_pair.second;
            auto c_buff_tile = c_buff_mat.tile(tm, tn);
            auto c_tile      = c_mat.tile(tm, tn);
            auto bias_tile   = bias_mat.tile(0, tn);
            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {

                auto a_tile   = a_mat.tile(tm, tk);
                auto b_tile   = b_mat.tile(tk, tn);
                auto* out_ptr = out; // c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.data_handle();

#pragma message("Change when testing for AVX")
                // auto* a_ptr    = a_mat.data_handle() + (tk * b_mat.tile_rows());
                auto* b_ptr    = b_tile.data_handle();
                auto* bias_ptr = bias_tile.data_handle();

                try
                {
                    simd::dispatch::gemm_bf16_bias(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        bias_ptr,
                        a_tile.rows(),
                        a_tile.cols(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.cols(),
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            fp32_to_bf16(out, c_tile.data());
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    operations::rope& rope,
    std::size_t sequence_number,
    std::size_t actual_tiles,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    // Per-thread stack scratch for the fp32 accumulator, matching
    // gemm_parallel_tm_rm_tm_bias_rope_batch: the intermediate stays core-local
    // and never touches the shared @c c_buff_mat, which is now read only for its
    // tile dimensions.
    auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
    float buff[N];
    float* out                = buff;
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
#pragma warning(                                                                                   \
    "TODO: Update the row pointer in embedding so the zero tiles doesn't get multiplied!!")
        if (tm < actual_tiles)
        {
            memset(out, 0, N * sizeof(float));
            auto tn        = index_pair.second;
            auto c_tile    = c_mat.tile(tm, tn);
            auto bias_tile = bias_mat.tile(0, tn);
            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile    = a_mat.tile(tm, tk);
                auto b_tile    = b_mat.tile(tk, tn);
                auto* out_ptr  = buff;
                auto* a_ptr    = a_tile.data_handle();
                auto* b_ptr    = b_tile.data_handle();
                auto* bias_ptr = bias_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16_bias(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        bias_ptr,
                        a_tile.rows(),
                        a_tile.cols(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_mat.tile_cols(),
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            fp32_to_bf16(buff, c_tile.data());
            rope.apply(c_tile, 0, sequence_number + (tm * c_tile.rows()), c_tile.rows());
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope_batch(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    operations::rope& rope,
    std::span<const std::size_t> tile_rope_positions,
    std::size_t actual_tiles,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
    float buff[N];
    float* out                = buff;
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        if (tm < actual_tiles)
        {
            memset(out, 0, N * sizeof(float));
            auto tn = index_pair.second;
            // auto c_buff_tile = c_buff_mat.tile(tm, tn);
            auto c_tile    = c_mat.tile(tm, tn);
            auto bias_tile = bias_mat.tile(0, tn);
            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile    = a_mat.tile(tm, tk);
                auto b_tile    = b_mat.tile(tk, tn);
                auto* out_ptr  = buff; // c_buff_tile.data_handle();
                auto* a_ptr    = a_tile.data_handle();
                auto* b_ptr    = b_tile.data_handle();
                auto* bias_ptr = bias_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16_bias(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        bias_ptr,
                        a_tile.rows(),
                        a_tile.cols(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_mat.tile_cols(),
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            fp32_to_bf16(buff, c_tile.data());
            // Each row-tile belongs to one prompt; rotate from its prompt-local base.
            rope.apply(c_tile, 0, tile_rope_positions[tm], c_tile.rows());
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_tm_rm_tm_bias(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        auto c_tile      = c_mat.tile(tm, tn);
        auto bias_tile   = bias_mat.tile(0, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto* out_ptr  = c_buff_tile.data_handle();
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* bias_ptr = bias_tile.data_handle();
            try
            {
                simd::dispatch::gemv_bf16_bias(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    bias_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        fp32_to_bf16(c_buff_tile.data(), c_tile.data());
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_tm_rm_tm_bias_rope(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    operations::rope& rope,
    std::size_t sequence_number,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        auto c_tile      = c_mat.tile(tm, tn);
        auto bias_tile   = bias_mat.tile(0, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto* out_ptr  = c_buff_tile.data_handle();
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* bias_ptr = bias_tile.data_handle();
            try
            {
                simd::dispatch::gemv_bf16_bias(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    bias_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        fp32_to_bf16(c_buff_tile.data(), c_tile.data());
        rope.apply(c_tile, 0, sequence_number, 1);
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_bias_rope_batch(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    operations::rope& rope,
    std::size_t total_cores,
    std::size_t core_id,
    configs::batch_config& batch,
    std::size_t batch_begin,
    std::size_t batch_end) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    auto row_end              = std::min(batch_end, batch.total_requests());
    if (batch_begin >= row_end) { return {}; }
    // A whole-batch call keeps the historical behaviour (full-tile GEMM and
    // conversion, padded rows included); a slice touches its rows only.
    const bool sliced = batch_begin != 0 || row_end != batch.total_requests();
    // Per-thread stack scratch for the fp32 accumulator, matching the other
    // bias_rope variants: the intermediate stays core-local and never touches the
    // shared c_buff_mat, which is now read only for its tile dimensions.
    auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
    float buff[N];
    float* out = buff;
    for (auto& index_pair : block_indices_vector)
    {
        memset(out, 0, N * sizeof(float));
        auto tm        = index_pair.first;
        auto tn        = index_pair.second;
        auto c_tile    = c_mat.tile(tm, tn);
        auto bias_tile = bias_mat.tile(0, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto* out_ptr  = buff;
            auto* a_ptr    = a_tile.data_handle() + (batch_begin * a_tile.capacity_col());
            auto* b_ptr    = b_tile.data_handle();
            auto* bias_ptr = bias_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16_bias(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    bias_ptr,
                    sliced ? row_end - batch_begin : a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_mat.tile_cols(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        if (sliced)
        {
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                fp32_to_bf16(
                    buff + ((i - batch_begin) * c_buff_mat.tile_cols()),
                    c_tile.ith_row(i));
            }
        }
        else
        {
            fp32_to_bf16(buff, c_tile.data());
        }
        for (std::size_t i = batch_begin; i < row_end; ++i)
        {
            rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_norm_rope_batch(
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
    std::size_t batch_begin,
    std::size_t batch_end) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    auto row_end              = std::min(batch_end, batch.total_requests());
    if (batch_begin >= row_end) { return {}; }

    const bool sliced = batch_begin != 0 || row_end != batch.total_requests();

    auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
    float buff[N];
    float* out = buff;
    for (auto& index_pair : block_indices_vector)
    {
        memset(out, 0, N * sizeof(float));
        auto tm     = index_pair.first;
        auto tn     = index_pair.second;
        auto c_tile = c_mat.tile(tm, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = buff;
            auto* a_ptr   = a_tile.data_handle() + (batch_begin * a_tile.capacity_col());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    sliced ? row_end - batch_begin : a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_mat.tile_cols(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        if (sliced)
        {
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                fp32_to_bf16(
                    buff + ((i - batch_begin) * c_buff_mat.tile_cols()),
                    c_tile.ith_row(i));
            }
        }
        else
        {
            fp32_to_bf16(buff, c_tile.data());
        }
        for (std::size_t i = batch_begin; i < row_end; ++i)
        {
            apply_qk_norm_row(c_tile.ith_row(i), q_norm, rms_norm_eps);
            rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t merging_ptr,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    // Per-core stack scratch for one (tile_rows x b_cols) output block: the fp32
    // accumulator stays core-local and never touches the shared c_buff_mat, which
    // is now read only for its tile dimensions.
    const auto bcols = b_mat.tile_cols();
    auto N           = c_buff_mat.tile_rows() * bcols;
    float buff[N];
    for (auto& index_pair : block_indices_vector)
    {
        auto tm     = index_pair.first;
        auto tn     = index_pair.second;
        auto c_tile = c_mat.tile(tm, 0);
        auto rows   = c_buff_mat.tile(tm, 0).rows();
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = buff;
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    bcols,
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        for (std::size_t r = 0; r < rows; ++r)
        {
            fp32_to_bf16(
                std::span<const float>(buff + (r * bcols), bcols),
                c_tile.ith_row(r).subspan((tn * bcols) + merging_ptr, bcols));
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t merging_ptr,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    // Per-core stack scratch for one (tile_rows x b_cols) output block: the fp32
    // accumulator stays core-local and never touches the shared c_buff_mat, which
    // is now read only for its tile dimensions.
    const auto bcols = b_mat.tile_cols();
    auto N           = c_buff_mat.tile_rows() * bcols;
    float buff[N];
    for (auto& index_pair : block_indices_vector)
    {
        auto tm     = index_pair.first;
        auto tn     = index_pair.second;
        auto c_tile = c_mat.tile(tm, 0);
        auto rows   = c_buff_mat.tile(tm, 0).rows();
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = buff;
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    bcols,
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        for (std::size_t r = 0; r < rows; ++r)
        {
            fp32_to_bf16(
                std::span<const float>(buff + (r * bcols), bcols),
                c_tile.ith_row(r).subspan((tn * bcols) + merging_ptr, bcols));
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t merging_ptr,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemv_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        fp32_to_bf16(
            c_buff_tile.data().subspan(tn * b_mat.tile_cols(), b_mat.tile_cols()),
            c_tile.data().subspan((tn * b_mat.tile_cols()) + merging_ptr, b_mat.tile_cols()));
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm(
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemv_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging_bias(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t merging_ptr,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
        auto bias_tile   = bias_mat.tile(0, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* bias_ptr = bias_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16_bias(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    bias_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            fp32_to_bf16(
                c_buff_tile.ith_row(r).subspan((tn * b_mat.tile_cols()), b_mat.tile_cols()),
                c_tile.ith_row(r).subspan(
                    (tn * b_mat.tile_cols()) + merging_ptr,
                    b_mat.tile_cols()));
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_merging_bias(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t merging_ptr,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
        auto bias_tile   = bias_mat.tile(0, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* bias_ptr = bias_tile.data_handle();
            try
            {
                simd::dispatch::gemm_bf16_bias(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    bias_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            fp32_to_bf16(
                c_buff_tile.ith_row(r).subspan((tn * b_mat.tile_cols()), b_mat.tile_cols()),
                c_tile.ith_row(r).subspan(
                    (tn * b_mat.tile_cols()) + merging_ptr,
                    b_mat.tile_cols()));
        }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_norm_rope(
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
    std::span<const std::size_t> tile_rope_positions) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;

    auto result = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;

        if (tm < actual_tiles)
        {
            auto tn          = index_pair.second;
            auto c_buff_tile = c_buff_mat.tile(tm, tn);
            auto c_tile      = c_mat.tile(tm, tn);

            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile = a_mat.tile(tm, tk);
                auto b_tile = b_mat.tile(tk, tn);

                auto* out_ptr = c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.data_handle();
                auto* b_ptr   = b_tile.data_handle();

                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        a_tile.cols(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            fp32_to_bf16(c_buff_tile.data(), c_tile.data());
            auto [rows, cols] = c_tile.dims();
            apply_qk_norm(rows, cols, c_tile.data_handle(), q_norm, rms_norm_eps);
            // Batched prefill packs several prompts into one buffer, so each
            // row-tile rotates from its own prompt's base position.
            const auto rope_base = tile_rope_positions.empty()
                                       ? sequence_number + (tm * c_tile.rows())
                                       : tile_rope_positions[tm];
            rope.apply(c_tile, 0, rope_base, c_tile.rows());
        }
    }

    return {};
}

auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_k_norm_rope(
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
    std::span<const std::size_t> tile_rope_positions) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;

    auto result = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;

        if (tm < actual_tiles)
        {
            auto tn          = index_pair.second;
            auto c_buff_tile = c_buff_mat.tile(tm, tn);
            auto c_tile      = c_mat.tile(tm, tn);

            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile = a_mat.tile(tm, tk);
                auto b_tile = b_mat.tile(tk, tn);

                auto* out_ptr = c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.data_handle();
                auto* b_ptr   = b_tile.data_handle();

                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        a_tile.cols(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            fp32_to_bf16(c_buff_tile.data(), c_tile.data());
            auto [rows, cols] = c_tile.dims();
            apply_qk_norm(rows, cols, c_tile.data_handle(), k_norm, rms_norm_eps);
            // Batched prefill packs several prompts into one buffer, so each
            // row-tile rotates from its own prompt's base position.
            const auto rope_base = tile_rope_positions.empty()
                                       ? sequence_number + (tm * c_tile.rows())
                                       : tile_rope_positions[tm];
            rope.apply(c_tile, 0, rope_base, c_tile.rows());
        }
    }

    return {};
}

auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_qwen3(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    std::size_t actual_tiles,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;

    auto result = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;

        if (tm < actual_tiles)
        {
            auto tn = index_pair.second;

            auto c_buff_tile = c_buff_mat.tile(tm, tn);
            auto c_tile      = c_mat.tile(tm, tn);

            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile = a_mat.tile(tm, tk);
                auto b_tile = b_mat.tile(tk, tn);

                auto* out_ptr = c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.data_handle();
                auto* b_ptr   = b_tile.data_handle();

                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        a_tile.cols(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
            {
                fp32_to_bf16(
                    c_buff_tile.ith_row(r).subspan(0, b_mat.tile_cols()),
                    c_tile.ith_row(r).subspan(0, b_mat.tile_cols()));
            }
        }
    }

    return {};
}

auto kernel::gemm_parallel::gemv_parallel_tm_rm_tm_rope_with_QKnorm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    const std::vector<__bf16>& q_norm,
    const float rms_norm_eps,
    operations::rope& rope,
    std::size_t sequence_number,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        auto c_tile      = c_mat.tile(tm, tn);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemv_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        fp32_to_bf16(c_buff_tile.data(), c_tile.data());
        auto [rows, cols] = c_tile.dims();
        apply_qk_norm(rows, cols, c_tile.data_handle(), q_norm, rms_norm_eps);
        rope.apply(c_tile, 0, sequence_number, 1);
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            #ifdef INTEL_PLATFORM
            try
            { 
                simd::dispatch::gemv_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
                    
            }
            
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
            #endif
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemv_parallel_tm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
#if NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        for (auto tk : stdrv::iota(std::size_t{}, b_mat.horizontal_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemv_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemv_parallel_tm_tm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.horizontal_tiles());
#if NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tk = index_pair.second;
        for (auto tn : stdrv::iota(std::size_t{}, b_mat.vertical_tiles()))
        {
            auto c_buff_tile = c_buff_mat.tile(tm, tn);

            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemv_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    b_tile.rows(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    false);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemv_parallel_tm_tm_tm_q(
    basic::matrix_view<std::int32_t, row_major> c_buff_tile,
    basic::matrix_view<std::int8_t, row_major> a_tile,
    basic::matrix_view<std::int8_t, row_major> b_tile) -> std::expected<void, status::error>
{

    auto* out_ptr = c_buff_tile.data_handle();
    auto* a_ptr   = a_tile.data_handle();
    auto* b_ptr   = b_tile.data_handle();
    try
    {
        simd::dispatch::gemv_i8(
            out_ptr,
            a_ptr,
            b_ptr,
            b_tile.rows(),
            b_tile.cols(),
            a_tile.capacity_col(),
            b_tile.capacity_col(),
            c_buff_tile.capacity_col(),
            false);
    }
    catch (std::exception& e)
    {
        return status::error::construct(status::error_code::invalid_operation, e.what());
    }

    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_padded(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t m_rows) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
#if NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        for (auto tk : stdrv::iota(std::size_t{}, b_mat.horizontal_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    m_rows,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_padded(
    basic::matrix_view<std::int32_t, row_major> c_buff_tile,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t m_rows) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());
#if NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    // One (tm, tn) block per core in the padded decode config, so every iteration
    // targets the same caller-supplied output tile.
    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;
        for (auto tk : stdrv::iota(std::size_t{}, b_mat.horizontal_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    m_rows,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_padded(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
#if NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, tn);
        for (auto tk : stdrv::iota(std::size_t{}, b_mat.horizontal_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_tm_tm_q(
    basic::matrix_view<std::int32_t, row_major> c_buff_tile,
    basic::matrix_view<std::int8_t, row_major> a_tile,
    basic::matrix_view<std::int8_t, row_major> b_tile,
    std::size_t m_rows) -> std::expected<void, status::error>
{

    auto* out_ptr = c_buff_tile.data_handle();
    auto* a_ptr   = a_tile.data_handle();
    auto* b_ptr   = b_tile.data_handle();
    try
    {
        simd::dispatch::gemm_i8(
            out_ptr,
            a_ptr,
            b_ptr,
            m_rows,
            b_tile.rows(),
            b_tile.cols(),
            a_tile.capacity_col(),
            b_tile.capacity_col(),
            c_buff_tile.capacity_col(),
            false);
    }
    catch (std::exception& e)
    {
        return status::error::construct(status::error_code::invalid_operation, e.what());
    }

    return {};
}
auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_q_kblocked(
    tiled::row_row_major_numa_int32& partial_buffer,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        b_mat.horizontal_tiles(),
        b_mat.vertical_tiles());
#if NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tk          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = partial_buffer.tile(0, tn);

        auto a_tile   = a_mat.tile(0, 0);
        auto b_tile   = b_mat.tile(tk, tn);
        auto* out_ptr = c_buff_tile.data_handle();
        auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
        auto* b_ptr   = b_tile.data_handle();
        try
        {
            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr,
                a_tile.cols(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                true);
        }
        catch (std::exception& e)
        {
            return status::error::construct(status::error_code::invalid_operation, e.what());
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int32& c_buff_mat1,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    tiled::row_row_major_numa_int8& b_mat1,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    // GEMV fuses two output projections (e.g. SwiGLU w1 + w2) that share the
    // same int8 input vector `a_mat`. Loading the A tile once and issuing both
    // _tile_dpbssd accumulations back-to-back keeps A resident in the AMX tile
    // register and lets the two independent matmuls overlap.
    //
    // The work assignment is the rows == 1 case of get_gemm_block_indices: a
    // contiguous range of output column-tiles. We compute it inline so we do
    // not heap-allocate the index vector on every call inside the OMP region
    // (which contends the allocator across all cores).
    const std::size_t cols     = b_mat.vertical_tiles();
    const std::size_t per_core = cols / total_cores;
    const std::size_t rem      = cols % total_cores;
    const std::size_t start    = core_id * per_core;
    const std::size_t end      = start + per_core;
    const std::size_t k_tiles  = a_mat.vertical_tiles();

    auto c_buff_tile  = c_buff_mat.tile(0, 0);
    auto c_buff_tile1 = c_buff_mat1.tile(0, 0);

    auto accumulate_col = [&](std::size_t tn)
    {
        for (auto tk : stdrv::iota(std::size_t{}, k_tiles))
        {
            auto a_tile    = a_mat.tile(0, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto b_tile1   = b_mat1.tile(tk, tn);
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* b_ptr1   = b_tile1.data_handle();
            auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* out_ptr1 = c_buff_tile1.data_handle() + (tn * b_tile1.cols());

            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr,
                a_tile.cols(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                tk > 0);
            simd::dispatch::gemv_i8(
                out_ptr1,
                a_ptr,
                b_ptr1,
                a_tile.cols(),
                b_tile1.cols(),
                a_tile.capacity_col(),
                b_tile1.capacity_col(),
                c_buff_tile1.capacity_col(),
                tk > 0);
        }
    };

    try
    {
        for (std::size_t tn = start; tn < end; ++tn) { accumulate_col(tn); }
        // Remainder tiles (cols not evenly divisible) are handed one-per-core
        // to the lowest-numbered cores, matching get_gemm_block_indices.
        if (core_id < rem) { accumulate_col((total_cores * per_core) + core_id); }
    }
    catch (std::exception& e)
    {
        return status::error::construct(status::error_code::invalid_operation, e.what());
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging_q(
    tiled_matrix c_mat,
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    // Single-output int8 GEMV (rows == 1): the per-core work is a contiguous
    // range of output column-tiles, computed inline to avoid heap-allocating
    // the index vector on every call inside the OMP region (which contends the
    // allocator across all cores). `c_mat` is part of the merging API surface
    // but is consumed by the downstream dequantize step, not by this kernel.
    (void)c_mat;
    const std::size_t cols     = b_mat.vertical_tiles();
    const std::size_t per_core = cols / total_cores;
    const std::size_t rem      = cols % total_cores;
    const std::size_t start    = core_id * per_core;
    const std::size_t end      = start + per_core;
    const std::size_t k_tiles  = b_mat.horizontal_tiles();

    auto c_buff_tile = c_buff_mat.tile(0, 0);

    auto accumulate_col = [&](std::size_t tn)
    {
        for (auto tk : stdrv::iota(std::size_t{}, k_tiles))
        {
            auto a_tile   = a_mat.tile(0, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* a_ptr   = a_tile.data_handle() + (tk * b_tile.rows());
            auto* b_ptr   = b_tile.data_handle();
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());

            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr,
                b_tile.rows(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                tk > 0);
        }
    };

    try
    {
        for (std::size_t tn = start; tn < end; ++tn) { accumulate_col(tn); }
        // Remainder tiles (cols not evenly divisible) go one-per-core to the
        // lowest-numbered cores, matching get_gemm_block_indices.
        if (core_id < rem) { accumulate_col((total_cores * per_core) + core_id); }
    }
    catch (std::exception& e)
    {
        return status::error::construct(status::error_code::invalid_operation, e.what());
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int32& partial_buffer,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{

    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        b_mat.horizontal_tiles(),
        b_mat.vertical_tiles());

    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = 0;
        auto tk          = index_pair.second;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);

        auto a_tile   = a_mat.tile(tm, 0);
        auto b_tile   = b_mat.tile(tk, tn);
        auto* out_ptr = partial_buffer.data_handle();
        auto* a_ptr   = a_tile.data_handle() + (tk * b_tile.rows());
        auto* b_ptr   = b_tile.data_handle();
        try
        {
            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr,
                b_tile.rows(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                true);
        }
        catch (std::exception& e)
        {
            return status::error::construct(status::error_code::invalid_operation, e.what());
        }
    }
    return {};
}
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging_dequant_q(
    tiled_matrix c_mat,
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    float scale_a,
    std::span<float> scale_b,
    std::size_t out_merging_ptr,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    // Same rows == 1 contiguous column-tile assignment as
    // gemv_parallel_rm_rm_tm_merging_q, but each tile is dequantized into c_mat
    // as soon as its K-reduction finishes — the int32 accumulator is consumed
    // while still hot and the separate serial dequantize pass is removed.
    const std::size_t cols     = b_mat.vertical_tiles();
    const std::size_t per_core = cols / total_cores;
    const std::size_t rem      = cols % total_cores;
    const std::size_t start    = core_id * per_core;
    const std::size_t end      = start + per_core;
    const std::size_t k_tiles  = a_mat.vertical_tiles();

    auto c_buff_tile  = c_buff_mat.tile(0, 0);
    auto out_row      = c_mat.tile(0, 0).ith_row(0);
    const auto sa_vec = scale_a;

    auto accumulate_and_dequantize_col = [&](std::size_t tn)
    {
        const std::size_t tile_cols = b_mat.tile(0, tn).cols();
        const std::size_t col_off   = tn * tile_cols;
        auto* out_ptr               = c_buff_tile.data_handle() + col_off;

        for (auto tk : stdrv::iota(std::size_t{}, k_tiles))
        {
            auto a_tile = a_mat.tile(0, tk);
            auto b_tile = b_mat.tile(tk, tn);

            simd::dispatch::gemv_i8(
                out_ptr,
                a_tile.data_handle(),
                b_tile.data_handle(),
                a_tile.cols(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                tk > 0);
        }

        // K-reduction for column-tile tn is complete: dequantize int32 -> bf16
        // straight into the merged output position.
        dequantize_row_int32_to_bf16(
            out_row.subspan(out_merging_ptr + col_off, tile_cols).data(),
            out_ptr,
            scale_b.subspan(col_off, tile_cols).data(),
            tile_cols,
            sa_vec);
    };

    try
    {
        for (std::size_t tn = start; tn < end; ++tn) { accumulate_and_dequantize_col(tn); }
        // Remainder tiles (cols not evenly divisible) go one-per-core to the
        // lowest-numbered cores, matching get_gemm_block_indices.
        if (core_id < rem) { accumulate_and_dequantize_col((total_cores * per_core) + core_id); }
    }
    catch (std::exception& e)
    {
        return status::error::construct(status::error_code::invalid_operation, e.what());
    }
    return {};
}
#endif
auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_merging_bias(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t merging_ptr,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;

        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);
        auto bias_tile   = bias_mat.tile(0, tn);

        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile = a_mat.tile(tm, tk);
            auto b_tile = b_mat.tile(tk, tn);

            auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* bias_ptr = bias_tile.data_handle();

            try
            {
                simd::dispatch::gemv_bf16_bias(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    bias_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        fp32_to_bf16(
            c_buff_tile.data().subspan((tn * b_mat.tile_cols()), b_mat.tile_cols()),
            c_tile.data().subspan((tn * b_mat.tile_cols()) + merging_ptr, b_mat.tile_cols()));
    }

    return {};
}

auto kernel::gemm_parallel::gemm_bias_gelu_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t partition_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    auto result = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;

        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);

        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile = a_mat.tile(tm, tk);
            auto b_tile = b_mat.tile(tk, tn);

            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();

            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        const std::size_t block_cols = b_mat.tile_cols();

        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            auto in_row = c_buff_tile.ith_row(r).subspan(tn * block_cols, block_cols);

            auto out_row = c_tile.ith_row(r).subspan(
                (partition_id * c_buff_tile.cols()) + (tn * block_cols),
                block_cols);

            fused_bias_gelu(
                in_row,
                std::span<const float>(bias_mat.data().data() + (tn * block_cols), block_cols),
                out_row);
        }
    }

    return {};
}
auto kernel::gemm_parallel::gemm_bias_gelu_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t partition_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;

    auto result = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;

        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);

        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile = a_mat.tile(tm, tk);
            auto b_tile = b_mat.tile(tk, tn);

            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();

            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        const std::size_t block_cols = b_mat.tile_cols();

        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            auto in_row = c_buff_tile.ith_row(r).subspan(tn * block_cols, block_cols);

            auto out_row = c_tile.ith_row(r).subspan(
                (partition_id * c_buff_tile.cols()) + (tn * block_cols),
                block_cols);

            fused_bias_gelu(
                in_row,
                std::span<const float>(bias_mat.data().data() + (tn * block_cols), block_cols),
                out_row);
        }
    }

    return {};
}

auto kernel::gemm_parallel::gemv_bias_gelu_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t partition_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;

        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);

        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile = a_mat.tile(tm, tk);
            auto b_tile = b_mat.tile(tk, tn);

            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();

            try
            {
                simd::dispatch::gemv_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        const std::size_t block_cols = b_mat.tile_cols();

        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            auto in_row = c_buff_tile.ith_row(r).subspan(tn * block_cols, block_cols);

            auto out_row = c_tile.ith_row(r).subspan(
                (partition_id * c_buff_tile.cols()) + (tn * block_cols),
                block_cols);

            fused_bias_gelu(
                in_row,
                std::span<const float>(bias_mat.data().data() + (tn * block_cols), block_cols),
                out_row);
        }
    }

    return {};
}

auto kernel::gemm_parallel::gemm_bias_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    auto result = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        a_mat.horizontal_tiles(),
        b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;

        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);

        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile = a_mat.tile(tm, tk);
            auto b_tile = b_mat.tile(tk, tn);

            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();

            try
            {
                simd::dispatch::gemm_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        const std::size_t block_cols = b_mat.tile_cols();

        for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
        {
            auto in_row = c_buff_tile.ith_row(r).subspan(tn * block_cols, block_cols);

            auto out_row = c_tile.ith_row(r).subspan(tn * block_cols, block_cols);

            fused_parallel_bias_convert(
                in_row,
                std::span<const float>(bias_mat.data().data() + (tn * block_cols), block_cols),
                out_row);
        }
    }

    return {};
}

auto kernel::gemm_parallel::gemv_bias_parallel_rm_rm_tm(
    tiled_matrix c_mat,
    tiled_matrix_fp32 c_buff_mat,
    tiled_matrix a_mat,
    tiled_matrix b_mat,
    tiled_matrix_fp32 bias_mat,
    std::size_t total_cores,
    std::size_t core_id) -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;

    auto result =
        model_planner::get_gemm_block_indices(total_cores, core_id, 1, b_mat.vertical_tiles());

    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }

    auto block_indices_vector = std::move(result).value();

    for (auto& index_pair : block_indices_vector)
    {
        auto tm = index_pair.first;
        auto tn = index_pair.second;

        auto c_buff_tile = c_buff_mat.tile(tm, 0);
        auto c_tile      = c_mat.tile(tm, 0);

        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile = a_mat.tile(tm, tk);
            auto b_tile = b_mat.tile(tk, tn);

            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();

            try
            {
                simd::dispatch::gemv_bf16(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }

        const std::size_t block_cols = b_mat.tile_cols();

        auto in_row = c_buff_tile.data().subspan(tn * block_cols, block_cols);

        auto out_row = c_tile.data().subspan(tn * block_cols, block_cols);

        fused_parallel_bias_convert(
            in_row,
            std::span<const float>(bias_mat.data().data() + (tn * block_cols), block_cols),
            out_row);
    }

    return {};
}

auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,

        b_mat.vertical_tiles(),
        actual_tiles);
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.second;
        auto tn          = index_pair.first;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles,
    std::size_t actual_tile_start) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
#ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
#endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first + actual_tile_start;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
#pragma message(                                                                                   \
    "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
auto kernel::gemm_parallel::gemm_swiglu_fused_q(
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
    std::size_t actual_tile_start) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    // tn-major traversal: each core owns contiguous weight column-strips and
    // iterates the row-tiles inside them, so a w1/w2 strip is streamed from
    // DRAM once per node instead of once per row-tile (the x strips it re-reads
    // instead are node-shared and small enough to stay in LLC). The pair is
    // read back transposed below.
    auto indices = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        w1_mat.vertical_tiles(),
        actual_tiles);
    #ifdef NDEBUG
    if (!indices)
    {
        LOG_ERROR("Error: {}: ", indices.error().message());
        return std::unexpected(indices.error());
    }
    #endif
    auto block_indices_vector = std::move(indices).value();

    // Thread-local scratch, core-resident. gate/up int32: one
    // (tile_rows x block_cols) tile per projection (replaces the node-sized
    // shared xw1/xw2 int32 buffers). x_q/scale_q: this core's quantized copy
    // of one tm row-strip of x, dense k_cols stride (replaces the node-sized
    // shared input_x_Q buffer and the standalone quantize pass).
    // get_gemm_block_indices hands out blocks tm-major, so each strip is
    // quantized once and reused across this core's tn blocks; quantize_abs_max
    // is deterministic per row, so cores sharing a tm derive identical bytes
    // and scales.
    const std::size_t tile_rows = x_mat.tile_rows();
    const std::size_t k_cols    = x_mat.cols();
    std::vector<std::int32_t> gate_i32(tile_rows * block_cols);
    std::vector<std::int32_t> up_i32(tile_rows * block_cols);
    std::vector<std::int8_t> x_q(tile_rows * k_cols);
    std::vector<float> scale_q(tile_rows);
    std::size_t quantized_tm    = actual_tile_start + actual_tiles; // no match
    const std::size_t merge_off = partition_id * node_w1_cols;

    for (auto& index_pair : block_indices_vector)
    {
        const auto tn = index_pair.first;
        const auto tm = index_pair.second + actual_tile_start;

        const std::size_t m_rows = x_mat.tile(tm, 0).rows();
        if (tm != quantized_tm)
        {
            // The abs-max scale spans the full row (all K chunks), matching
            // the standalone quantize pass this replaces. tn-major traversal
            // re-quantizes a strip once per owned (tn, tm) block; that is
            // O(1/block_cols) of the block's GEMM work.
            for (std::size_t row = 0; row < m_rows; ++row)
            {
                scale_q[row] = kernel::quantize_abs_max(
                    std::span<std::int8_t>(x_q.data() + (row * k_cols), k_cols),
                    x_mat.ith_row((tm * tile_rows) + row).chunk(0));
            }
            quantized_tm = tm;
        }

        // gate = x*W1 and up = x*W2 for this one output tile, accumulated over K
        // into the per-core scratch (dense block_cols stride, offset 0).
        try
        {
            std::size_t k_off = 0;
            for (auto tk : stdrv::iota(std::size_t{}, x_mat.vertical_tiles()))
            {
                auto x_tile  = x_mat.tile(tm, tk);
                auto b1_tile = w1_mat.tile(tk, tn);
                auto b2_tile = w2_mat.tile(tk, tn);
                simd::dispatch::gemm_i8(
                    gate_i32.data(),
                    x_q.data() + k_off,
                    b1_tile.data_handle(),
                    m_rows,
                    x_tile.cols(),
                    b1_tile.cols(),
                    k_cols,
                    b1_tile.capacity_col(),
                    block_cols,
                    tk > 0);
                simd::dispatch::gemm_i8(
                    up_i32.data(),
                    x_q.data() + k_off,
                    b2_tile.data_handle(),
                    m_rows,
                    x_tile.cols(),
                    b2_tile.cols(),
                    k_cols,
                    b2_tile.capacity_col(),
                    block_cols,
                    tk > 0);
                k_off += x_tile.cols();
            }
        }
        catch (std::exception& e)
        {
            return status::error::construct(status::error_code::invalid_operation, e.what());
        }

        // dequant + SwiGLU straight into result, one row at a time, from the
        // thread-local scratch (no node buffer round-trip).
        auto res_tile      = result.tile(tm, 0);
        const auto* sw1    = scale_w1.subspan(tn * block_cols, block_cols).data();
        const auto* sw2    = scale_w2.subspan(tn * block_cols, block_cols).data();
        const auto col_off = merge_off + (tn * block_cols);
        for (std::size_t row = 0; row < m_rows; ++row)
        {
            const auto sa_vec = scale_q[row];
            kernel::fused_dequant_swiglu_row(
                res_tile.ith_row(row).subspan(col_off, block_cols).data(),
                gate_i32.data() + (row * block_cols),
                up_i32.data() + (row * block_cols),
                sw1,
                sw2,
                block_cols,
                sa_vec);
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_dequant_fused_q(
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
    std::size_t actual_tile_start) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    // tn-major traversal, same rationale as gemm_swiglu_fused_q: stream each
    // W3 column-strip from DRAM once per node; the a_mat row-strips re-read
    // per block are node-shared and LLC-resident. Pair read back transposed.
    auto indices = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        w3_mat.vertical_tiles(),
        actual_tiles);
    #ifdef NDEBUG
    if (!indices)
    {
        LOG_ERROR("Error: {}: ", indices.error().message());
        return std::unexpected(indices.error());
    }
    #endif
    auto block_indices_vector = std::move(indices).value();

    // Thread-local int32 scratch: one (tile_rows x block_cols) W3-output tile.
    // Never leaves this core. Replaces the node-sized shared xw3 int32 buffer.
    const std::size_t tile_rows = a_mat.tile_rows();
    std::vector<std::int32_t> acc(tile_rows * block_cols);

    for (auto& index_pair : block_indices_vector)
    {
        const auto tn = index_pair.first;
        const auto tm = index_pair.second + actual_tile_start;

        // W3 GEMM for this one output tile, accumulated over K into scratch
        // (dense block_cols stride, offset 0).
        std::size_t m_rows = 0;
        try
        {
            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile = a_mat.tile(tm, tk);
                auto b_tile = w3_mat.tile(tk, tn);
                m_rows      = a_tile.rows();
                simd::dispatch::gemm_i8(
                    acc.data(),
                    a_tile.data_handle(),
                    b_tile.data_handle(),
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    block_cols,
                    tk > 0);
            }
        }
        catch (std::exception& e)
        {
            return status::error::construct(status::error_code::invalid_operation, e.what());
        }

        // Dequantize each real row's block straight into result (bf16). Padding
        // tile rows (global index >= num_valid_rows) are skipped.
        const auto* sw3          = scale_w3.subspan(tn * block_cols, block_cols).data();
        const std::size_t coloff = out_col_offset + (tn * block_cols);
        const std::size_t rbase  = tm * tile_rows;
        for (std::size_t row = 0; row < m_rows; ++row)
        {
            const std::size_t g = rbase + row;
            if (g >= num_valid_rows) { break; }
            auto dst = result.ith_row(g).chunk(0).subspan(coloff, block_cols);
            kernel::dequantize_row_int32_to_bf16(
                dst.data(),
                acc.data() + (row * block_cols),
                sw3,
                block_cols,
                scale_a[g]);
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int32& c_buff_mat2,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    tiled::row_row_major_numa_int8& b_mat2,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles,
    std::size_t actual_tile_start) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm           = index_pair.first + actual_tile_start;
        auto tn           = index_pair.second;
        auto c_buff_tile  = c_buff_mat.tile(tm, 0);
        auto c_buff_tile2 = c_buff_mat2.tile(tm, 0);
    #pragma message(                                                                               \
        "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto b_tile2   = b_mat2.tile(tk, tn);
            auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* out_ptr2 = c_buff_tile2.data_handle() + (tn * b_tile.cols());
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* b_ptr2   = b_tile2.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
                simd::dispatch::gemm_i8(
                    out_ptr2,
                    a_ptr,
                    b_ptr2,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_rm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int32& c_buff_mat1,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    tiled::row_row_major_numa_int8& b_mat1,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm           = index_pair.first;
        auto tn           = index_pair.second;
        auto c_buff_tile  = c_buff_mat.tile(tm, 0);
        auto c_buff_tile1 = c_buff_mat1.tile(tm, 0);
    #pragma message(                                                                               \
        "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile    = a_mat.tile(tm, tk);
            auto b_tile    = b_mat.tile(tk, tn);
            auto b_tile1   = b_mat1.tile(tk, tn);
            auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
            auto* out_ptr1 = c_buff_tile1.data_handle() + (tn * b_tile.cols());
            auto* a_ptr    = a_tile.data_handle();
            auto* b_ptr    = b_tile.data_handle();
            auto* b_ptr1   = b_tile1.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
                simd::dispatch::gemm_i8(
                    out_ptr1,
                    a_ptr,
                    b_ptr1,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile1.cols(),
                    a_tile.capacity_col(),
                    b_tile1.capacity_col(),
                    c_buff_tile1.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        actual_tiles,
        b_mat.vertical_tiles());
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto block_indices_vector = std::move(result).value();
    for (auto& index_pair : block_indices_vector)
    {
        auto tm          = index_pair.first;
        auto tn          = index_pair.second;
        auto c_buff_tile = c_buff_mat.tile(tm, 0);
    #pragma message(                                                                               \
        "FIX: Handle a_ptr if b_mat is tiled hz, change the loop param to bmat.horizontal_tiles")
        for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
        {
            auto a_tile   = a_mat.tile(tm, tk);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle();
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    a_tile.cols(),
                    b_tile.cols(),
                    a_tile.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    tk > 0);
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_kblocking(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int32& partial_buffer,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles,
    omp_lock_t* head_locks,
    std::vector<std::uint8_t>& initialized) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        b_mat.vertical_tiles(),
        b_mat.horizontal_tiles());
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto block_indices_vector = std::move(result).value();
    std::set<std::size_t> unique_tn;
    for (auto& index_pair : block_indices_vector)
    {
        auto tn = index_pair.first;
        auto tk = index_pair.second;
        for (auto tm : stdrv::iota(std::size_t{}, actual_tiles))
        {
            auto c_buff_tile = partial_buffer.tile(tm, tn);

            auto a_tile   = a_mat.tile(tm, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    b_tile.rows(),
                    b_tile.cols(),
                    a_mat.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    unique_tn.contains(tn));
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        if (!unique_tn.contains(tn)) { unique_tn.insert(tn); }
    }
    // std::set<std::size_t> unique_tn;
    // for (const auto& p : block_indices_vector) { unique_tn.insert(p.second); }
    for (auto tn : unique_tn)
    {
        omp_set_lock(&head_locks[tn]);
        for (int tm = 0; tm < actual_tiles; ++tm)
        {
            auto shared_view = c_buff_mat.tile(tm, 0);
            auto c_buff_tile = partial_buffer.tile(tm, tn);
            if (initialized[tn])
            {
                for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
                {
                    auto dest_row =
                        shared_view.ith_row(r).subspan(tn * c_buff_tile.cols(), c_buff_tile.cols());
                    kernel::accumulate(dest_row, c_buff_tile.ith_row(r));
                }
            }
            else
            {
                for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
                {

                    auto dest_row =
                        shared_view.ith_row(r).subspan(tn * c_buff_tile.cols(), c_buff_tile.cols());
                    std::memcpy(
                        dest_row.data(),
                        c_buff_tile.ith_row(r).data(),
                        c_buff_tile.cols() * 4);
                    // kernel::accumulate(dest_row, c_buff_tile.ith_row(r));
                }
            }
        }
        initialized[tn] = true;

        omp_unset_lock(&head_locks[tn]);
    }
    return {};
}
auto kernel::gemm_parallel::gemm_parallel_tm_rm_tm_q_partial(
    tiled::row_row_major_numa_int32& partial_buffer,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        b_mat.vertical_tiles(),
        b_mat.horizontal_tiles());
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto block_indices_vector = std::move(result).value();
    // First k-tile (tk) of a given output column-tile (tn) overwrites its partial
    // slot; later tk tiles of the same tn accumulate into it.
    std::set<std::size_t> unique_tn;
    for (auto& index_pair : block_indices_vector)
    {
        auto tn = index_pair.first;
        auto tk = index_pair.second;
        for (auto tm : stdrv::iota(std::size_t{}, actual_tiles))
        {
            auto c_buff_tile = partial_buffer.tile(tm, tn);

            auto a_tile   = a_mat.tile(tm, 0);
            auto b_tile   = b_mat.tile(tk, tn);
            auto* out_ptr = c_buff_tile.data_handle();
            auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
            auto* b_ptr   = b_tile.data_handle();
            try
            {
                simd::dispatch::gemm_i8(
                    out_ptr,
                    a_ptr,
                    b_ptr,
                    a_tile.rows(),
                    b_tile.rows(),
                    b_tile.cols(),
                    a_mat.capacity_col(),
                    b_tile.capacity_col(),
                    c_buff_tile.capacity_col(),
                    unique_tn.contains(tn));
            }
            catch (std::exception& e)
            {
                return status::error::construct(status::error_code::invalid_operation, e.what());
            }
        }
        if (!unique_tn.contains(tn)) { unique_tn.insert(tn); }
    }
    return {};
}

auto kernel::gemm_parallel::gemm_reduce_partials_tm_tn(
    tiled::row_row_major_numa_int32& c_buff_mat,
    std::vector<tiled::row_row_major_numa_int32>& partial_buffers,
    std::size_t node_base,
    std::size_t group_size,
    std::size_t core_id,
    std::size_t tn_count,
    std::size_t actual_tiles) -> std::expected<void, status::error>
{
    if (actual_tiles == 0 || group_size == 0 || tn_count == 0) { return {}; }

    // Partition the (tm, tn) output tiles across the node's cores so every tile is
    // reduced and written by exactly one core: concurrent stores into c_buff_mat
    // never alias, which is what makes the merge lock free.
    auto result =
        model_planner::get_gemm_block_indices(group_size, core_id, actual_tiles, tn_count);
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto tile_indices = std::move(result).value();

    // Reused per (tm, tn): the row pointers of each core's partial tile, fed to the
    // single streaming fan-in (count*n reads + n writes, no log2(count) tree
    // re-reads of the full buffer).
    std::vector<const std::int32_t*> srcs(group_size);

    for (const auto& [tm, tn] : tile_indices)
    {
        auto dest_tile         = c_buff_mat.tile(tm, 0);
        auto ref_tile          = partial_buffers[node_base].tile(tm, tn);
        const std::size_t rows = ref_tile.rows();
        const std::size_t cols = ref_tile.cols();

        for (std::size_t r = 0; r < rows; ++r)
        {
            for (std::size_t k = 0; k < group_size; ++k)
            {
                srcs[k] = partial_buffers[node_base + k].tile(tm, tn).ith_row(r).data();
            }
            auto dest_row = dest_tile.ith_row(r).subspan(tn * cols, cols);
            kernel::accumulate_partials_range(dest_row.data(), srcs.data(), group_size, 0, cols);
        }
    }
    return {};
}
auto kernel::gemm_parallel::gemv_parallel_tm_rm_tm_q_kblocking(
    tiled::row_row_major_numa_int32& c_buff_mat,
    tiled::row_row_major_numa_int32& partial_buffer,
    tiled::row_row_major_numa_int8& a_mat,
    tiled::row_row_major_numa_int8& b_mat,
    std::size_t total_cores,
    std::size_t core_id,
    std::size_t actual_tiles,
    omp_lock_t* head_locks,
    std::vector<std::uint8_t>& initialized) -> std::expected<void, status::error>
{
    if (actual_tiles == 0) { return {}; }
    namespace stdrv = std::ranges::views;
    auto result     = model_planner::get_gemm_block_indices(
        total_cores,
        core_id,
        b_mat.vertical_tiles(),
        b_mat.horizontal_tiles());
    #ifdef NDEBUG
    if (!result)
    {
        LOG_ERROR("Error: {}: ", result.error().message());
        return std::unexpected(result.error());
    }
    #endif
    auto block_indices_vector = std::move(result).value();
    std::set<std::size_t> unique_tn;
    for (auto& index_pair : block_indices_vector)
    {
        auto tn = index_pair.first;
        auto tk = index_pair.second;

        auto c_buff_tile = partial_buffer.tile(0, tn);

        auto a_tile   = a_mat.tile(0, 0);
        auto b_tile   = b_mat.tile(tk, tn);
        auto* out_ptr = c_buff_tile.data_handle();
        auto* a_ptr   = a_tile.data_handle() + (tk * b_mat.tile_rows());
        auto* b_ptr   = b_tile.data_handle();

        try
        {
            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr,
                b_tile.rows(),
                b_tile.cols(),
                a_mat.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                unique_tn.contains(tn));
        }
        catch (std::exception& e)
        {
            return status::error::construct(status::error_code::invalid_operation, e.what());
        }

        if (!unique_tn.contains(tn)) { unique_tn.insert(tn); }
    }

    for (auto tn : unique_tn)
    {
        omp_set_lock(&head_locks[tn]);

        auto shared_view = c_buff_mat.tile(0, 0);
        auto c_buff_tile = partial_buffer.tile(0, tn);
        if (initialized[tn])
        {

            auto dest_row =
                shared_view.ith_row(0).subspan(tn * c_buff_tile.cols(), c_buff_tile.cols());
            kernel::accumulate(dest_row, c_buff_tile.ith_row(0));
        }
        else
        {

            auto dest_row =
                shared_view.ith_row(0).subspan(tn * c_buff_tile.cols(), c_buff_tile.cols());
            std::memcpy(dest_row.data(), c_buff_tile.ith_row(0).data(), c_buff_tile.cols() * 4);
        }

        initialized[tn] = true;

        omp_unset_lock(&head_locks[tn]);
    }
    return {};
}

auto kernel::gemm_parallel::gemv_parallel_rm_rm_tm_q(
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
    std::size_t core_id) -> void
{

    const auto sa_vec          = scale_a[0];
    const std::size_t per_core = b_mat.vertical_tiles() / total_cores;
    const std::size_t rem      = b_mat.vertical_tiles() % total_cores;
    const std::size_t start    = core_id * per_core;
    const std::size_t end      = start + per_core;
    auto process_block         = [&](std::size_t tn)
    {
        auto tm           = 0;
        auto c_buff_tile  = c_buff_mat.tile(tm, 0);
        auto c_buff_tile2 = c_buff_mat2.tile(tm, 0);

        auto a_tile    = a_mat.tile(tm, 0);
        auto b_tile    = b_mat.tile(0, tn);
        auto b_tile2   = b_mat2.tile(0, tn);
        auto* out_ptr  = c_buff_tile.data_handle() + (tn * b_tile.cols());
        auto* out_ptr2 = c_buff_tile2.data_handle() + (tn * b_tile.cols());
        auto* a_ptr    = a_tile.data_handle();
        auto* b_ptr    = b_tile.data_handle();
        auto* b_ptr2   = b_tile2.data_handle();

        auto in1_tile         = c_buff_mat.tile(0, 0);
        auto in2_tile         = c_buff_mat2.tile(0, 0);
        auto xw1_tile         = xw1.tile(0, 0);
        auto xw2_tile         = xw2.tile(0, 0);
        auto xw1b_tile        = xw1_bf16.tile(0, 0);
        auto xw2b_tile        = xw2_bf16.tile(0, 0);
        auto res_tile         = result_o1.tile(0, 0);
        const auto merge_skip = partition_id * in1_tile.cols();
        const auto skip_cols  = tn * block_cols;
        auto xw1b_row         = xw1b_tile.ith_row(0).subspan(skip_cols, block_cols);
        auto xw2b_row         = xw2b_tile.ith_row(0).subspan(skip_cols, block_cols);
        auto xw1_row          = xw1_tile.ith_row(0).subspan(skip_cols, block_cols);
        auto xw2_row          = xw2_tile.ith_row(0).subspan(skip_cols, block_cols);
        try
        {

            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr,
                a_tile.cols(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                false);
            dequantize_row(
                xw1_row.data(),
                in1_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
                scale_w1.subspan(skip_cols, block_cols).data(),
                block_cols,
                sa_vec);

            simd::dispatch::gemv_i8(
                out_ptr,
                a_ptr,
                b_ptr2,
                a_tile.cols(),
                b_tile.cols(),
                a_tile.capacity_col(),
                b_tile.capacity_col(),
                c_buff_tile.capacity_col(),
                false);

            dequantize_row(
                xw2_row.data(),
                in1_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
                scale_w2.subspan(skip_cols, block_cols).data(),
                block_cols,
                sa_vec);
            // simd::amx::gemv_rm_rm_tm(
            //     out_ptr,
            //     a_ptr,
            //     b_ptr,
            //     a_tile.cols(),
            //     b_tile.cols(),
            //     a_tile.capacity_col(),
            //     b_tile.capacity_col(),
            //     c_buff_tile.capacity_col(),
            //     false,
            //     xw1_row.data(),
            //     scale_w1.subspan(skip_cols, block_cols).data(),
            //     sa_vec);
            // simd::amx::gemv_rm_rm_tm(
            //     out_ptr2,
            //     a_ptr,
            //     b_ptr2,
            //     a_tile.cols(),
            //     b_tile.cols(),
            //     a_tile.capacity_col(),
            //     b_tile.capacity_col(),
            //     c_buff_tile.capacity_col(),
            //     false,
            //     xw2_row.data(),
            //     scale_w2.subspan(skip_cols, block_cols).data(),
            //     sa_vec);

            // dequantize_row_int32_to_bf16(
            //     xw1b_row.data(),
            //     in1_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
            //     scale_w1.subspan(skip_cols, block_cols).data(),
            //     block_cols,
            //     sa_vec);
            // bf16_to_fp32(xw1b_row, xw1_row);

            // dequantize_row_int32_to_bf16(
            //     xw2b_row.data(),
            //     in2_tile.ith_row(0).subspan(skip_cols, block_cols).data(),
            //     scale_w2.subspan(skip_cols, block_cols).data(),
            //     block_cols,
            //     sa_vec);
            // bf16_to_fp32(xw2b_row, xw2_row);

            fused_swiglu_elementwise_multiply(
                xw1_row,
                xw2_row,
                res_tile.ith_row(0).subspan(merge_skip + skip_cols, block_cols));
        }
        catch (std::exception& e)
        {
            // return status::error::construct(status::error_code::invalid_operation, e.what());
        }
    };
    for (std::size_t tn = start; tn < end; ++tn) { process_block(tn); }
    if (core_id < rem) { process_block((total_cores * per_core) + core_id); }
}
#endif