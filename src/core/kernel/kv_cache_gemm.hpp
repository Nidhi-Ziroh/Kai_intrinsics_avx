#pragma once

#include "components/config/batch.hpp"
#include "components/rms/qk_norm.hpp"
#include "components/rope/rope.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/kernel/pack_b.hpp"
#include "core/kernel/row_ops.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/conversions.hpp"
#include "omp.h"
#include "optimizer/model_planner.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <expected>
#include <limits>
#include <print>
#include <ranges>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace kernel {

    namespace kv_cache {
        using row_major_matrix_fp32 = basic::matrix_view<float, row_major>;
        using row_major_matrix      = basic::matrix_view<__bf16, row_major>;
        using tiled_matrix_fp32     = tiled::matrix_view<float, row_major, row_major>;
        using tiled_matrix          = tiled::matrix_view<__bf16, row_major, row_major>;

        inline auto gemm_parallel_rm_tm_tm_cache_k(
            tiled::matrix_view<__bf16, row_major, row_major> score_mat,
            tiled::matrix_view<float, row_major, row_major> score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles,
            bool convert_score = true) -> std::expected<void, status::error>
        {
            if (actual_tiles == 0) { return {}; }
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                actual_tiles,
                cache_K_mat.vertical_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            for (auto& index_pair : block_indices_vector)
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto tk          = head_index;
                auto tk_cache_k  = kv_head_index;
                auto c_buff_tile = score_buff_mat.tile(tm, 0);
                auto c_tile      = score_mat.tile(tm, 0);

                auto a_tile   = Q_mat.tile(tm, tk);
                auto b_tile   = cache_K_mat.tile(tk_cache_k, tn);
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
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                if (convert_score)
                {
                    for (std::size_t r = 0; r < c_buff_tile.rows(); ++r)
                    {
                        fp32_to_bf16(
                            c_buff_tile.ith_row(r).subspan(
                                tn * cache_K_mat.tile_cols(),
                                cache_K_mat.tile_cols()),
                            c_tile.ith_row(r).subspan(
                                tn * cache_K_mat.tile_cols(),
                                cache_K_mat.tile_cols()));
                    }
                }
            }
            return {};
        }

        /** Maps one Q row-tile of a partition to the prompt (batch position) that owns it. */
        struct tile_prompt
        {
            std::size_t tile_index;      ///< Q row-tile within the partition's Q_out
            std::size_t prompt;          ///< batch position; indexes the per-prompt spans
            std::size_t sequence_number; ///< prompt-local position of the tile's first token
        };

        inline auto gemm_parallel_rm_tm_tm_cache_k(
            tiled::matrix_view<float, row_major, row_major> score_buff_mat,
            tiled_matrix Q_mat,
            std::span<const tile_prompt> tile_map,
            std::span<const tiled_matrix> cache_K,
            std::span<const std::size_t> key_tiles,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            if (tile_map.empty()) { return {}; }
            auto max_key_tiles = std::ranges::max(key_tiles);
            if (max_key_tiles == 0) { return {}; }

            std::vector<std::pair<std::size_t, std::size_t>> active_pairs;
            active_pairs.reserve(tile_map.size() * max_key_tiles);
            for (std::size_t t = 0; t < tile_map.size(); ++t)
            {
                const auto& entry       = tile_map[t];
                const auto tile_cols    = cache_K[entry.prompt].tile_cols();
                const auto causal_end   = entry.sequence_number + score_buff_mat.tile_rows();
                const auto causal_tiles = (causal_end + tile_cols - 1) / tile_cols;
                const auto tn_end       = std::min(key_tiles[entry.prompt], causal_tiles);
                for (std::size_t tn = 0; tn < tn_end; ++tn) { active_pairs.emplace_back(t, tn); }
            }

            const auto per_core  = active_pairs.size() / total_cores;
            const auto remainder = active_pairs.size() % total_cores;
            const auto begin     = (core_id * per_core) + std::min(core_id, remainder);
            const auto end       = begin + per_core + (core_id < remainder ? 1 : 0);

            for (std::size_t w = begin; w < end; ++w)
            {
                const auto& entry = tile_map[active_pairs[w].first];
                auto tn           = active_pairs[w].second;

                auto tm          = entry.tile_index;
                auto cache_K_mat = cache_K[entry.prompt];
                auto tk          = head_index;
                auto tk_cache_k  = kv_head_index;
                auto c_buff_tile = score_buff_mat.tile(tm, 0);

                auto a_tile   = Q_mat.tile(tm, tk);
                auto b_tile   = cache_K_mat.tile(tk_cache_k, tn);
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
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            return {};
        }

        [[maybe_unused]] inline auto gemm_parallel_tm_tm_tm_cache_v(
            tiled_matrix mhaout,
            tiled_matrix_fp32 mhaout_buff_mat,
            tiled_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                score_mat.horizontal_tiles(),
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            for (auto& index_pair : block_indices_vector)
            {
                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn         = head_index;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat.tile(tm, tn);
                auto c_tile      = mhaout.tile(tm, tn);

                auto a_tile   = score_mat.tile(tm, tn);
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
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
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
            }
            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_v_partial_accumulate(
            tiled_matrix mhaout,
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            tiled_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t shared_view_head_index,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            omp_lock_t* head_locks,
            std::size_t actual_tiles) -> std::expected<void, status::error>
        {
            if (actual_tiles == 0) { return {}; }
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                actual_tiles,
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            for (auto& index_pair : block_indices_vector)
            {
                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn         = head_index;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile   = score_mat.tile(tm, 0);
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
                auto* out_ptr = c_buff_tile.data_handle() +
                                (tm * cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols());
                auto* a_ptr = a_tile.data_handle() + (tk * b_tile.rows());
                auto* b_ptr = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        true);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            std::set<std::size_t> unique_tm;
            for (const auto& p : block_indices_vector) { unique_tm.insert(p.first); }
            for (auto tm : unique_tm)
            {
                omp_set_lock(&head_locks[shared_view_head_index]);
                auto shared_view = mhaout.tile(tm, shared_view_head_index);
                kernel::accumulate(
                    shared_view.data(),
                    mhaout_buff_mat_partial.data().subspan(
                        ((tm * cache_V_mat.tile_rows()) * mhaout_buff_mat_partial.cols()),
                        cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols()));
                omp_unset_lock(&head_locks[shared_view_head_index]);
            }
            return {};
        }
        inline auto gemm_parallel_tm_tm_tm_cache_v_partial_accumulate(
            tiled_matrix mhaout,
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            tiled_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t shared_view_head_index,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            omp_lock_t* head_locks,
            std::size_t actual_tiles,
            std::vector<std::vector<std::uint8_t>>& initialized)
            -> std::expected<void, status::error>
        {
            if (actual_tiles == 0) { return {}; }
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                actual_tiles,
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            std::set<std::size_t> unique_tm;

            for (auto& index_pair : block_indices_vector)
            {
                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn         = head_index;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile   = score_mat.tile(tm, 0);
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
                auto* out_ptr = c_buff_tile.data_handle() +
                                (tm * cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols());
                auto* a_ptr = a_tile.data_handle() + (tk * b_tile.rows());
                auto* b_ptr = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        unique_tm.contains(tm));
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
                if (!unique_tm.contains(tm)) { unique_tm.insert(tm); }
            }
            // std::set<std::size_t> unique_tm;
            // for (const auto& p : block_indices_vector) { unique_tm.insert(p.first); }

            for (auto tm : unique_tm)
            {
                omp_set_lock(&head_locks[shared_view_head_index]);
                auto shared_view = mhaout.tile(tm, shared_view_head_index);
                if (initialized[tm][shared_view_head_index] == 0u)
                {
                    fp32_to_bf16(
                        mhaout_buff_mat_partial.data().subspan(
                            ((tm * cache_V_mat.tile_rows()) * mhaout_buff_mat_partial.cols()),
                            cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols()),
                        shared_view.data());
                }
                else
                {
                    kernel::accumulate(
                        shared_view.data(),
                        mhaout_buff_mat_partial.data().subspan(
                            ((tm * cache_V_mat.tile_rows()) * mhaout_buff_mat_partial.cols()),
                            cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols()));
                }
                initialized[tm][shared_view_head_index] = 1u;
                omp_unset_lock(&head_locks[shared_view_head_index]);
            }

            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_v_partial_accumulate(
            tiled_matrix mhaout,
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            tiled_matrix score_mat,
            std::span<const tile_prompt> tile_map,
            std::span<const tiled_matrix> cache_V,
            std::span<const std::size_t> value_tiles,
            std::size_t shared_view_head_index,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            omp_lock_t* head_locks) -> std::expected<void, status::error>
        {
            if (tile_map.empty()) { return {}; }
            auto max_value_tiles = std::ranges::max(value_tiles);
            if (max_value_tiles == 0) { return {}; }

            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                tile_map.size(),
                max_value_tiles);

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            // tm row-tiles this core touched and the (uniform) cache_V row-tile
            // height, used to slice the partial buffer for the locked merge.
            std::set<std::size_t> unique_tm;
            std::size_t tile_rows = 0;
            for (auto& index_pair : block_indices_vector)
            {
                const auto& entry = tile_map[index_pair.first];
                auto tk           = index_pair.second;
                // Work is distributed against the widest prompt; narrower
                // prompts skip the excess value tiles.
                if (tk >= value_tiles[entry.prompt]) { continue; }

                auto tm          = entry.tile_index;
                auto cache_V_mat = cache_V[entry.prompt];
                auto tn          = head_index;
                auto tn_cache_v  = kv_head_index;
                tile_rows        = cache_V_mat.tile_rows();

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile   = score_mat.tile(tm, 0);
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
                auto* out_ptr = c_buff_tile.data_handle() +
                                (tm * cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols());
                auto* a_ptr = a_tile.data_handle() + (tk * b_tile.rows());
                auto* b_ptr = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        true);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
                unique_tm.insert(tm);
            }
            for (auto tm : unique_tm)
            {
                omp_set_lock(&head_locks[shared_view_head_index]);
                auto shared_view = mhaout.tile(tm, shared_view_head_index);
                kernel::accumulate(
                    shared_view.data(),
                    mhaout_buff_mat_partial.data().subspan(
                        (tm * tile_rows * mhaout_buff_mat_partial.cols()),
                        tile_rows * mhaout_buff_mat_partial.cols()));
                omp_unset_lock(&head_locks[shared_view_head_index]);
            }
            return {};
        } // namespace kv_cache

        inline auto gemm_parallel_tm_tm_tm_cache_v_partial(
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            tiled_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t actual_tiles) -> std::expected<void, status::error>
        {
            if (actual_tiles == 0) { return {}; }
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                actual_tiles,
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            // First (tk) tile of a given (tm) row-tile overwrites its partial
            // slot; later tiles accumulate into it.
            std::set<std::size_t> seen_tm;
            for (auto& index_pair : block_indices_vector)
            {
                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile   = score_mat.tile(tm, 0);
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
                auto* out_ptr = c_buff_tile.data_handle() +
                                (tm * cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols());
                auto* a_ptr = a_tile.data_handle() + (tk * b_tile.rows());
                auto* b_ptr = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        seen_tm.contains(tm));
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
                seen_tm.insert(tm);
            }
            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_v_partial(
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            tiled_matrix score_mat,
            std::span<const tile_prompt> tile_map,
            std::span<const tiled_matrix> cache_V,
            std::span<const std::size_t> value_tiles,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            if (tile_map.empty()) { return {}; }
            auto max_value_tiles = std::ranges::max(value_tiles);
            if (max_value_tiles == 0) { return {}; }

            std::vector<std::pair<std::size_t, std::size_t>> active_pairs;
            active_pairs.reserve(tile_map.size() * max_value_tiles);
            for (std::size_t t = 0; t < tile_map.size(); ++t)
            {
                const auto& entry       = tile_map[t];
                const auto tile_rows    = cache_V[entry.prompt].tile_rows();
                const auto causal_end   = entry.sequence_number + score_mat.tile_rows();
                const auto causal_tiles = (causal_end + tile_rows - 1) / tile_rows;
                const auto tk_end       = std::min(value_tiles[entry.prompt], causal_tiles);
                for (std::size_t tk = 0; tk < tk_end; ++tk) { active_pairs.emplace_back(t, tk); }
            }

            const auto per_core  = active_pairs.size() / total_cores;
            const auto remainder = active_pairs.size() % total_cores;
            const auto begin     = (core_id * per_core) + std::min(core_id, remainder);
            const auto end       = begin + per_core + (core_id < remainder ? 1 : 0);

            std::set<std::size_t> seen_tm;
            for (std::size_t w = begin; w < end; ++w)
            {
                const auto& entry = tile_map[active_pairs[w].first];
                auto tk           = active_pairs[w].second;

                auto tm          = entry.tile_index;
                auto cache_V_mat = cache_V[entry.prompt];
                auto tn_cache_v  = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile   = score_mat.tile(tm, 0);
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
                auto* out_ptr = c_buff_tile.data_handle() +
                                (tm * cache_V_mat.tile_rows() * mhaout_buff_mat_partial.cols());
                auto* a_ptr = a_tile.data_handle() + (tk * b_tile.rows());
                auto* b_ptr = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.rows(),
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        seen_tm.contains(tm));
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
                seen_tm.insert(tm);
            }
            return {};
        }

        [[maybe_unused]] inline auto gemv_cache_k(
            row_major_matrix score_mat,
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K,
            std::size_t head_index,
            std::size_t kv_head_index) -> std::expected<void, status::error>
        {
            auto indices = *model_planner::get_gemm_block_idx_for_K_cache(kv_head_index, cache_K);

            auto c_buff_tile = score_buff_mat;
            auto a_tile      = Q_mat.tile(0, head_index);

            for (auto& index_pair : indices)
            {
                auto tk = index_pair.first;
                auto tn = index_pair.second;

                auto cache_K_tile = cache_K.tile(tk, tn);

                auto* out_ptr = c_buff_tile.data_handle() + (tn * cache_K_tile.cols());
                auto* a_ptr   = a_tile.data_handle();
                auto* b_ptr   = cache_K_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.cols(),
                        cache_K_tile.cols(),
                        a_tile.capacity_col(),
                        cache_K_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        tk > 0); // Assuming tk is on order starting with 0
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            fp32_to_bf16(score_buff_mat.data(), score_mat.data());
            return {};
        }

        [[maybe_unused]] inline auto gemv_cache_k_p(
            row_major_matrix score_mat,
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K,
            std::size_t head_index,
            std::size_t kv_head_index) -> std::expected<void, status::error>
        {
            auto indices = *model_planner::get_gemm_block_idx_for_K_cache(kv_head_index, cache_K);

            auto c_buff_tile = score_buff_mat;
            auto a_tile      = Q_mat.tile(0, head_index);

            for (auto& index_pair : indices)
            {
                auto tk = index_pair.first;
                auto tn = index_pair.second;

                auto cache_K_tile = cache_K.tile(tk, tn);

                auto* out_ptr = c_buff_tile.ith_row(head_index).data() + (tn * cache_K_tile.cols());
                auto* a_ptr   = a_tile.data_handle();
                auto* b_ptr   = cache_K_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.cols(),
                        cache_K_tile.cols(),
                        a_tile.capacity_col(),
                        cache_K_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        false); // Assuming tk is on order starting with 0
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            fp32_to_bf16(score_buff_mat.ith_row(head_index), score_mat.ith_row(head_index));
            return {};
        }

        [[maybe_unused]] inline auto gemv_cache_v(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            row_major_matrix score_mat,
            tiled_matrix cache_V,
            std::size_t head_index,
            std::size_t kv_head_index) -> std::expected<void, status::error>
        {
            auto indices = *model_planner::get_gemm_block_idx_for_V_cache(kv_head_index, cache_V);

            auto a_tile      = score_mat;
            auto c_buff_tile = c_buff_mat.tile(0, head_index);
            for (auto& index_pair : indices)
            {
                auto tk = index_pair.first;
                auto tn = index_pair.second;

                auto cache_V_tile = cache_V.tile(tk, tn);

                auto* out_ptr = c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.data_handle() + (tk * cache_V_tile.rows());
                auto* b_ptr   = cache_V_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        cache_V_tile.rows(),
                        cache_V_tile.cols(),
                        a_tile.capacity_col(),
                        cache_V_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        tk > 0); // Assuming tk is on order starting with 0
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            fp32_to_bf16(c_buff_mat.tile(0, head_index).data(), c_mat.tile(0, head_index).data());
            return {};
        }

        [[maybe_unused]] inline auto gemv_cache_v_p(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            row_major_matrix score_mat,
            tiled_matrix cache_V,
            std::size_t head_index,
            std::size_t kv_head_index) -> std::expected<void, status::error>
        {
            auto indices = *model_planner::get_gemm_block_idx_for_V_cache(kv_head_index, cache_V);

            auto a_tile      = score_mat;
            auto c_buff_tile = c_buff_mat.tile(0, head_index);
            for (auto& index_pair : indices)
            {
                auto tk = index_pair.first;
                auto tn = index_pair.second;

                auto cache_V_tile = cache_V.tile(tk, tn);

                auto* out_ptr = c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.ith_row(head_index).data() + (tk * cache_V_tile.rows());
                auto* b_ptr   = cache_V_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        cache_V_tile.rows(),
                        cache_V_tile.cols(),
                        a_tile.capacity_col(),
                        cache_V_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        tk > 0); // Assuming tk is on order starting with 0
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            fp32_to_bf16(c_buff_mat.tile(0, head_index).data(), c_mat.tile(0, head_index).data());
            return {};
        }

        inline auto next_token_compute_and_update_cache_K(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            operations::rope& rope,
            std::size_t sequence_number,
            tiled_matrix cache_K,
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
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }

                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
                rope.apply(c_tile, 0, sequence_number, 1);
                auto cacheK_view = tiled::matrix_view<__bf16, row_major, row_major>{ cache_K };
                kernel::update_column(cacheK_view, c_tile.ith_row(0), sequence_number, tn);
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_K(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            operations::rope& rope,
            std::size_t sequence_number,
            std::vector<tiled::row_row_major_numa_bf16>& cache_K,
            std::size_t cache_part_base,
            std::size_t kv_tile_base,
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
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            const auto cache_tiles_per_part =
                cache_K[cache_part_base].rows() / cache_K[cache_part_base].tile_rows();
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }

                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
                rope.apply(c_tile, 0, sequence_number, 1);
                const auto kv_tile = kv_tile_base + tn;
                auto cacheK_view   = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_K[cache_part_base + (kv_tile / cache_tiles_per_part)]
                };
                kernel::update_column(
                    cacheK_view,
                    c_tile.ith_row(0),
                    sequence_number,
                    kv_tile % cache_tiles_per_part);
            }
            return {};
        }
        inline auto next_token_compute_and_update_cache_K_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            operations::rope& rope,
            std::size_t sequence_number,
            tiled_matrix cache_K,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t batch_no) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());

            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            for (auto& index_pair : block_indices_vector)
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto c_buff_tile = c_buff_mat.ith_row(batch_no).chunk(tn);
                auto c_tile      = c_mat.ith_row(batch_no).chunk(tn);
                auto bias_tile   = bias_mat.tile(0, tn);
                for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
                {
                    auto a_tile    = a_mat.ith_row(batch_no).chunk(tk);
                    auto b_tile    = b_mat.tile(tk, tn);
                    auto* out_ptr  = c_buff_tile.data();
                    auto* a_ptr    = a_tile.data();
                    auto* b_ptr    = b_tile.data_handle();
                    auto* bias_ptr = bias_tile.data_handle();
                    try
                    {
                        simd::dispatch::gemv_bf16_bias(
                            out_ptr,
                            a_ptr,
                            b_ptr,
                            bias_ptr,
                            a_tile.size(),
                            b_tile.cols(),
                            a_tile.size(),
                            b_tile.capacity_col(),
                            c_buff_tile.size(),
                            tk > 0);
                    }
                    catch (std::exception& e)
                    {
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }

                fp32_to_bf16(c_buff_tile, c_tile);
                rope.apply(c_tile, 0, sequence_number);
                auto cacheK_view = tiled::matrix_view<__bf16, row_major, row_major>{ cache_K };
                kernel::update_column(cacheK_view, c_tile, sequence_number, tn);
            }
            return {};
        }
        inline auto next_token_compute_and_update_cache_K_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            operations::rope& rope,
            std::vector<tiled::row_row_major_numa_bf16>& cache_K,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,
            // Row-tile of the cache part this weight's first column tile maps to.
            // Zero when the weight part spans the whole cache part; non-zero when
            // several weight parts share one cache part (the per-NUMA-node Q/K/V
            // split, where each part carries fewer KV heads than the part holds).
            std::size_t cache_tile_offset = 0,
            // Half-open request slice [batch_begin, batch_end) this call projects;
            // the defaults cover the whole batch. A restricted slice writes only
            // its own output rows, so two callers on disjoint slices of the same
            // tile never race.
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());

            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            auto row_end              = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            // A whole-batch call keeps the historical behaviour (full-tile GEMM
            // and conversion, padded rows included); a slice touches its rows only.
            const bool sliced = batch_begin != 0 || row_end != batch.total_requests();
            // Per-core stack scratch for the fp32 accumulator: it stays core-local
            // and never touches the shared c_buff_mat, which is now read only for
            // its tile dimensions.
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
#pragma message("Handle when tm>1")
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
                // A weight part may project more KV heads than one cache part
                // stores (one head per part in the per-node cache layout); the
                // write then spills into the following parts instead of the
                // following row-tiles of one part.
                const auto cache_tiles_per_part = cache_K[0].rows() / cache_K[0].tile_rows();
                const auto cache_kv_tile        = cache_tile_offset + tn;
                const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
                for (std::size_t i = batch_begin; i < row_end; ++i)
                {
                    rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
                    auto cacheK_view = tiled::matrix_view<__bf16, row_major, row_major>{
                        cache_K
                            [(batch.prompt_at(i).prompt_id() *
                              model_planner::partition::attn_cache_KV_parts) +
                             cache_part]
                    };
                    kernel::update_column(
                        cacheK_view,
                        c_tile.ith_row(i),
                        batch.prompt_at(i).sequence_number(),
                        cache_kv_tile % cache_tiles_per_part);
                }
            }
            return {};
        }

        /**
         * @brief Compute the new V row for one decoded token and append it to the V cache.
         *
         * Counterpart of @ref next_token_compute_and_update_cache_K for the V
         * projection: no RoPE is applied to V, and the result lands in
         * @c cache_V at row @c sequence_number via
         * @c amx::rhs::matrix_view::update_row .
         *
         * @param c_mat Tiled bf16 V projection output
         * @param c_buff_mat Tiled fp32 accumulator
         * @param a_mat Activations (tiled bf16, single row)
         * @param b_mat V weight matrix (tiled bf16)
         * @param bias_mat Tiled fp32 bias
         * @param sequence_number Position of the new token; also the cache row written
         * @param cache_V V cache to append into
         * @param total_cores Size of the worker pool
         * @param core_id Index of the calling core
         * @return @c std::expected<void, status::error>
         */
        inline auto next_token_compute_and_update_cache_V(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t sequence_number,
            tiled_matrix cache_V,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
                fp32_to_bf16(c_buff_tile.data(), c_tile.data());

                auto cacheV_view = tiled::matrix_view<__bf16, row_major, row_major>{ cache_V };
                kernel::update_row(cacheV_view, c_tile.ith_row(0), sequence_number, tn);
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_V(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t sequence_number,
            std::vector<tiled::row_row_major_numa_bf16>& cache_V,
            std::size_t cache_part_base,
            std::size_t kv_tile_base,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            const auto cache_tiles_per_part =
                cache_V[cache_part_base].cols() / cache_V[cache_part_base].tile_cols();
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
                fp32_to_bf16(c_buff_tile.data(), c_tile.data());

                const auto kv_tile = kv_tile_base + tn;
                auto cacheV_view   = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_V[cache_part_base + (kv_tile / cache_tiles_per_part)]
                };
                kernel::update_row(
                    cacheV_view,
                    c_tile.ith_row(0),
                    sequence_number,
                    kv_tile % cache_tiles_per_part);
            }
            return {};
        }
        inline auto next_token_compute_and_update_cache_V_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t sequence_number,
            tiled_matrix cache_V,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t batch_no) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            for (auto& index_pair : block_indices_vector)
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto c_buff_tile = c_buff_mat.ith_row(batch_no).chunk(tn);
                auto c_tile      = c_mat.ith_row(batch_no).chunk(tn);
                auto bias_tile   = bias_mat.tile(0, tn);
                for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
                {
                    auto a_tile    = a_mat.ith_row(batch_no).chunk(tk);
                    auto b_tile    = b_mat.tile(tk, tn);
                    auto* out_ptr  = c_buff_tile.data();
                    auto* a_ptr    = a_tile.data();
                    auto* b_ptr    = b_tile.data_handle();
                    auto* bias_ptr = bias_tile.data_handle();
                    try
                    {
                        simd::dispatch::gemv_bf16_bias(
                            out_ptr,
                            a_ptr,
                            b_ptr,
                            bias_ptr,
                            a_tile.size(),
                            b_tile.cols(),
                            a_tile.size(),
                            b_tile.capacity_col(),
                            c_buff_tile.size(),
                            tk > 0);
                    }
                    catch (std::exception& e)
                    {
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
                fp32_to_bf16(c_buff_tile, c_tile);

                auto cacheV_view = tiled::matrix_view<__bf16, row_major, row_major>{ cache_V };
                kernel::update_row(cacheV_view, c_tile, sequence_number, tn);
            }
            return {};
        }
        inline auto next_token_compute_and_update_cache_V_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::vector<tiled::row_row_major_numa_bf16>& cache_V,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,

            std::size_t cache_tile_offset = 0,
            std::size_t batch_begin       = 0,
            std::size_t batch_end         = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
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
                // See the K counterpart: a weight part's heads may span several
                // cache parts; spill across parts instead of column tiles.
                const auto cache_tiles_per_part = cache_V[0].cols() / cache_V[0].tile_cols();
                const auto cache_kv_tile        = cache_tile_offset + tn;
                const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
                for (std::size_t i = batch_begin; i < row_end; ++i)
                {
                    auto cacheV_view = tiled::matrix_view<__bf16, row_major, row_major>{
                        cache_V
                            [(batch.prompt_at(i).prompt_id() *
                              model_planner::partition::attn_cache_KV_parts) +
                             cache_part]
                    };
                    kernel::update_row(
                        cacheV_view,
                        c_tile.ith_row(i),
                        batch.prompt_at(i).sequence_number(),
                        cache_kv_tile % cache_tiles_per_part);
                }
            }
            return {};
        }

        inline auto next_token_project_head_slice_batch(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t head_tile,
            std::size_t col_begin,
            std::size_t col_width,
            configs::batch_config& batch,
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto row_end    = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }

            // Packed AMX rhs subtile geometry (32 rows x 16 cols).
            constexpr std::size_t packed_subtile_cols = 16;
            constexpr std::size_t packed_subtile_area = 32 * 16;

            auto c_tile    = c_mat.tile(0, head_tile);
            auto bias_tile = bias_mat.tile(0, head_tile);

            auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
            float buff[N];
            memset(buff, 0, N * sizeof(float));
            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile   = a_mat.tile(0, tk);
                auto b_tile   = b_mat.tile(tk, head_tile);
                auto* out_ptr = buff;
                auto* a_ptr   = a_tile.data_handle() + (batch_begin * a_tile.capacity_col());
                auto* b_ptr   = b_tile.data_handle() +
                              ((col_begin / packed_subtile_cols) * packed_subtile_area);
                auto* bias_ptr = bias_tile.data_handle() + col_begin;
                try
                {
                    simd::dispatch::gemm_bf16_bias(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        bias_ptr,
                        row_end - batch_begin,
                        a_tile.cols(),
                        col_width,
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        col_width,
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                fp32_to_bf16(
                    buff + ((i - batch_begin) * col_width),
                    c_tile.ith_row(i).subspan(col_begin, col_width));
            }
            return {};
        }

        inline auto next_token_finalize_cache_K_batch(
            tiled_matrix c_mat,
            operations::rope& rope,
            std::vector<tiled::row_row_major_numa_bf16>& cache_K,
            std::size_t head_tile,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,
            std::size_t cache_tile_offset = 0,
            std::size_t batch_begin       = 0,
            std::size_t batch_end         = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            auto row_end = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            auto c_tile                     = c_mat.tile(0, head_tile);
            const auto cache_tiles_per_part = cache_K[0].rows() / cache_K[0].tile_rows();
            const auto cache_kv_tile        = cache_tile_offset + head_tile;
            const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
                auto cacheK_view = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_K
                        [(batch.prompt_at(i).prompt_id() *
                          model_planner::partition::attn_cache_KV_parts) +
                         cache_part]
                };
                kernel::update_column(
                    cacheK_view,
                    c_tile.ith_row(i),
                    batch.prompt_at(i).sequence_number(),
                    cache_kv_tile % cache_tiles_per_part);
            }
            return {};
        }

        inline auto next_token_finalize_cache_V_batch(
            tiled_matrix c_mat,
            std::vector<tiled::row_row_major_numa_bf16>& cache_V,
            std::size_t head_tile,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,
            std::size_t cache_tile_offset = 0,
            std::size_t batch_begin       = 0,
            std::size_t batch_end         = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            auto row_end = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            auto c_tile                     = c_mat.tile(0, head_tile);
            const auto cache_tiles_per_part = cache_V[0].cols() / cache_V[0].tile_cols();
            const auto cache_kv_tile        = cache_tile_offset + head_tile;
            const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                auto cacheV_view = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_V
                        [(batch.prompt_at(i).prompt_id() *
                          model_planner::partition::attn_cache_KV_parts) +
                         cache_part]
                };
                kernel::update_row(
                    cacheV_view,
                    c_tile.ith_row(i),
                    batch.prompt_at(i).sequence_number(),
                    cache_kv_tile % cache_tiles_per_part);
            }
            return {};
        }

        inline auto next_token_finalize_rope_batch(
            tiled_matrix c_mat,
            operations::rope& rope,
            std::size_t head_tile,
            configs::batch_config& batch,
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            auto row_end = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            auto c_tile = c_mat.tile(0, head_tile);
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
            }
            return {};
        }

        inline auto gemv_parallel_tm_tm_tm_cache_k(
            row_major_matrix score_mat,
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_K_mat.vertical_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            for (auto& index_pair : block_indices_vector)
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto tk          = head_index;
                auto tk_cache_k  = kv_head_index;
                auto c_buff_tile = score_buff_mat;
                auto c_tile      = score_mat;

                auto a_tile   = Q_mat.tile(tm, tk);
                auto b_tile   = cache_K_mat.tile(tk_cache_k, tn);
                auto* out_ptr = c_buff_tile.ith_row(0).data() + (tn * b_tile.cols());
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
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                fp32_to_bf16(
                    c_buff_tile.ith_row(0).subspan(tn * b_tile.cols(), b_tile.cols()),
                    c_tile.ith_row(0).subspan(tn * b_tile.cols(), b_tile.cols()));
            }
            return {};
        }
        inline auto gemv_parallel_tm_tm_tm_cache_k(
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_K_mat.vertical_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            for (auto& index_pair : block_indices_vector)
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto tk          = head_index;
                auto tk_cache_k  = kv_head_index;
                auto c_buff_tile = score_buff_mat;

                auto a_tile   = Q_mat.tile(tm, tk);
                auto b_tile   = cache_K_mat.tile(tk_cache_k, tn);
                auto* out_ptr = c_buff_tile.ith_row(0).data() + (tn * b_tile.cols());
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
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            return {};
        }
        [[maybe_unused]] inline auto gemv_parallel_tm_tm_tm_cache_k_batch(
            row_major_matrix score_mat,
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t batch_no) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_K_mat.vertical_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();

            for (auto& index_pair : block_indices_vector)
            {
                auto tm          = index_pair.first;
                auto tn          = index_pair.second;
                auto tk          = head_index;
                auto tk_cache_k  = kv_head_index;
                auto c_buff_tile = score_buff_mat;
                auto c_tile      = score_mat;

                auto a_tile   = Q_mat.tile(tm, tk).ith_row(batch_no % Q_mat.tile_rows());
                auto b_tile   = cache_K_mat.tile(tk_cache_k, tn);
                auto* out_ptr = c_buff_tile.ith_row(batch_no).data() + (tn * b_tile.cols());
                auto* a_ptr   = a_tile.data();
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        a_tile.size(),
                        b_tile.cols(),
                        a_tile.size(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                // fp32_to_bf16(
                //     c_buff_tile.ith_row(batch_no).subspan(tn * b_tile.cols(), b_tile.cols()),
                //     c_tile.ith_row(batch_no).subspan(tn * b_tile.cols(), b_tile.cols()));
            }
            return {};
        }

        [[maybe_unused]] inline auto gemm_parallel_tm_tm_tm_cache_k_batch_grouped(
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::size_t group_head_index,
            std::size_t heads_per_group,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t batch_no,
            std::size_t out_row) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_K_mat.vertical_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            if (block_indices_vector.empty()) { return {}; }

            const std::size_t dk = Q_mat.tile_cols();

            // Per-core stack scratch: the group's Q rows packed into a
            // [heads_per_group x dk] row-major LHS.
            __bf16 q_group[heads_per_group * dk];
            for (std::size_t hg = 0; hg < heads_per_group; ++hg)
            {
                auto q_row =
                    Q_mat.tile(0, group_head_index + hg).ith_row(batch_no % Q_mat.tile_rows());
                std::memcpy(q_group + (hg * dk), q_row.data(), dk * sizeof(__bf16));
            }

            for (auto& index_pair : block_indices_vector)
            {
                auto tn     = index_pair.second;
                auto b_tile = cache_K_mat.tile(kv_head_index, tn);

                auto* out_ptr = score_buff_mat.ith_row(out_row).data() + (tn * b_tile.cols());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        q_group,
                        b_ptr,
                        heads_per_group,
                        dk,
                        b_tile.cols(),
                        dk,
                        b_tile.capacity_col(),
                        score_buff_mat.capacity_col(),
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_k_batch_grouped_tiles(
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::size_t group_head_index,
            std::size_t heads_per_group,
            std::size_t kv_head_index,
            std::size_t tile_begin,
            std::size_t tile_end,
            std::size_t batch_no,
            std::size_t out_row) -> std::expected<void, status::error>
        {
            if (tile_begin >= tile_end) { return {}; }

            const std::size_t dk = Q_mat.tile_cols();

            // Per-core stack scratch: the group's Q rows packed into a
            // [heads_per_group x dk] row-major LHS.
            __bf16 q_group[heads_per_group * dk];
            for (std::size_t hg = 0; hg < heads_per_group; ++hg)
            {
                auto q_row =
                    Q_mat.tile(0, group_head_index + hg).ith_row(batch_no % Q_mat.tile_rows());
                std::memcpy(q_group + (hg * dk), q_row.data(), dk * sizeof(__bf16));
            }

            for (std::size_t tn = tile_begin; tn < tile_end; ++tn)
            {
                auto b_tile = cache_K_mat.tile(kv_head_index, tn);

                auto* out_ptr = score_buff_mat.ith_row(out_row).data() + (tn * b_tile.cols());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        q_group,
                        b_ptr,
                        heads_per_group,
                        dk,
                        b_tile.cols(),
                        dk,
                        b_tile.capacity_col(),
                        score_buff_mat.capacity_col(),
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            return {};
        }

        inline auto gemv_parallel_tm_tm_tm_cache_v_partial_accumulate(
            tiled_matrix mhaout,
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            row_major_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            [[maybe_unused]] omp_lock_t* head_locks,
            [[maybe_unused]] bool* initialized) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            bool acc                  = false;
            for (auto& index_pair : block_indices_vector)
            {

                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile   = score_mat;
                auto b_tile   = cache_V_mat.tile(tk, tn_cache_v);
                auto* out_ptr = c_buff_tile.data_handle();
                auto* a_ptr   = a_tile.ith_row(0).data() + (tk * b_tile.rows());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        acc);
                    acc = true;
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            return {};
        }
        [[maybe_unused]] inline auto gemv_parallel_tm_tm_tm_cache_v_partial_accumulate_batch(
            tiled_matrix mhaout,
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            row_major_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            omp_lock_t* head_locks,
            std::size_t batch_no) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            bool acc                  = false;
            for (auto& index_pair : block_indices_vector)
            {

                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile = score_mat;
                auto b_tile = cache_V_mat.tile(tk, tn_cache_v);
                // Each batch entry accumulates into its own row of the partial buffer
                // so concurrent cores working on different batches never collide.
                auto* out_ptr = c_buff_tile.ith_row(batch_no).data();
                auto* a_ptr   = a_tile.ith_row(batch_no).data() + (tk * b_tile.rows());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        acc);
                    acc = true;
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            // omp_set_lock(&head_locks[head_index]);
            // auto shared_view = mhaout.tile(0, head_index).ith_row(batch_no);
            // kernel::accumulate(shared_view, mhaout_buff_mat_partial.data());
            // omp_unset_lock(&head_locks[head_index]);
            return {};
        }

        [[maybe_unused]] inline auto gemv_parallel_tm_tm_tm_cache_v_partial_accumulate_batch(
            tiled_matrix mhaout,
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            row_major_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t head_index,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            omp_lock_t* head_locks,
            std::size_t batch_no,
            std::size_t out_row) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                cache_V_mat.horizontal_tiles());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            bool acc                  = false;
            for (auto& index_pair : block_indices_vector)
            {

                auto tm         = index_pair.first;
                auto tk         = index_pair.second;
                auto tn_cache_v = kv_head_index;

                auto c_buff_tile = mhaout_buff_mat_partial;

                auto a_tile = score_mat;
                auto b_tile = cache_V_mat.tile(tk, tn_cache_v);
                // The caller assigns each (head, batch) iteration its own
                // @p out_row of the partial buffer (the score row is still
                // selected by @p batch_no), so iterations never collide.
                auto* out_ptr = c_buff_tile.ith_row(out_row).data();
                auto* a_ptr   = a_tile.ith_row(batch_no).data() + (tk * b_tile.rows());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemv_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        b_tile.rows(),
                        b_tile.cols(),
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        c_buff_tile.capacity_col(),
                        acc);
                    acc = true;
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            // omp_set_lock(&head_locks[head_index]);
            // auto shared_view = mhaout.tile(0, head_index).ith_row(batch_no);
            // kernel::accumulate(shared_view, mhaout_buff_mat_partial.data());
            // omp_unset_lock(&head_locks[head_index]);
            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_v_partial_accumulate_batch_grouped(
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            row_major_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::size_t heads_per_group,
            std::size_t kv_head_index,
            std::size_t n_tiles,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t score_row,
            std::size_t out_row) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                std::min(n_tiles, cache_V_mat.horizontal_tiles()));

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            bool acc                  = false;
            for (auto& index_pair : block_indices_vector)
            {
                auto tk     = index_pair.second;
                auto b_tile = cache_V_mat.tile(tk, kv_head_index);

                auto* out_ptr = mhaout_buff_mat_partial.ith_row(out_row).data();
                auto* a_ptr   = score_mat.ith_row(score_row).data() + (tk * b_tile.rows());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        heads_per_group,
                        b_tile.rows(),
                        b_tile.cols(),
                        score_mat.capacity_col(),
                        b_tile.capacity_col(),
                        mhaout_buff_mat_partial.capacity_col(),
                        acc);
                    acc = true;
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_k_batch_grouped_windowed(
            row_major_matrix_fp32 score_buff_mat,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            std::span<const std::size_t> selected_tiles,
            std::size_t group_head_index,
            std::size_t heads_per_group,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t batch_no,
            std::size_t out_row) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                selected_tiles.size());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            if (block_indices_vector.empty()) { return {}; }

            const std::size_t dk = Q_mat.tile_cols();

            // Per-core stack scratch: the group's Q rows packed into a
            // [heads_per_group x dk] row-major LHS.
            __bf16 q_group[heads_per_group * dk];
            for (std::size_t hg = 0; hg < heads_per_group; ++hg)
            {
                auto q_row =
                    Q_mat.tile(0, group_head_index + hg).ith_row(batch_no % Q_mat.tile_rows());
                std::memcpy(q_group + (hg * dk), q_row.data(), dk * sizeof(__bf16));
            }

            for (auto& index_pair : block_indices_vector)
            {
                auto tn     = selected_tiles[index_pair.second];
                auto b_tile = cache_K_mat.tile(kv_head_index, tn);

                auto* out_ptr = score_buff_mat.ith_row(out_row).data() + (tn * b_tile.cols());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        q_group,
                        b_ptr,
                        heads_per_group,
                        dk,
                        b_tile.cols(),
                        dk,
                        b_tile.capacity_col(),
                        score_buff_mat.capacity_col(),
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            return {};
        }

        inline auto gemm_parallel_tm_tm_tm_cache_v_partial_accumulate_batch_grouped_windowed(
            basic::matrix_view<float, row_major> mhaout_buff_mat_partial,
            row_major_matrix score_mat,
            tiled_matrix cache_V_mat,
            std::span<const std::size_t> selected_tiles,
            std::size_t heads_per_group,
            std::size_t kv_head_index,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t score_row,
            std::size_t out_row) -> std::expected<void, status::error>
        {
            auto result = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                selected_tiles.size());

            if (!result) { return std::unexpected(result.error()); }

            auto block_indices_vector = std::move(result).value();
            bool acc                  = false;
            for (auto& index_pair : block_indices_vector)
            {
                auto tk     = selected_tiles[index_pair.second];
                auto b_tile = cache_V_mat.tile(tk, kv_head_index);

                auto* out_ptr = mhaout_buff_mat_partial.ith_row(out_row).data();
                auto* a_ptr   = score_mat.ith_row(score_row).data() + (tk * b_tile.rows());
                auto* b_ptr   = b_tile.data_handle();
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        heads_per_group,
                        b_tile.rows(),
                        b_tile.cols(),
                        score_mat.capacity_col(),
                        b_tile.capacity_col(),
                        mhaout_buff_mat_partial.capacity_col(),
                        acc);
                    acc = true;
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            return {};
        }

        [[maybe_unused]] inline auto flash_attention_decode_partial_batch(
            basic::matrix_view<float, row_major> acc_partial,
            tiled_matrix Q_mat,
            tiled_matrix cache_K_mat,
            tiled_matrix cache_V_mat,
            std::size_t local_head_index,
            std::size_t kv_head_index,
            std::size_t seq_len,
            float scale,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t batch_no,
            float& m_out,
            float& l_out) -> std::expected<void, status::error>
        {
            using dp                = simd::dispatch::default_fp32_ops;
            using cvt               = simd::dispatch::default_bf16_ops;
            constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

            // This core's contiguous slice of key blocks. get_gemm_block_indices
            // with rows == 1 degenerates to a linear range, so compute it directly
            // rather than heap-allocating an index vector on the decode hot path.
            const std::size_t nblocks = cache_K_mat.vertical_tiles();
            const std::size_t per     = nblocks / total_cores;
            const std::size_t rem     = nblocks % total_cores;
            const std::size_t begin   = core_id * per;
            const std::size_t end     = begin + per;

            auto q_row = Q_mat.tile(0, local_head_index).ith_row(batch_no % Q_mat.tile_rows());
            const std::size_t dk = q_row.size();

            auto acc = acc_partial.ith_row(batch_no);
            for (std::size_t j = 0; j < dk; ++j) { acc[j] = 0.0F; }

            float m = NEG_INF;
            float l = 0.0F;

            // Per-core stack scratch: one key block of scores + probabilities.
            const std::size_t block = cache_K_mat.tile_cols();
            float s_scratch[block];
            __bf16 p_scratch[block];

            const auto scale_vec = dp::set1(scale);

            auto run_block = [&](std::size_t tn) -> std::expected<void, status::error>
            {
                const std::size_t key_base = tn * block;
                if (key_base >= seq_len) { return {}; } // wholly past the sequence
                const std::size_t valid = std::min(block, seq_len - key_base);

                auto k_tile            = cache_K_mat.tile(kv_head_index, tn);
                auto v_tile            = cache_V_mat.tile(tn, kv_head_index);
                const std::size_t keys = k_tile.cols();

                try
                {
                    // s = q . K_block  (K is stored transposed: [dk x keys])
                    simd::dispatch::gemv_bf16(
                        s_scratch,
                        q_row.data(),
                        k_tile.data_handle(),
                        dk,
                        keys,
                        dk,
                        k_tile.capacity_col(),
                        keys,
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                // Scale the live prefix, then take its max. Padding keys are never
                // exponentiated: their probability is written as an exact zero below,
                // so the p.V GEMV can still span the whole tile-aligned block.
                {
                    std::size_t i = 0;
                    for (; i + VEC_WIDTH <= valid; i += VEC_WIDTH)
                    {
                        dp::store(s_scratch + i, dp::mul(dp::load(s_scratch + i), scale_vec));
                    }
                    for (; i < valid; ++i) { s_scratch[i] *= scale; }
                }
                const float m_block = row_max_simd(std::span<float>(s_scratch, valid), valid);
                const float m_new   = std::max(m, m_block);
                const float rescale = (m == NEG_INF) ? 0.0F : std::exp(m - m_new);

                // exp(s - m_new) in place + sum, vectorised.
                const float block_sum =
                    exp_subtract_simd(std::span<float>(s_scratch, valid), m_new, valid);
                fp32_to_bf16(
                    std::span<const float>(s_scratch, valid),
                    std::span<__bf16>(p_scratch, valid));
                for (std::size_t i = valid; i < keys; ++i)
                {
                    p_scratch[i] = cvt::scalar_to_bf16(0.0F);
                }

                // Rescale the running numerator, then fold in this block's p.V. On
                // the first live block rescale == 0, zeroing the (already zeroed)
                // accumulator ahead of the accumulating GEMV. rescale == 1 (this
                // block did not raise the max) skips the pass entirely.
                if (rescale != 1.0F)
                {
                    const auto r_vec = dp::set1(rescale);
                    float* ap        = acc.data();
                    std::size_t j    = 0;
                    for (; j + VEC_WIDTH <= dk; j += VEC_WIDTH)
                    {
                        dp::store(ap + j, dp::mul(dp::load(ap + j), r_vec));
                    }
                    for (; j < dk; ++j) { ap[j] *= rescale; }
                }

                try
                {
                    simd::dispatch::gemv_bf16(
                        acc.data(),
                        p_scratch,
                        v_tile.data_handle(),
                        v_tile.rows(),
                        v_tile.cols(),
                        keys,
                        v_tile.capacity_col(),
                        acc_partial.capacity_col(),
                        true);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                l = (l * rescale) + block_sum;
                m = m_new;
                return {};
            };

            for (std::size_t tn = begin; tn < end; ++tn)
            {
                auto st = run_block(tn);
                if (!st) { return st; }
            }
            if (core_id < rem)
            {
                auto st = run_block((total_cores * per) + core_id);
                if (!st) { return st; }
            }

            m_out = m;
            l_out = l;
            return {};
        }

        [[maybe_unused]] inline void flash_attention_combine(
            std::span<float> acc_a,
            float& m_a,
            float& l_a,
            std::span<const float> acc_b,
            float m_b,
            float l_b,
            std::size_t dk)
        {
            constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
            if (m_a == NEG_INF && m_b == NEG_INF) { return; } // both empty

            const float m_new = std::max(m_a, m_b);
            const float wa    = (m_a == NEG_INF) ? 0.0F : std::exp(m_a - m_new);
            const float wb    = (m_b == NEG_INF) ? 0.0F : std::exp(m_b - m_new);

            for (std::size_t j = 0; j < dk; ++j) { acc_a[j] = (acc_a[j] * wa) + (acc_b[j] * wb); }
            l_a = (l_a * wa) + (l_b * wb);
            m_a = m_new;
        }

        [[maybe_unused]] inline auto flash_attention_prefill_batch(
            tiled_matrix mhaout,
            tiled_matrix Q_mat,
            const tile_prompt& entry,
            tiled_matrix cache_K_mat,
            tiled_matrix cache_V_mat,
            std::size_t key_tiles,
            std::size_t local_head_index,
            std::size_t kv_head_index,
            std::size_t out_head_index,
            float scale) -> std::expected<void, status::error>
        {
            using dp                = simd::dispatch::default_fp32_ops;
            using cvt               = simd::dispatch::default_bf16_ops;
            constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

            const auto tm    = entry.tile_index;
            auto q_tile      = Q_mat.tile(tm, local_head_index);
            const auto rows  = q_tile.rows();
            const auto dk    = q_tile.cols();
            const auto block = cache_K_mat.tile_cols(); // == cache_V tile_rows()

            // Causal read horizon in key tiles: the last row of this tile
            // attends keys [0, sequence_number + rows), the same bound the
            // non-flash QK^T / score x V kernels enumerate.
            const auto causal_tiles = (entry.sequence_number + rows + block - 1) / block;
            const auto tn_end       = std::min(key_tiles, causal_tiles);

            auto out_tile = mhaout.tile(tm, out_head_index);
            if (tn_end == 0)
            {
                for (std::size_t r = 0; r < rows; ++r)
                {
                    auto out_row = out_tile.ith_row(r);
                    for (std::size_t j = 0; j < dk; ++j) { out_row[j] = cvt::scalar_to_bf16(0.0F); }
                }
                return {};
            }

            // Per-core stack scratch for one key block of scores/probabilities
            // and the running numerator — nothing of size O(seq_len) is ever
            // materialised (rows=64, block=dk=128 -> ~80KB).
            float s_scratch[rows * block];
            __bf16 p_scratch[rows * block];
            float acc[rows * dk];
            float m_run[rows];
            float l_run[rows];
            std::memset(acc, 0, sizeof(float) * rows * dk);
            for (std::size_t r = 0; r < rows; ++r)
            {
                m_run[r] = NEG_INF;
                l_run[r] = 0.0F;
            }

            const auto scale_vec = dp::set1(scale);

            for (std::size_t tn = 0; tn < tn_end; ++tn)
            {
                auto k_tile = cache_K_mat.tile(kv_head_index, tn);
                auto v_tile = cache_V_mat.tile(tn, kv_head_index);
                try
                {
                    // s = Q_tile . K_block (K stored transposed: [dk x keys]).
                    simd::dispatch::gemm_bf16(
                        s_scratch,
                        q_tile.data_handle(),
                        k_tile.data_handle(),
                        rows,
                        dk,
                        k_tile.cols(),
                        q_tile.capacity_col(),
                        k_tile.capacity_col(),
                        block,
                        false);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }

                const std::size_t key_base = tn * block;
                for (std::size_t r = 0; r < rows; ++r)
                {
                    float* s_row  = s_scratch + (r * block);
                    __bf16* p_row = p_scratch + (r * block);

                    // Row r attends keys [0, sequence_number + r]; positions of
                    // this block past that bound get probability exactly zero
                    // (same horizon as the fused causal softmax).
                    const std::size_t q_pos = entry.sequence_number + r;
                    if (key_base > q_pos)
                    {
                        // Block wholly past this row's horizon: zero probability,
                        // running (m, l, acc) untouched.
                        std::size_t i = 0;
                        for (; i + 16 <= block; i += 16)
                        {
                            cvt::store_bf16_raw(p_row + i, cvt::zero_bf16());
                        }
                        for (; i < block; ++i) { p_row[i] = cvt::scalar_to_bf16(0.0F); }
                        continue;
                    }
                    const std::size_t valid = std::min(block, q_pos - key_base + 1);

                    // Scale the live prefix, then the online-softmax update.
                    {
                        std::size_t i = 0;
                        for (; i + VEC_WIDTH <= valid; i += VEC_WIDTH)
                        {
                            dp::store(s_row + i, dp::mul(dp::load(s_row + i), scale_vec));
                        }
                        for (; i < valid; ++i) { s_row[i] *= scale; }
                    }
                    const float m_block = row_max_simd(std::span<float>(s_row, valid), valid);
                    const float m_new   = std::max(m_run[r], m_block);
                    const float rescale = (m_run[r] == NEG_INF) ? 0.0F : std::exp(m_run[r] - m_new);

                    const float block_sum =
                        exp_subtract_simd(std::span<float>(s_row, valid), m_new, valid);
                    fp32_to_bf16(
                        std::span<const float>(s_row, valid),
                        std::span<__bf16>(p_row, valid));
                    for (std::size_t i = valid; i < block; ++i)
                    {
                        p_row[i] = cvt::scalar_to_bf16(0.0F);
                    }

                    // Rescale the running numerator row; rescale == 1 (max did
                    // not move) skips the pass.
                    if (rescale != 1.0F)
                    {
                        float* acc_row   = acc + (r * dk);
                        const auto r_vec = dp::set1(rescale);
                        std::size_t j    = 0;
                        for (; j + VEC_WIDTH <= dk; j += VEC_WIDTH)
                        {
                            dp::store(acc_row + j, dp::mul(dp::load(acc_row + j), r_vec));
                        }
                        for (; j < dk; ++j) { acc_row[j] *= rescale; }
                    }

                    l_run[r] = (l_run[r] * rescale) + block_sum;
                    m_run[r] = m_new;
                }

                try
                {
                    // acc += p . V_block over the full tile-aligned block; masked
                    // positions carry exact bf16 zeros, as in the non-flash path.
                    simd::dispatch::gemm_bf16(
                        acc,
                        p_scratch,
                        v_tile.data_handle(),
                        rows,
                        v_tile.rows(),
                        v_tile.cols(),
                        block,
                        v_tile.capacity_col(),
                        dk,
                        true);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }

            // Normalise by the final denominator and convert to bf16 straight
            // into the output tile (replaces the tree-reduce + fp32_to_bf16).
            for (std::size_t r = 0; r < rows; ++r)
            {
                const float inv_l    = (l_run[r] > 0.0F) ? (1.0F / l_run[r]) : 0.0F;
                const auto inv_vec   = dp::set1(inv_l);
                const float* acc_row = acc + (r * dk);
                auto out_row         = out_tile.ith_row(r);
                std::size_t j        = 0;
                for (; j + VEC_WIDTH <= dk; j += VEC_WIDTH)
                {
                    cvt::store_bf16(
                        out_row.data() + j,
                        cvt::f32_to_bf16(dp::mul(dp::load(acc_row + j), inv_vec)));
                }
                for (; j < dk; ++j) { out_row[j] = cvt::scalar_to_bf16(acc_row[j] * inv_l); }
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_K_no_rope(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            tiled_matrix_fp32 bias_mat,
            std::size_t sequence_number,
            tiled_matrix cache_K,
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
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }

                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
                auto cacheK_amx_view =
                    amx::rhs::matrix_view<__bf16, row_major, row_major>{ cache_K };

                cacheK_amx_view.update_column(c_tile.ith_row(0), sequence_number, tn);
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_K_with_QKnorm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            const std::vector<__bf16>& k_norm,
            const float rms_norm_eps,
            operations::rope& rope,
            std::size_t sequence_number,
            tiled_matrix cache_K,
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
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }

                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
                auto [rows, cols] = c_tile.dims();
                apply_qk_norm(rows, cols, c_tile.data_handle(), k_norm, rms_norm_eps);

                rope.apply(c_tile, 0, sequence_number, 1);
                auto cacheK_amx_view =
                    amx::rhs::matrix_view<__bf16, row_major, row_major>{ cache_K };

                cacheK_amx_view.update_column(c_tile.ith_row(0), sequence_number, tn);
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_V_with_QKnorm(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t sequence_number,
            tiled_matrix cache_V,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
                auto cacheV_amx_view =
                    amx::rhs::matrix_view<__bf16, row_major, row_major>{ cache_V };

                cacheV_amx_view.update_row(c_tile.ith_row(0), sequence_number, tn);
            }
            return {};
        }

        // No bias, has qk norm, has rope
        inline auto next_token_compute_and_update_cache_K_qwen3(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            operations::rope& rope,
            const std::vector<__bf16>& qk_norm,
            const float rms_norm_eps,
            std::size_t sequence_number,
            std::vector<tiled::row_row_major_numa_bf16>& cache_K,
            std::size_t cache_part_base,
            std::size_t kv_tile_base,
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
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            const auto cache_tiles_per_part =
                cache_K[cache_part_base].rows() / cache_K[cache_part_base].tile_rows();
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }

                fp32_to_bf16(c_buff_tile.data(), c_tile.data());
                {
                    auto [rows, cols] = c_tile.dims();
                    apply_qk_norm(rows, cols, c_tile.data_handle(), qk_norm, rms_norm_eps);
                }
                rope.apply(c_tile, 0, sequence_number, 1);
                const auto kv_tile = kv_tile_base + tn;
                auto cacheK_view   = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_K[cache_part_base + (kv_tile / cache_tiles_per_part)]
                };
                kernel::update_column(
                    cacheK_view,
                    c_tile.ith_row(0),
                    sequence_number,
                    kv_tile % cache_tiles_per_part);
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_V_qwen3(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t sequence_number,
            std::vector<tiled::row_row_major_numa_bf16>& cache_V,
            std::size_t cache_part_base,
            std::size_t kv_tile_base,
            std::size_t total_cores,
            std::size_t core_id) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            const auto cache_tiles_per_part =
                cache_V[cache_part_base].cols() / cache_V[cache_part_base].tile_cols();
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
                fp32_to_bf16(c_buff_tile.data(), c_tile.data());

                const auto kv_tile = kv_tile_base + tn;
                auto cacheV_view   = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_V[cache_part_base + (kv_tile / cache_tiles_per_part)]
                };
                kernel::update_row(
                    cacheV_view,
                    c_tile.ith_row(0),
                    sequence_number,
                    kv_tile % cache_tiles_per_part);
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_K_batch_qwen3(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            operations::rope& rope,
            const std::vector<__bf16>& qk_norm,
            const float rms_norm_eps,
            std::vector<tiled::row_row_major_numa_bf16>& cache_K,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,
            // Row-tile of the cache part this weight's first column tile maps to.
            // Zero when the weight part spans the whole cache part; non-zero when
            // several weight parts share one cache part (the per-NUMA-node Q/K/V
            // split, where each part carries fewer KV heads than the part holds).
            std::size_t cache_tile_offset = 0,
            // Half-open request slice [batch_begin, batch_end) this call projects;
            // the defaults cover the whole batch. A restricted slice writes only
            // its own output rows, so two callers on disjoint slices of the same
            // tile never race.
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());

            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
                return std::unexpected(result.error());
            }
            auto block_indices_vector = std::move(result).value();
            auto row_end              = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            // A whole-batch call keeps the historical behaviour (full-tile GEMM
            // and conversion, padded rows included); a slice touches its rows only.
            const bool sliced = batch_begin != 0 || row_end != batch.total_requests();
            // Per-core stack scratch for the fp32 accumulator: it stays core-local
            // and never touches the shared c_buff_mat, which is now read only for
            // its tile dimensions.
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
                    }
                }
#pragma message("Handle when tm>1")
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
                // A weight part may project more KV heads than one cache part
                // stores (one head per part in the per-node cache layout); the
                // write then spills into the following parts instead of the
                // following row-tiles of one part.
                const auto cache_tiles_per_part = cache_K[0].rows() / cache_K[0].tile_rows();
                const auto cache_kv_tile        = cache_tile_offset + tn;
                const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
                for (std::size_t i = batch_begin; i < row_end; ++i)
                {
                    apply_qk_norm_row(c_tile.ith_row(i), qk_norm, rms_norm_eps);
                    rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
                    auto cacheK_view = tiled::matrix_view<__bf16, row_major, row_major>{
                        cache_K
                            [(batch.prompt_at(i).prompt_id() *
                              model_planner::partition::attn_cache_KV_parts) +
                             cache_part]
                    };
                    kernel::update_column(
                        cacheK_view,
                        c_tile.ith_row(i),
                        batch.prompt_at(i).sequence_number(),
                        cache_kv_tile % cache_tiles_per_part);
                }
            }
            return {};
        }

        inline auto next_token_compute_and_update_cache_V_batch_qwen3(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::vector<tiled::row_row_major_numa_bf16>& cache_V,
            std::size_t total_cores,
            std::size_t core_id,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,

            std::size_t cache_tile_offset = 0,
            std::size_t batch_begin       = 0,
            std::size_t batch_end         = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto result     = model_planner::get_gemm_block_indices(
                total_cores,
                core_id,
                1,
                b_mat.vertical_tiles());
            if (!result)
            {
                std::println("Error: {}: ", result.error().message());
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
                        return status::error::construct(
                            status::error_code::invalid_operation,
                            e.what());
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
                // See the K counterpart: a weight part's heads may span several
                // cache parts; spill across parts instead of column tiles.
                const auto cache_tiles_per_part = cache_V[0].cols() / cache_V[0].tile_cols();
                const auto cache_kv_tile        = cache_tile_offset + tn;
                const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
                for (std::size_t i = batch_begin; i < row_end; ++i)
                {
                    auto cacheV_view = tiled::matrix_view<__bf16, row_major, row_major>{
                        cache_V
                            [(batch.prompt_at(i).prompt_id() *
                              model_planner::partition::attn_cache_KV_parts) +
                             cache_part]
                    };
                    kernel::update_row(
                        cacheV_view,
                        c_tile.ith_row(i),
                        batch.prompt_at(i).sequence_number(),
                        cache_kv_tile % cache_tiles_per_part);
                }
            }
            return {};
        }

        inline auto next_token_project_head_slice_batch_qwen3(
            tiled_matrix c_mat,
            tiled_matrix_fp32 c_buff_mat,
            tiled_matrix a_mat,
            tiled_matrix b_mat,
            std::size_t head_tile,
            std::size_t col_begin,
            std::size_t col_width,
            configs::batch_config& batch,
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;
            auto row_end    = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }

            // Packed AMX rhs subtile geometry (32 rows x 16 cols).
            constexpr std::size_t packed_subtile_cols = 16;
            constexpr std::size_t packed_subtile_area = 32 * 16;

            auto c_tile = c_mat.tile(0, head_tile);

            auto N = c_buff_mat.tile_rows() * c_buff_mat.tile_cols();
            float buff[N];
            memset(buff, 0, N * sizeof(float));
            for (auto tk : stdrv::iota(std::size_t{}, a_mat.vertical_tiles()))
            {
                auto a_tile   = a_mat.tile(0, tk);
                auto b_tile   = b_mat.tile(tk, head_tile);
                auto* out_ptr = buff;
                auto* a_ptr   = a_tile.data_handle() + (batch_begin * a_tile.capacity_col());
                auto* b_ptr   = b_tile.data_handle() +
                              ((col_begin / packed_subtile_cols) * packed_subtile_area);
                try
                {
                    simd::dispatch::gemm_bf16(
                        out_ptr,
                        a_ptr,
                        b_ptr,
                        row_end - batch_begin,
                        a_tile.cols(),
                        col_width,
                        a_tile.capacity_col(),
                        b_tile.capacity_col(),
                        col_width,
                        tk > 0);
                }
                catch (std::exception& e)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        e.what());
                }
            }
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                fp32_to_bf16(
                    buff + ((i - batch_begin) * col_width),
                    c_tile.ith_row(i).subspan(col_begin, col_width));
            }
            return {};
        }

        inline auto next_token_finalize_cache_K_batch_qwen3(
            tiled_matrix c_mat,
            operations::rope& rope,
            const std::vector<__bf16>& qk_norm,
            const float rms_norm_eps,
            std::vector<tiled::row_row_major_numa_bf16>& cache_K,
            std::size_t head_tile,
            std::size_t attn_cache_kv_idx,
            configs::batch_config& batch,
            std::size_t cache_tile_offset = 0,
            std::size_t batch_begin       = 0,
            std::size_t batch_end         = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            auto row_end = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            auto c_tile                     = c_mat.tile(0, head_tile);
            const auto cache_tiles_per_part = cache_K[0].rows() / cache_K[0].tile_rows();
            const auto cache_kv_tile        = cache_tile_offset + head_tile;
            const auto cache_part = attn_cache_kv_idx + (cache_kv_tile / cache_tiles_per_part);
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                apply_qk_norm_row(c_tile.ith_row(i), qk_norm, rms_norm_eps);
                rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
                auto cacheK_view = tiled::matrix_view<__bf16, row_major, row_major>{
                    cache_K
                        [(batch.prompt_at(i).prompt_id() *
                          model_planner::partition::attn_cache_KV_parts) +
                         cache_part]
                };
                kernel::update_column(
                    cacheK_view,
                    c_tile.ith_row(i),
                    batch.prompt_at(i).sequence_number(),
                    cache_kv_tile % cache_tiles_per_part);
            }
            return {};
        }

        inline auto next_token_finalize_rope_batch_qwen3(
            tiled_matrix c_mat,
            operations::rope& rope,
            const std::vector<__bf16>& qk_norm,
            const float rms_norm_eps,
            std::size_t head_tile,
            configs::batch_config& batch,
            std::size_t batch_begin = 0,
            std::size_t batch_end   = std::numeric_limits<std::size_t>::max())
            -> std::expected<void, status::error>
        {
            auto row_end = std::min(batch_end, batch.total_requests());
            if (batch_begin >= row_end) { return {}; }
            auto c_tile = c_mat.tile(0, head_tile);
            for (std::size_t i = batch_begin; i < row_end; ++i)
            {
                apply_qk_norm_row(c_tile.ith_row(i), qk_norm, rms_norm_eps);
                rope.apply(c_tile.ith_row(i), 0, batch.prompt_at(i).sequence_number());
            }
            return {};
        }
    } // namespace kv_cache
} // namespace kernel