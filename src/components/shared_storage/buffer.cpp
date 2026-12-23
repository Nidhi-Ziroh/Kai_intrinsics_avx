#include "buffer.hpp"

#include "components/ffn/ffn_l1_flag.hpp"

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"

#include "core/simd/dispatcher.hpp"
#include <algorithm>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace buffer {
    auto io_buffer::construct() noexcept -> std::expected<io_buffer, status::error>
    {
        namespace stdrv = std::ranges::views;

        std::vector<matrix_type> buffer1;
        std::vector<matrix_type> buffer2;
        auto X_out_node_ids = model_planner::get_input_x_node_ids();
        auto X_out_splits   = model_planner::get_input_x_node_ids().size();

        buffer1.reserve(X_out_splits);
        buffer2.reserve(X_out_splits);
        for (auto i : stdrv::iota(std::size_t{}, X_out_splits))
        {
            auto matrix_ix = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                X_out_node_ids[i]);
            auto matrix_iy = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                X_out_node_ids[i]);
            if (auto err = status::check_error(matrix_ix, matrix_iy)) { return err->propagate(); }
            buffer1.emplace_back(std::move(*matrix_ix));
            buffer2.emplace_back(std::move(*matrix_iy));
        }

        auto buf = io_buffer(std::move(buffer1), std::move(buffer2));
#ifndef NDEBUG
        buf.validate();
#endif
        return buf;
    }

    auto io_buffer::resize_for_next_token_generation(std::size_t rows)
        -> std::expected<void, status::error>
    {
        auto tile_rows = rows;
        // if (rows > 16) { tile_rows = 16; }
        for (std::size_t i = 0; i < buffer1.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    buffer1[i].update_row_size(rows, tile_rows),
                    buffer2[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto io_buffer::reset() -> std::expected<void, status::error>
    {
        for (std::size_t i = 0; i < buffer1.size(); ++i)
        {
            std::ranges::fill(
                buffer1[i].data(),
                simd::dispatch::default_bf16_ops::scalar_to_bf16(0.0F));
            std::ranges::fill(
                buffer2[i].data(),
                simd::dispatch::default_bf16_ops::scalar_to_bf16(0.0F));
            if (auto first_error = status::check_error(
                    buffer1[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    buffer2[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto io_buffer::validate() const noexcept -> bool
    {
        const bool ok = !buffer1.empty() && buffer1.size() == buffer2.size();
#ifndef NDEBUG
        LOG_INFO("[io_buffer] splits = {}", buffer1.size());
        for (std::size_t i = 0; i < buffer1.size(); ++i)
        {
            LOG_INFO(
                "  [{}] buffer1 {}x{} (tile {}x{}), buffer2 {}x{} (tile {}x{})",
                i,
                buffer1[i].rows(),
                buffer1[i].cols(),
                buffer1[i].tile_rows(),
                buffer1[i].tile_cols(),
                buffer2[i].rows(),
                buffer2[i].cols(),
                buffer2[i].tile_rows(),
                buffer2[i].tile_cols());
        }
        LOG_INFO("[io_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
        return ok;
    }

    auto gqa_buffer::construct(const configs::model_config& model_config) noexcept
        -> std::expected<gqa_buffer, status::error>
    {
        namespace stdrv = std::ranges::views;
        std::vector<matrix_type> Q_out_vec;
        std::vector<matrix_type_result> Q_out_intermediate_vec;
        auto Q_out_node_ids = model_planner::get_attn_out_Q_node_ids();
        auto Q_out_splits   = Q_out_node_ids.size();
        Q_out_vec.reserve(Q_out_splits);
        Q_out_intermediate_vec.reserve(Q_out_splits);
        for (auto i : stdrv::iota(std::size_t{}, Q_out_splits))
        {
            auto Q_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wq_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wq_col_tile,
                Q_out_node_ids[i]);
            auto Q_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wq_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wq_col_tile,
                Q_out_node_ids[i]);
            if (auto err = status::check_error(Q_out_, Q_out_intermediate_))
            {
                return err->propagate();
            }
            Q_out_vec.emplace_back(std::move(*Q_out_));
            Q_out_intermediate_vec.emplace_back(std::move(*Q_out_intermediate_));
        }
        std::vector<matrix_type> K_out_vec;
        std::vector<matrix_type_result> K_out_intermediate_vec;
        std::vector<matrix_type> V_out_vec;
        std::vector<matrix_type_result> V_out_intermediate_vec;
        auto K_out_node_ids = model_planner::get_attn_out_KV_node_ids();
        auto K_out_splits   = K_out_node_ids.size();
        K_out_vec.reserve(K_out_splits);
        K_out_intermediate_vec.reserve(K_out_splits);
        V_out_vec.reserve(K_out_splits);
        V_out_intermediate_vec.reserve(K_out_splits);
        for (auto i : stdrv::iota(std::size_t{}, K_out_splits))
        {
            auto K_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wkv_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wkv_col_tile,
                K_out_node_ids[i]);
            auto K_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wkv_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wkv_col_tile,
                K_out_node_ids[i]);

            K_out_vec.emplace_back(std::move(*K_out_));
            K_out_intermediate_vec.emplace_back(std::move(*K_out_intermediate_));

            auto V_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wkv_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wkv_col_tile,
                K_out_node_ids[i]);
            auto V_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wkv_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wkv_col_tile,
                K_out_node_ids[i]);
            V_out_vec.emplace_back(std::move(*V_out_));
            V_out_intermediate_vec.emplace_back(std::move(*V_out_intermediate_));
        }
        std::vector<matrix_type> QkT_out_vector;
        std::vector<matrix_type_result> QkT_out_intermediate_vector;

        auto QKT_out_node_ids = model_planner::get_attn_out_QKT_node_ids();
        auto QKT_out_splits   = QKT_out_node_ids.size();
        QkT_out_vector.reserve(QKT_out_splits);
        QkT_out_intermediate_vector.reserve(QKT_out_splits);
        for (auto i : stdrv::iota(std::size_t{}, QKT_out_splits))
        {
            auto QkT_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                QKT_out_node_ids[i]);
            auto QkT_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                QKT_out_node_ids[i]);

            if (auto err = status::check_error(QkT_out_, QkT_out_intermediate_))
            {
                return err->propagate();
            }
            QkT_out_vector.emplace_back(std::move(*QkT_out_));
            QkT_out_intermediate_vector.emplace_back(std::move(*QkT_out_intermediate_));
        }

        std::vector<basic::row_major_numa_fp32> partial_buffers;
        partial_buffers.reserve(model_planner::max_threads);
        const auto cores_per_node = model_planner::max_threads / model_planner::partition::nodes;
        for (std::size_t t = 0; t < model_planner::max_threads; ++t)
        {
            auto buf = basic::row_major_numa_fp32::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_cache_k_row_tile,
                t / cores_per_node);
            if (!buf) { return std::unexpected(buf.error()); }
            partial_buffers.emplace_back(std::move(*buf));
        }

        auto QKTV_out_node_ids = model_planner::get_attn_out_QKTV_node_ids();
        auto QKTV_out_splits   = QKTV_out_node_ids.size();
        std::vector<matrix_type> QkTV_out_vector;
        for (auto i : stdrv::iota(std::size_t{}, QKTV_out_splits))
        {
            auto QkTV_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wo_row_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_wkv_col_tile,
                QKTV_out_node_ids[i]);
            QkTV_out_vector.emplace_back(std::move(*QkTV_out_));
        }
        auto wo_out_node_ids = model_planner::get_attn_out_wo_node_ids();
        auto wo_out_splits   = wo_out_node_ids.size();
        std::vector<matrix_type_result> wo_out_intermediate_vector;
        for (auto i : stdrv::iota(std::size_t{}, wo_out_splits))
        {
            auto wo_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wo_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_wo_col_tile,
                wo_out_node_ids[i]);
            wo_out_intermediate_vector.emplace_back(std::move(*wo_out_intermediate_));
        }

        std::vector<basic_matrix_type> QkT_out_vec_next;
        std::vector<basic_matrix_type_result> QkT_out_intermediate_vec_next;

        auto QKT_out_node_ids_next = model_planner::get_attn_out_QKT_node_ids();
        auto QKT_out_splits_next   = QKT_out_node_ids_next.size();
        QkT_out_vec_next.reserve(QKT_out_splits_next);
        QkT_out_intermediate_vec_next.reserve(QKT_out_splits_next);
        for (auto i : stdrv::iota(std::size_t{}, QKT_out_splits_next))
        {
            auto QkT_out_ = basic_matrix_type::construct(
                128,
                model_planner::partition::node_tiling::sz_cache_k_col_tile,
                128,
                model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                QKT_out_node_ids_next[i]);
            auto QkT_out_intermediate_ = basic_matrix_type_result::construct(
                128,
                model_planner::partition::node_tiling::sz_cache_k_col_tile,
                128,
                model_planner::partition::node_tiling::sz_cache_k_capacity_tile,
                QKT_out_node_ids_next[i]);

            if (auto err = status::check_error(QkT_out_, QkT_out_intermediate_))
            {
                return err->propagate();
            }
            QkT_out_vec_next.emplace_back(std::move(*QkT_out_));
            QkT_out_intermediate_vec_next.emplace_back(std::move(*QkT_out_intermediate_));
        }

        auto buf = gqa_buffer(
            std::move(Q_out_vec),
            std::move(Q_out_intermediate_vec),
            std::move(QkTV_out_vector),
            std::move(K_out_vec),
            std::move(K_out_intermediate_vec),
            std::move(QkT_out_vector),
            std::move(QkT_out_intermediate_vector),
            std::move(QkT_out_vec_next),
            std::move(QkT_out_intermediate_vec_next),
            std::move(V_out_vec),
            std::move(V_out_intermediate_vec),
            std::move(wo_out_intermediate_vector),
            std::move(partial_buffers));
#ifndef NDEBUG
        buf.validate();
#endif
        return buf;
    }

    auto gqa_buffer::resize_for_next_token_generation(std::size_t rows)
        -> std::expected<void, status::error>
    {
        auto tile_rows = rows;
        // if (rows > 16) { tile_rows = 16; }
        for (std::size_t i = 0; i < Q_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    Q_out[i].update_row_size(rows, tile_rows),
                    Q_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < QkTV_out.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(QkTV_out[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < K_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    K_out[i].update_row_size(rows, tile_rows),
                    K_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < V_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    V_out[i].update_row_size(rows, tile_rows),
                    V_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < wo_out_intermediate.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(wo_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }

        return {};
    }

    auto gqa_buffer::reset() -> std::expected<void, status::error>
    {
        for (std::size_t i = 0; i < Q_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    Q_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    Q_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < QkTV_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    QkTV_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < K_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    K_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    K_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < V_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    V_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    V_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < wo_out_intermediate.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    wo_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }

        for (std::size_t i = 0; i < QKT_out_vec.size(); ++i)
        {
            QKT_out_vec[i].update_column_size(
                model_planner::partition::node_tiling::sz_cache_k_col_tile);
        }
        for (std::size_t i = 0; i < QkTV_partial_buffers.size(); ++i)
        {
            QkTV_partial_buffers[i].update_row_size(
                model_planner::partition::node_tiling::sz_x_row_M);
        }

        return {};
    }

    auto gqa_buffer::validate() const noexcept -> bool
    {
        const bool ok = !Q_out.empty() && !K_out.empty() && !V_out.empty() && !QkTV_out.empty() &&
                        !QkT_out.empty() && !wo_out_intermediate.empty() &&
                        !QkTV_partial_buffers.empty();
#ifndef NDEBUG
        LOG_INFO(
            "[gqa_buffer] Q_out={}, K_out={}, V_out={}, QkTV_out={}, QkT_out={}, "
            "wo_out_intermediate={}, partial={}",
            Q_out.size(),
            K_out.size(),
            V_out.size(),
            QkTV_out.size(),
            QkT_out.size(),
            wo_out_intermediate.size(),
            QkTV_partial_buffers.size());
        for (std::size_t i = 0; i < Q_out.size(); ++i)
        {
            LOG_INFO(
                "  Q_out[{}]    {}x{} (tile {}x{})",
                i,
                Q_out[i].rows(),
                Q_out[i].cols(),
                Q_out[i].tile_rows(),
                Q_out[i].tile_cols());
        }
        for (std::size_t i = 0; i < K_out.size(); ++i)
        {
            LOG_INFO(
                "  K_out[{}]    {}x{} (tile {}x{}), V_out[{}] {}x{} (tile {}x{})",
                i,
                K_out[i].rows(),
                K_out[i].cols(),
                K_out[i].tile_rows(),
                K_out[i].tile_cols(),
                i,
                V_out[i].rows(),
                V_out[i].cols(),
                V_out[i].tile_rows(),
                V_out[i].tile_cols());
        }
        for (std::size_t i = 0; i < QkTV_out.size(); ++i)
        {
            LOG_INFO(
                "  QkTV_out[{}] {}x{} (tile {}x{})",
                i,
                QkTV_out[i].rows(),
                QkTV_out[i].cols(),
                QkTV_out[i].tile_rows(),
                QkTV_out[i].tile_cols());
        }
        for (std::size_t i = 0; i < wo_out_intermediate.size(); ++i)
        {
            LOG_INFO(
                "  wo_out_intermediate[{}]   {}x{} (tile {}x{})",
                i,
                wo_out_intermediate[i].rows(),
                wo_out_intermediate[i].cols(),
                wo_out_intermediate[i].tile_rows(),
                wo_out_intermediate[i].tile_cols());
        }
        LOG_INFO("[gqa_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
        return ok;
    }

    auto ffn_int8_buffer::construct(const configs::model_config& model_config) noexcept
        -> std::expected<ffn_int8_buffer, status::error>
    {
        namespace stdrv = std::ranges::views;

        auto buf = ffn_int8_buffer{};

        auto xw1_node_ids = model_planner::get_ffn_xw1_node_ids();
        buf.xw1_out_intermediate_32.reserve(xw1_node_ids.size());
        for (auto i : stdrv::iota(std::size_t{}, xw1_node_ids.size()))
        {
            auto w1_out_intermediate_32_ = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w1_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w1_col_tile,
                xw1_node_ids[i]);

            buf.xw1_out_intermediate_32.emplace_back(std::move(*w1_out_intermediate_32_));
        }

        auto xw2_node_ids = model_planner::get_ffn_xw2_node_ids();
        buf.xw2_out_intermediate_32.reserve(xw2_node_ids.size());
        for (auto i : stdrv::iota(std::size_t{}, xw2_node_ids.size()))
        {
            auto w2_out_intermediate_32_ = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w2_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w2_col_tile,
                xw2_node_ids[i]);

            buf.xw2_out_intermediate_32.emplace_back(std::move(*w2_out_intermediate_32_));
        }

        auto w3_out_node_ids = model_planner::get_ffn_w3_out_node_ids();
        buf.xw3_out_intermediate_32.reserve(w3_out_node_ids.size());
        for (auto i : stdrv::iota(std::size_t{}, w3_out_node_ids.size()))
        {
            auto w3_out_intermediate_32_ = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w3_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w3_col_tile,
                w3_out_node_ids[i]);

            buf.xw3_out_intermediate_32.emplace_back(std::move(*w3_out_intermediate_32_));
        }

        buf.input_x_Q.reserve(1);
        {
            auto matrix_ix = tiled::row_row_major_numa_int8::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                0);

            buf.input_x_Q.emplace_back(std::move(*matrix_ix));
        }

        auto o1_node_ids = model_planner::get_ffn_o1_node_ids();
        buf.o1_output_Q.reserve(o1_node_ids.size());
        for (auto i : stdrv::iota(std::size_t{}, o1_node_ids.size()))
        {
            auto o1_out_ = tiled::row_row_major_numa_int8::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_o1_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_o1_col_tile,
                o1_node_ids[i]);

            buf.o1_output_Q.emplace_back(std::move(*o1_out_));
        }

        buf.w3_partial_buffer.reserve(model_planner::max_threads);
        const auto w3_cores_per_node = model_planner::max_threads / model_planner::partition::nodes;
        for (std::size_t i = 0; i < model_planner::max_threads; ++i)
        {
            auto matrix_ix = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w3_col_tile,
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w3_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_w3_col_tile,
                i / w3_cores_per_node);

            buf.w3_partial_buffer.emplace_back(std::move(*matrix_ix));
        }

        const auto ffn_nodes = model_planner::partition::nodes;
        const auto ffn_cores_per_node =
            model_planner::max_threads / model_planner::partition::nodes;
        buf.xw1_out_intermediate_32_padded.reserve(ffn_nodes);
        buf.xw2_out_intermediate_32_padded.reserve(ffn_nodes);
        buf.xw3_out_intermediate_32_padded.reserve(ffn_nodes);

        const auto ffn_geo = optimizer::ffn_decode_geometry::construct(
            model_config.vector_dim(),
            model_config.inner_dim(),
            ffn_nodes,
            ffn_cores_per_node);
        const std::size_t vec_dim               = ffn_geo.vec_dim;
        const std::size_t w1w2_N                = ffn_geo.w1w2_N;
        const std::size_t w1w2_N_rem            = ffn_geo.w1w2_N_rem;
        const std::size_t w1w2_N_padded         = ffn_geo.w1w2_N_padded;
        const std::size_t w1w2_per_Node         = ffn_geo.w1w2_per_Node;
        const std::size_t w3_K                  = ffn_geo.w3_K;
        const std::size_t w3_K_padded           = ffn_geo.w3_K_padded;
        const std::size_t actual_parts_per_node = ffn_geo.actual_parts_per_node;
        for (std::size_t i = 0; i < ffn_nodes; i++)
        {
            auto w1_out_intermediate_32_ = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M_batch,
                w1w2_N_padded,
                model_planner::partition::core_tiling::sz_x_row_M_batch,
                w1w2_N,
                i);

            buf.xw1_out_intermediate_32_padded.emplace_back(std::move(*w1_out_intermediate_32_));
            auto w2_out_intermediate_32_ = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M_batch,
                w1w2_N_padded,
                model_planner::partition::core_tiling::sz_x_row_M_batch,
                w1w2_N,
                i);

            buf.xw2_out_intermediate_32_padded.emplace_back(std::move(*w2_out_intermediate_32_));

            auto w3_out_intermediate_32_ = tiled::row_row_major_numa_int32::construct(
                model_planner::partition::node_tiling::sz_x_row_M_batch,
                vec_dim * ffn_cores_per_node,
                model_planner::partition::core_tiling::sz_x_row_M_batch,
                vec_dim,
                i);

            buf.xw3_out_intermediate_32_padded.emplace_back(std::move(*w3_out_intermediate_32_));
        }

        buf.o1_out_padded.reserve(ffn_nodes);
        for (std::size_t i = 0; i < ffn_nodes; ++i)
        {
            auto o1_out_ = tiled::row_row_major_numa_bf16::construct(
                model_planner::partition::node_tiling::sz_x_row_M_batch,
                w1w2_N_padded,
                model_planner::partition::core_tiling::sz_x_row_M_batch,
                w1w2_N,
                i);

            buf.o1_out_padded.emplace_back(std::move(*o1_out_));
        }
        buf.o1_output_Q_padded.reserve(ffn_nodes);
        for (std::size_t i = 0; i < ffn_nodes; ++i)
        {
            auto o1_out_ = tiled::row_row_major_numa_int8::construct(
                model_planner::partition::node_tiling::sz_x_row_M_batch,
                w3_K_padded,
                model_planner::partition::core_tiling::sz_x_row_M_batch,
                w3_K,
                i);

            buf.o1_output_Q_padded.emplace_back(std::move(*o1_out_));
        }

        return buf;
    }

    auto ffn_buffer::construct(const configs::model_config& model_config) noexcept
        -> std::expected<ffn_buffer, status::error>
    {
        namespace stdrv        = std::ranges::views;
        const auto total_cores = model_planner::max_threads;

        std::vector<matrix_type> w1_out_vec;
        std::vector<matrix_type_result> w1_out_intermediate_vec;
        auto xw1_node_ids = model_planner::get_ffn_xw1_node_ids();
        auto xw1_splits   = xw1_node_ids.size();
        w1_out_vec.reserve(xw1_splits);
        w1_out_intermediate_vec.reserve(xw1_splits);
        for (auto i : stdrv::iota(std::size_t{}, xw1_splits))
        {
            auto w1_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w1_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w1_col_tile,
                xw1_node_ids[i]);
            auto w1_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w1_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w1_col_tile,
                xw1_node_ids[i]);

            w1_out_vec.emplace_back(std::move(*w1_out_));
            w1_out_intermediate_vec.emplace_back(std::move(*w1_out_intermediate_));
        }

        std::vector<matrix_type> w2_out_vec;
        std::vector<matrix_type_result> w2_out_intermediate_vec;
        auto xw2_node_ids = model_planner::get_ffn_xw2_node_ids();
        auto xw2_splits   = xw2_node_ids.size();
        w2_out_vec.reserve(xw2_splits);
        w2_out_intermediate_vec.reserve(xw2_splits);
        for (auto i : stdrv::iota(std::size_t{}, xw2_splits))
        {
            auto w2_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w2_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w2_col_tile,
                xw2_node_ids[i]);
            auto w2_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w2_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w2_col_tile,
                xw2_node_ids[i]);

            w2_out_vec.emplace_back(std::move(*w2_out_));
            w2_out_intermediate_vec.emplace_back(std::move(*w2_out_intermediate_));
        }

        std::vector<matrix_type> o1_out_vec;
        auto o1_node_ids = model_planner::get_ffn_o1_node_ids();
        auto o1_splits   = o1_node_ids.size();
        o1_out_vec.reserve(o1_splits);
        for (auto i : stdrv::iota(std::size_t{}, o1_splits))
        {
            auto o1_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_o1_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::core_tiling::sz_o1_col_tile,
                o1_node_ids[i]);

            o1_out_vec.emplace_back(std::move(*o1_out_));
        }

        std::vector<matrix_type_result> w3_out_intermediate_vec;
        auto w3_out_node_ids = model_planner::get_ffn_w3_out_node_ids();
        auto w3_out_splits   = w3_out_node_ids.size();
        w3_out_intermediate_vec.reserve(w3_out_splits);
        for (auto i : stdrv::iota(std::size_t{}, w3_out_splits))
        {
            auto w3_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w3_col_tile,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_w3_col_tile,
                w3_out_node_ids[i]);

            if (auto err = status::check_error(w3_out_intermediate_)) { return err->propagate(); }
            w3_out_intermediate_vec.emplace_back(std::move(*w3_out_intermediate_));
        }

        // The int8 scratch is pure overhead unless the quantized path runs.
        std::unique_ptr<ffn_int8_buffer> int8_buf;
        if (component::ffn_l1_enabled())
        {
            auto int8_ = ffn_int8_buffer::construct(model_config);
            if (auto err = status::check_error(int8_)) { return err->propagate(); }
            int8_buf = std::make_unique<ffn_int8_buffer>(std::move(*int8_));
        }

        auto buf = ffn_buffer(
            std::move(w1_out_vec),
            std::move(w1_out_intermediate_vec),
            std::move(w2_out_vec),
            std::move(w2_out_intermediate_vec),
            std::move(o1_out_vec),
            std::move(w3_out_intermediate_vec),
            std::move(int8_buf));
#ifndef NDEBUG
        buf.validate();
#endif
        return buf;
    }

    auto ffn_int8_buffer::resize_for_next_token_generation(std::size_t rows, std::size_t tile_rows)
        -> std::expected<void, status::error>
    {
        for (std::size_t i = 0; i < input_x_Q.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(input_x_Q[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        // o1_output_Q feeds the fused batched-decode down-projection;
        // keep its row count in step with o1_out so the fused W3 GEMM
        // only computes the batch's rows, not the tile capacity.
        for (std::size_t i = 0; i < o1_output_Q.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(o1_output_Q[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw1_out_intermediate_32_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw1_out_intermediate_32_padded[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw2_out_intermediate_32_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw2_out_intermediate_32_padded[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_out_padded.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(o1_out_padded[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_output_Q_padded.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(o1_output_Q_padded[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw3_out_intermediate_32_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw3_out_intermediate_32_padded[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto ffn_buffer::resize_for_next_token_generation(std::size_t rows)
        -> std::expected<void, status::error>
    {
        auto tile_rows = rows;
        // if (rows > 16) { tile_rows = 16; }
        for (std::size_t i = 0; i < xw1_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw1_out[i].update_row_size(rows, tile_rows),
                    xw1_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw2_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw2_out[i].update_row_size(rows, tile_rows),
                    xw2_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw3_out_intermediate.size(); ++i)
        {
            if (auto first_error =
                    status::check_error(xw3_out_intermediate[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_out.size(); ++i)
        {
            if (auto first_error = status::check_error(o1_out[i].update_row_size(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        if (int8)
        {
            if (auto first_error =
                    status::check_error(int8->resize_for_next_token_generation(rows, tile_rows)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto ffn_int8_buffer::reset() -> std::expected<void, status::error>
    {
        for (std::size_t i = 0; i < input_x_Q.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    input_x_Q[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_output_Q.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    o1_output_Q[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw1_out_intermediate_32_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw1_out_intermediate_32_padded[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M_batch,
                        model_planner::partition::core_tiling::sz_x_row_M_batch)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw2_out_intermediate_32_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw2_out_intermediate_32_padded[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M_batch,
                        model_planner::partition::core_tiling::sz_x_row_M_batch)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_out_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    o1_out_padded[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M_batch,
                        model_planner::partition::core_tiling::sz_x_row_M_batch)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_output_Q_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    o1_output_Q_padded[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M_batch,
                        model_planner::partition::core_tiling::sz_x_row_M_batch)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw3_out_intermediate_32_padded.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw3_out_intermediate_32_padded[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M_batch,
                        model_planner::partition::core_tiling::sz_x_row_M_batch)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto ffn_buffer::reset() -> std::expected<void, status::error>
    {
        for (std::size_t i = 0; i < xw1_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw1_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    xw1_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw2_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw2_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    xw2_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < xw3_out_intermediate.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    xw3_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        for (std::size_t i = 0; i < o1_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    o1_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        if (int8)
        {
            if (auto first_error = status::check_error(int8->reset()))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto ffn_buffer::validate() const noexcept -> bool
    {
        const bool ok = !xw1_out.empty() && !xw2_out.empty() && !o1_out.empty() &&
                        !xw3_out_intermediate.empty();
#ifndef NDEBUG
        LOG_INFO(
            "[ffn_buffer] xw1_out={}, xw2_out={}, o1_out={}, xw3_out={}",
            xw1_out.size(),
            xw2_out.size(),
            o1_out.size(),
            xw3_out_intermediate.size());
        for (std::size_t i = 0; i < xw1_out.size(); ++i)
        {
            LOG_INFO(
                "  xw1_out[{}] {}x{} (tile {}x{})",
                i,
                xw1_out[i].rows(),
                xw1_out[i].cols(),
                xw1_out[i].tile_rows(),
                xw1_out[i].tile_cols());
        }
        for (std::size_t i = 0; i < xw2_out.size(); ++i)
        {
            LOG_INFO(
                "  xw2_out[{}] {}x{} (tile {}x{})",
                i,
                xw2_out[i].rows(),
                xw2_out[i].cols(),
                xw2_out[i].tile_rows(),
                xw2_out[i].tile_cols());
        }
        for (std::size_t i = 0; i < o1_out.size(); ++i)
        {
            LOG_INFO(
                "  o1_out[{}]  {}x{} (tile {}x{})",
                i,
                o1_out[i].rows(),
                o1_out[i].cols(),
                o1_out[i].tile_rows(),
                o1_out[i].tile_cols());
        }
        for (std::size_t i = 0; i < xw3_out_intermediate.size(); ++i)
        {
            LOG_INFO(
                "  xw3_out[{}] {}x{} (tile {}x{})",
                i,
                xw3_out_intermediate[i].rows(),
                xw3_out_intermediate[i].cols(),
                xw3_out_intermediate[i].tile_rows(),
                xw3_out_intermediate[i].tile_cols());
        }
        LOG_INFO("[ffn_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
        return ok;
    }

    auto lm_head_buffer::construct(const configs::model_config& model_config)
        -> std::expected<lm_head_buffer, status::error>
    {
        namespace stdrv        = std::ranges::views;
        const auto total_cores = model_planner::max_threads;

        std::vector<tiled::matrix<value_type, row_major, row_major>> res_vec;
        std::vector<tiled::matrix<float, row_major, row_major>> res_intermediate_vec;
        auto res_splits = model_planner::get_logit_ids().size();
        res_vec.reserve(res_splits);
        res_intermediate_vec.reserve(res_splits);

        auto lm_head_cols = model_planner::partition::node_tiling::sz_lm_w1_col_tile;
        if (model_planner::partition::node_tiling::sz_lm_w1_col_tile % 16 != 0)
        {
            lm_head_cols =
                ceil_divide(model_planner::partition::node_tiling::sz_lm_w1_col_tile, 16) * 16;
        }

        for (auto i : stdrv::iota(std::size_t{}, res_splits))
        {
            auto res = tiled::matrix<value_type, row_major, row_major>::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                lm_head_cols,
                model_planner::partition::core_tiling::sz_x_row_M,
                lm_head_cols);
            auto res_intermediate = tiled::matrix<float, row_major, row_major>::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                lm_head_cols,
                model_planner::partition::core_tiling::sz_x_row_M,
                lm_head_cols);
            res_vec.emplace_back(std::move(*res));
            res_intermediate_vec.emplace_back(std::move(*res_intermediate));
        }
        // One padded logits part per NUMA node on nodes 0-3; skip off the
        // 4-node layout (single-node machines have no nodes 1-3).
        std::vector<tiled::row_row_major_numa_fp32> res_intermediate_vec_padded;
        if (model_planner::partition::nodes == 4)
        {
            res_intermediate_vec_padded.reserve(4);
            for (int i = 0; i < 4; ++i)
            {
                auto res_intermediate = tiled::row_row_major_numa_fp32::construct(
                    model_planner::partition::node_tiling::sz_x_row_M,
                    38016,
                    model_planner::partition::core_tiling::sz_x_row_M,
                    1584,
                    i);
                res_intermediate_vec_padded.emplace_back(std::move(*res_intermediate));
            }
        } // nodes == 4

        auto buf = lm_head_buffer(
            std::move(res_vec),
            std::move(res_intermediate_vec),
            std::move(res_intermediate_vec_padded));
#ifndef NDEBUG
        buf.validate();
#endif
        return buf;
    }

    auto lm_head_buffer::clear_buffer() noexcept -> void
    {
        const std::size_t vec_size = m_output_bf16.size();
        for (std::size_t i = 0; i < vec_size; ++i)
        {
            std::ranges::fill(m_output_fp32[i].data().begin(), m_output_fp32[i].data().end(), 0);
            std::ranges::fill(m_output_bf16[i].data().begin(), m_output_bf16[i].data().end(), 0);
        }
    };

    auto lm_head_buffer::validate() const noexcept -> bool
    {
        const bool ok = !m_output_bf16.empty() && m_output_bf16.size() == m_output_fp32.size();
#ifndef NDEBUG
        LOG_INFO("[lm_head_buffer] splits = {}", m_output_bf16.size());
        for (std::size_t i = 0; i < m_output_bf16.size(); ++i)
        {
            LOG_INFO(
                "  [{}] bf16 {}x{} (tile {}x{}), fp32 {}x{} (tile {}x{})",
                i,
                m_output_bf16[i].rows(),
                m_output_bf16[i].cols(),
                m_output_bf16[i].tile_rows(),
                m_output_bf16[i].tile_cols(),
                m_output_fp32[i].rows(),
                m_output_fp32[i].cols(),
                m_output_fp32[i].tile_rows(),
                m_output_fp32[i].tile_cols());
        }
        LOG_INFO("[lm_head_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
        return ok;
    }

    auto linear_buffer::construct(const configs::model_config& model_config) noexcept
        -> std::expected<linear_buffer, status::error>
    {
        std::vector<matrix_type> linear_out_vec;
        std::vector<matrix_type_result> linear_out_intermediate_vec;

        auto node_ids = model_planner::get_input_x_node_ids();

        for (auto node_id : node_ids)
        {
            auto linear_out_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                node_id);

            auto linear_out_intermediate_ = matrix_type_result::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                node_id);

            if (auto err = status::check_error(linear_out_, linear_out_intermediate_))
            {
                return err->propagate();
            }

            linear_out_vec.emplace_back(std::move(*linear_out_));
            linear_out_intermediate_vec.emplace_back(std::move(*linear_out_intermediate_));
        }

        auto buf = linear_buffer(std::move(linear_out_vec), std::move(linear_out_intermediate_vec));
#ifndef NDEBUG
        buf.validate();
#endif
        return buf;
    }

    auto linear_buffer::resize_for_next_token_generation() -> std::expected<void, status::error>
    {

        for (std::size_t i = 0; i < linear_out.size(); ++i)
        {
            if (auto first_error = status::check_error(
                    linear_out[i].update_row_size(1, 1),
                    linear_out_intermediate[i].update_row_size(1, 1)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto linear_buffer::reset() -> std::expected<void, status::error>
    {
        for (std::size_t i = 0; i < linear_out.size(); ++i)
        {
            std::ranges::fill(linear_out_intermediate[i].data(), 0.0F);

            std::ranges::fill(
                linear_out[i].data(),
                simd::dispatch::default_bf16_ops::scalar_to_bf16(0.0F));

            if (auto first_error = status::check_error(
                    linear_out[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M),
                    linear_out_intermediate[i].update_row_size(
                        model_planner::partition::node_tiling::sz_x_row_M,
                        model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
        }
        return {};
    }

    auto linear_buffer::validate() const noexcept -> bool
    {
        const bool ok = !linear_out.empty() && linear_out.size() == linear_out_intermediate.size();
#ifndef NDEBUG
        LOG_INFO("[linear_buffer] splits = {}", linear_out.size());
        for (std::size_t i = 0; i < linear_out.size(); ++i)
        {
            LOG_INFO(
                "  [{}] bf16 {}x{} (tile {}x{}), fp32 {}x{} (tile {}x{})",
                i,
                linear_out[i].rows(),
                linear_out[i].cols(),
                linear_out[i].tile_rows(),
                linear_out[i].tile_cols(),
                linear_out_intermediate[i].rows(),
                linear_out_intermediate[i].cols(),
                linear_out_intermediate[i].tile_rows(),
                linear_out_intermediate[i].tile_cols());
        }
        LOG_INFO("[linear_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
        return ok;
    }

    auto conv_buffer::construct(const configs::model_config& model_config) noexcept
        -> std::expected<conv_buffer, status::error>
    {
        auto input_buffer =
            basic::matrix<__bf16, row_major>::construct(3000, model_config.num_mel_bins().value());
        if (auto err = status::check_error(input_buffer)) { return err->propagate(); }

        auto res_buffer =
            basic::matrix<__bf16, row_major>::construct(3000, model_config.vector_dim());
        if (auto err = status::check_error(res_buffer)) { return err->propagate(); }

        auto res_buffer_2 =
            basic::matrix<__bf16, row_major>::construct(3000 / 2, model_config.vector_dim());
        if (auto err = status::check_error(res_buffer_2)) { return err->propagate(); }

        auto buf =
            conv_buffer(std::move(*input_buffer), std::move(*res_buffer), std::move(*res_buffer_2));
#ifndef NDEBUG
        buf.validate();
#endif
        return buf;
    }

    auto conv_buffer::validate() const noexcept -> bool
    {
        const bool ok =
            input.rows() > 0 && buffer_stride_1.rows() > 0 && buffer_stride_2.rows() > 0;
#ifndef NDEBUG
        LOG_INFO(
            "[conv_buffer] input {}x{}, stride_1 {}x{}, stride_2 {}x{}",
            input.rows(),
            input.cols(),
            buffer_stride_1.rows(),
            buffer_stride_1.cols(),
            buffer_stride_2.rows(),
            buffer_stride_2.cols());
        LOG_INFO("[conv_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
        return ok;
    }
} // namespace buffer
