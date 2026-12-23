#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/bitmask.hpp"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"
#include "weights.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <memory>
#include <omp.h>
#include <span>
#include <utility>
#include <vector>

namespace component {

    class ffn_swiglu
    {
        enum STATUS
        {
            INIT,
            FFN_UP_PROJ_FIN,
            FFN_FIN,
        };
        struct alignas(64) SyncFlag
        {
            std::atomic<STATUS> flag{ INIT };
            char padding[64 - sizeof(std::atomic<STATUS>)]{};
        };
        void NOTIFY(SyncFlag& thread_sync, STATUS status)
        {
            thread_sync.flag.store(status, std::memory_order_release);
        }

        void WAIT_ON(SyncFlag& thread_sync, STATUS status)
        {
            while (thread_sync.flag.load(std::memory_order_acquire) == status) {}
        }

    public:
        using value_type  = __bf16;
        using matrix_type = tiled::matrix_view<value_type, row_major, row_major>;

        static auto construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::ffn_buffer> buffer,
            std::unique_ptr<weights::ffn_weights>& weights) -> ffn_swiglu;

        auto forward_batch_deprecated(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> std::expected<void, status::error>;

        auto forward_batch(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            const utils::bitmask& mask) noexcept -> std::expected<void, status::error>;

        auto forward_parallel_optimized(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) noexcept -> std::expected<void, status::error>;

        auto forward_batch_optimized(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            const utils::bitmask& mask) noexcept -> std::expected<void, status::error>;

        auto forward_next_optimized(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto forward_next_batch_optimized_single_region(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            std::size_t num_rows) noexcept -> std::expected<void, status::error>;

        auto forward_next(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto forward_next_batch(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x) noexcept
            -> std::expected<void, status::error>;

        auto forward_next_batch_single_region(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            std::size_t num_rows) noexcept -> std::expected<void, status::error>;

        auto resize_for_next_token_generation(std::size_t rows = 1)
            -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

    private:
        explicit ffn_swiglu(
            configs::model_config model_config,
            std::shared_ptr<buffer::ffn_buffer> buffer,
            std::unique_ptr<weights::ffn_weights> weights)
            : m_config{ std::move(model_config) },
              m_buffer{ std::move(buffer) },
              m_weights{ std::move(weights) },
              m_hw_config{ configs::hardware_config::construct() }
        {
        }

        static auto p_merge_output_next(
            std::vector<tiled::matrix<value_type, row_major, row_major>>& input_vec,
            std::vector<tiled::matrix<value_type, row_major, row_major>>& output_x) -> void
        {
            using config = model_planner::partition;

            const auto block_cols = config::node_tiling::sz_w3_col_tile;

            auto dest = output_x[0].tile(0, 0);

            for (int i = 0; i < config::ffn_out_w3_out_parts; i += 2)
            {
                const auto col_offset = (i / 2) * block_cols;
                auto src_tile         = input_vec[i].tile(0, 0);

                std::memcpy(
                    dest.ith_row(0).data() + col_offset,
                    src_tile.ith_row(0).data(),
                    src_tile.ith_row(0).size() * 2);
            }
        }

        static auto p_merge_output(
            std::vector<tiled::matrix<value_type, row_major, row_major>>& input_vec,
            std::vector<tiled::matrix<value_type, row_major, row_major>>& output_x) -> void
        {
            using config = model_planner::partition;

            const auto tile_rows  = config::core_tiling::sz_x_row_M;
            const auto block_rows = config::node_tiling::sz_x_row_M;
            const auto block_cols = config::node_tiling::sz_w3_col_tile;

            for (int i = 0; i < config::ffn_out_w3_out_parts; ++i)
            {
                const auto row_offset = (i % 2);

                auto dest = output_x[row_offset].tile(0, 0);

                const auto col_offset = (i / 2) * block_cols;

                for (int ht = 0; ht < input_vec[i].horizontal_tiles(); ++ht)
                {
                    auto src_tile = input_vec[i].tile(ht, 0);

                    for (int r = 0; r < tile_rows; ++r)
                    {
                        std::memcpy(
                            dest.ith_row((ht * tile_rows) + r).data() + col_offset,
                            src_tile.ith_row(r).data(),
                            src_tile.ith_row(r).size() * 2);
                    }
                }
            }
        }

        configs::model_config m_config;
        std::shared_ptr<buffer::ffn_buffer> m_buffer;
        std::unique_ptr<weights::ffn_weights> m_weights;
        configs::hardware_config m_hw_config;
        std::vector<SyncFlag> thread_sync;
    };

} // namespace component