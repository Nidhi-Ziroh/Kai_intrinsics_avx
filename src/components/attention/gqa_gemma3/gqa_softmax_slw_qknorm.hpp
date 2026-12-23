#pragma once

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa_gemma3/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rms/qk_norm.hpp"
#include "components/rope/rope.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/fusion.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/kernel/kv_cache_gemm.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "omp.h"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <utility>
#include <vector>

/**
 * @brief This is a GQA implementation of sliding window attention with softmax and qk norm
 *
 */
namespace component {
    class gqa_softmax_slw_qknorm
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;

        static auto construct(
            const configs::model_config& model_config,
            const configs::rope_config& rope_config,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights_qknorm>& weights,
            std::unique_ptr<component::kv_cache>& kv_cache,
            std::size_t sliding_window) -> gqa_softmax_slw_qknorm;

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) -> std::expected<void, status::error>;

        auto forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            configs::batch_config& batch) -> std::expected<void, status::error>;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

        auto reset_kv_cache() -> std::expected<void, status::error>;

    private:
        explicit gqa_softmax_slw_qknorm(
            configs::model_config model_config,
            operations::rope rope,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights_qknorm> weights,
            std::unique_ptr<component::kv_cache> KV_cache,
            std::size_t window);

        configs::model_config m_config;
        operations::rope m_rope;
        std::shared_ptr<buffer::gqa_buffer> m_buffer;
        std::unique_ptr<weights::gqa_weights_qknorm> m_weights;
        std::unique_ptr<component::kv_cache> m_kv_cache;
        configs::hardware_config m_hw_config;
        std::size_t m_window;
    };
} // namespace component
