#pragma once

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/kernel/fusion.hpp"
#include "core/kernel/gemm_parallel.hpp"
#include "core/kernel/kv_cache_gemm.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/utils.hpp"
#include "omp.h"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>
namespace component {
    class gqa_softmax_rpe
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;

        static auto construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::shared_ptr<buffer::relative_bias_encoding_buffer> relative_bias_buffer,
            std::unique_ptr<weights::gqa_weights>& weights,
            std::unique_ptr<component::kv_cache>& kv_cache)
        {
            return gqa_softmax_rpe(
                model_config.clone(),
                std::move(buffer),
                std::move(relative_bias_buffer),
                std::move(weights),
                std::move(kv_cache));
        }

        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) -> std::expected<void, status::error>;

        static auto p_merge_output(
            std::vector<tiled::row_row_major_numa_bf16>& input_vec,
            std::vector<tiled::row_row_major_numa_bf16>& output_x) -> void;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

        auto reset_kv_cache() -> std::expected<void, status::error>;

    private:
        explicit gqa_softmax_rpe(
            configs::model_config model_config,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::shared_ptr<buffer::relative_bias_encoding_buffer> relative_bias_buffer,
            std::unique_ptr<weights::gqa_weights> weights,
            std::unique_ptr<component::kv_cache> KV_cache);

        configs::model_config m_config;
        std::shared_ptr<buffer::gqa_buffer> m_buffer;
        std::shared_ptr<buffer::relative_bias_encoding_buffer> m_relative_bias_buffer;
        std::unique_ptr<weights::gqa_weights> m_weights;
        std::unique_ptr<kv_cache> m_kv_cache;
        configs::hardware_config m_hw_config;
    };
} // namespace component
