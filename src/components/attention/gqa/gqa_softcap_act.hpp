#pragma once

#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rope/rope.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/hardware_config.hpp"

#include <cmath>
#include <cstring>
#include <expected>
#include <memory>
#include <vector>
namespace component {
    class gqa_softcap
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;

        static auto construct(
            const configs::model_config& model_config,
            const configs::rope_config& rope_config,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights>& weights,
            std::unique_ptr<component::kv_cache>& kv_cache) -> gqa_softcap;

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
        explicit gqa_softcap(
            configs::model_config model_config,
            operations::rope rope,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights> weights,
            std::unique_ptr<component::kv_cache> KV_cache);

        configs::model_config m_config;
        operations::rope m_rope;
        std::shared_ptr<buffer::gqa_buffer> m_buffer;
        std::unique_ptr<weights::gqa_weights> m_weights;
        std::unique_ptr<kv_cache> m_kv_cache;
        configs::hardware_config m_hw_config;
    };
} // namespace component
