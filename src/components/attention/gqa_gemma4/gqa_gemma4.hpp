#pragma once

#include "components/attention/gqa_gemma4/weights.hpp"
#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rope/rope.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/hardware_config.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <vector>

namespace component {
    class gqa_gemma4
    {
    public:
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;
        using cache_type  = qk_norm::component::kv_cache;

        /**
         * @param kv_cache        the cache this layer reads (and writes, if computes_kv)
         * @param computes_kv     false for KV-shared layers
         * @param sliding_window  window size for sliding layers, nullopt for full attention
         */
        static auto construct(
            const configs::model_config& model_config,
            const configs::rope_config& rope_config,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights_gemma4>& weights,
            std::shared_ptr<cache_type> kv_cache,
            bool computes_kv,
            std::optional<std::size_t> sliding_window) -> gqa_gemma4;

        // Prefill, single prompt (batch.prompt_at(0)), no padding.
        auto forward_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            configs::batch_config& batch) -> std::expected<void, status::error>;

        // Decode, single prompt.
        auto forward_next_parallel(
            std::vector<tiled::row_row_major_numa_bf16>& input_x,
            std::vector<tiled::row_row_major_numa_bf16>& output_x,
            configs::batch_config& batch) -> std::expected<void, status::error>;

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;
        auto reset() -> std::expected<void, status::error>;
        auto reset_kv_cache() -> std::expected<void, status::error>;

        auto kv_cache() const noexcept -> std::shared_ptr<cache_type> { return m_kv_cache; }

        // Debug: names dump files after the layer (see KAI_DUMP_LAYER).
        void set_layer_index(std::size_t i) noexcept { m_layer_index = i; }

    private:
        explicit gqa_gemma4(
            configs::model_config model_config,
            operations::rope rope,
            std::shared_ptr<buffer::gqa_buffer> buffer,
            std::unique_ptr<weights::gqa_weights_gemma4> weights,
            std::shared_ptr<cache_type> kv_cache,
            bool computes_kv,
            std::optional<std::size_t> window);

        configs::model_config m_config;
        operations::rope m_rope;
        std::shared_ptr<buffer::gqa_buffer> m_buffer;
        std::unique_ptr<weights::gqa_weights_gemma4> m_weights;
        std::shared_ptr<cache_type> m_kv_cache;
        configs::hardware_config m_hw_config;
        bool m_computes_kv;
        std::optional<std::size_t> m_window;
        std::vector<value_type> m_v_norm_ones; // V-norm has no weight: RMSNorm with all-ones gamma
        std::size_t m_layer_index{ static_cast<std::size_t>(-1) };
    };
} // namespace component