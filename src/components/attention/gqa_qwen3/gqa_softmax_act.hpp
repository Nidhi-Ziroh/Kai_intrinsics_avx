#pragma once

#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/attention/gqa_qwen3/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/rope/rope.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/bitmask.hpp"
#include "optimizer/hardware_config.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <vector>

namespace qk_norm {
    namespace component {

        // Qwen3 GQA. Same structure as component::gqa_softmax; the difference is
        // that Q and K carry a per-head RMSNorm (and no QKV bias), so the
        // projection kernels are the *_qwen3 / *_norm_rope variants.
        class gqa_softmax
        {
        public:
            using value_type  = __bf16;                         ///< Element type (bfloat16).
            using matrix_type = tiled::row_row_major_numa_bf16; ///< Tiled NUMA-aware bf16 matrix.

            /**
             * @brief Factory: construct a @c gqa_softmax from model and RoPE configs.
             *
             * Builds the RoPE operator sized for the combined input-buffer and
             * KV-cache context window, then wraps the supplied weights and KV cache
             * via move semantics.
             *
             * @param model_config  Model hyperparameters (hidden dim, heads, d_k, …).
             * @param rope_config   RoPE frequency/scaling parameters.
             * @param buffer        Shared scratch buffer for Q/K/V intermediate results.
             * @param weights       Owning pointer to GQA weight tensors (Q/K/V/O).
             * @param kv_cache      Owning pointer to the KV cache for this layer.
             * @return              A fully initialised @c gqa_softmax instance.
             */
            static auto construct(
                const configs::model_config& model_config,
                const configs::rope_config& rope_config,
                std::shared_ptr<buffer::gqa_buffer> buffer,
                std::unique_ptr<weights::gqa_weights>& weights,
                std::unique_ptr<component::kv_cache>& kv_cache) -> gqa_softmax;

            auto forward_parallel(
                std::vector<tiled::row_row_major_numa_bf16>& output_x,
                std::vector<tiled::row_row_major_numa_bf16>& input_x,
                configs::batch_config& batch) -> std::expected<void, status::error>;

            /** Prefill forward pass — the ONLY prefill entry that computes:
             *  projects all tokens to Q/K/V (RoPE on Q and K), writes K/V into
             *  the cache, runs causal-masked softmax attention, and applies W_o
             *  into @p output_x. */
            auto forward_parallel_batch(
                std::vector<tiled::row_row_major_numa_bf16>& output_x,
                std::vector<tiled::row_row_major_numa_bf16>& input_x,
                const utils::bitmask& mask,
                configs::batch_config& batch) -> std::expected<void, status::error>;

            /**
             * @brief Decode forward pass — processes a single next token in parallel.
             *
             * Updates the KV cache for the new token, computes Q via GEMV+RoPE,
             * calculates attention scores over the full cached context, applies
             * softmax, accumulates the weighted value sum, and writes through W_o.
             *
             * Uses the same thread pool as @ref forward_parallel but dispatches
             * lighter GEMV kernels suited for single-row tensors.
             *
             * @param input_x   Single-token input activation (one tile per NUMA node).
             * @param output_x  Output activation for the projected token.
             * @param batch     Batch metadata carrying the current sequence number.
             * @return          Empty expected on success, or a propagated @c status::error.
             */
            auto forward_next_parallel(
                std::vector<tiled::row_row_major_numa_bf16>& input_x,
                std::vector<tiled::row_row_major_numa_bf16>& output_x,
                configs::batch_config& batch) -> std::expected<void, status::error>;

            /**
             * @brief Batched decode forward pass — one next token per prompt.
             *
             * Expects @p input_x[0] to hold one embedding row per request (row r =
             * request r's last token) and the shared buffers to be resized to
             * @c batch.total_requests() rows via
             * @ref resize_for_next_token_generation . Projects all rows to Q/K/V in
             * one GEMM (RoPE position = each request's own sequence number),
             * appends each request's K/V row to its own cache slabs, runs the
             * attention GEMVs per request against that cache, and writes all
             * output rows through W_o in one GEMM.
             *
             * @param input_x   One embedding row per request (single tile).
             * @param output_x  Output activations, row r belongs to request r.
             * @param batch     Batch metadata carrying per-prompt sequence numbers.
             * @return          Empty expected on success, or a propagated @c status::error.
             */
            auto forward_next_parallel_batch(
                std::vector<tiled::row_row_major_numa_bf16>& input_x,
                std::vector<tiled::row_row_major_numa_bf16>& output_x,
                configs::batch_config& batch) -> std::expected<void, status::error>;
            /**
             * @brief Transition from prefill mode to single-token-generation mode.
             *
             * Resizes the shared GQA scratch buffer so that subsequent
             * @ref forward_next_parallel calls operate on single-row tensors.
             *
             * @param rows 1 for single-prompt decode; the number of prompts for
             *             batched decode (one buffer row per request).
             * @return Empty expected on success, or a propagated @c status::error.
             */
            auto resize_for_next_token_generation(std::size_t rows = 1)
                -> std::expected<void, status::error>;

            /**
             * @brief Reset attention buffer state back to pre-prefill defaults.
             *
             * Restores buffer sizes so the instance can be reused for a new
             * inference request. Does not clear the KV cache; use @ref reset_kv_cache
             * for that.
             *
             * @return Empty expected on success, or a propagated @c status::error.
             */
            auto reset() -> std::expected<void, status::error>;

            /**
             * @brief Clear the KV cache and shrink it back to its initial capacity.
             *
             * Resets tile dimensions of every cache_K and cache_V slab to the
             * initial node-tiling sizes and zero-fills all entries, making the
             * layer ready to service a fresh conversation.
             *
             * @return Empty expected on success, or a propagated @c status::error.
             */
            auto reset_kv_cache() -> std::expected<void, status::error>;

        private:
            explicit gqa_softmax(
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
} // namespace qk_norm