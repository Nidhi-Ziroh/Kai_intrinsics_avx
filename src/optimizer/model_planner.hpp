#pragma once

#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "optimizer/hardware_config.hpp"
#include "optimizer/model_size/model_size.hpp"
#include "optimizer/partitions.hpp"
#include "utils.hpp"

#include <cstddef>
#include <expected>
#include <omp.h>
#include <utility>
#include <vector>

/**

 *@brief Utility for determistic row-core assignment

 */

class model_planner
{
public:
    static inline const std::size_t max_threads = *get_env_size("OMP_NUM_THREADS", 24);
    // static_cast<std::size_t>(omp_get_max_threads());
    using partition = optimizer::partition_runtime;

private:
    static auto model() -> std::expected<optimizer::model_type, status::error>
    {
        auto result = model_type_from_env("KAI_MODEL");
        if (!result) { return result.error().propagate(); }
        return result.value();
    }
    static inline const bool partition_initialized_ = []
    {
        auto m = model();
        if (!m)
        {
            status::check_and_parse_error(m);
            return false;
        }
        partition::initialize(max_threads, *m);

#ifndef NDEBUG
        partition::validate();
#endif
        return true;
    }();

public:
    [[nodiscard]]
    static auto
    get_rms_row_indices(std::size_t rows, std::size_t core_id, std::size_t core_per_socket)
        -> std::expected<std::vector<size_t>, status::error>;

    [[nodiscard]]
    static auto get_gemm_block_indices(
        std::size_t total_cores,
        std::size_t core_index,
        std::size_t rows,
        std::size_t cols)
        -> std::expected<std::vector<std::pair<std::size_t, std::size_t>>, status::error>;

    template <typename dtype>
    static auto calculate_gemm_block_size(std::size_t m, std::size_t n, std::size_t k)
        -> std::expected<std::size_t, status::error>;

    template <typename dtype>
    static auto
    recalculate_size_k(std::size_t m, std::size_t n, std::size_t k, std::size_t cache_size)
        -> std::size_t;

    static auto get_gemm_block_idx_for_K_cache(
        std::size_t kv_head_index,
        tiled::matrix_view<__bf16, row_major, row_major> m)
        -> std::expected<std::vector<std::pair<std::size_t, std::size_t>>, status::error>;

    static auto get_gemm_block_idx_for_V_cache(
        std::size_t kv_head_index,
        tiled::matrix_view<__bf16, row_major, row_major> m)
        -> std::expected<std::vector<std::pair<std::size_t, std::size_t>>, status::error>;

    [[nodiscard]]
    static auto get_input_x_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_input_rms_out_idx(configs::hardware_config& hw_config, size_t core_id)
        -> size_t;

    static auto get_rms_part_cores(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_rms_part_local_tid(configs::hardware_config& hw_config, size_t core_id)
        -> size_t;

    static auto get_lm_input_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_w1_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_w2_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_w3_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_out_xw1_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_out_xw2_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_out_w3_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_ffn_out_o1_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_input_x_node_ids() -> std::vector<size_t>;

    static auto get_lm_input_node_ids() -> std::vector<size_t>;
    static auto get_ffn_w1_node_ids() -> std::vector<size_t>;
    static auto get_ffn_w2_node_ids() -> std::vector<size_t>;
    static auto get_ffn_w3_node_ids() -> std::vector<size_t>;
    static auto get_ffn_xw1_node_ids() -> std::vector<size_t>;
    static auto get_ffn_xw2_node_ids() -> std::vector<size_t>;
    static auto get_ffn_o1_node_ids() -> std::vector<size_t>;
    static auto get_ffn_w3_out_node_ids() -> std::vector<size_t>;
    // GQA
    static auto get_attn_wkv_node_ids() -> std::vector<size_t>;
    static auto get_attn_wq_node_ids() -> std::vector<size_t>;
    static auto get_attn_wo_node_ids() -> std::vector<size_t>;
    // Q/K/V split one part per NUMA node rather than one per socket.
    static auto get_attn_qkv_per_node_node_ids() -> std::vector<size_t>;
    static auto get_attn_qkv_per_node_idx(configs::hardware_config& hw_config, size_t core_id)
        -> size_t;
    static auto get_attn_wkv_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_attn_wq_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_attn_wo_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_attn_out_KV_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_attn_out_Q_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_attn_out_Q_node_ids() -> std::vector<size_t>;
    static auto get_attn_out_KV_node_ids() -> std::vector<size_t>;
    static auto get_attn_cache_KV_node_ids() -> std::vector<size_t>;
    static auto get_attn_out_QKT_node_ids() -> std::vector<size_t>;
    static auto get_attn_out_QKTV_node_ids() -> std::vector<size_t>;
    static auto get_attn_cache_KV_idx(configs::hardware_config& hw_config, size_t core_id)
        -> size_t;
    static auto get_attn_out_QKTV_idx(configs::hardware_config& hw_config, size_t core_id)
        -> size_t;
    static auto
    get_attn_out_QKT_idx(configs::hardware_config& hw_config, size_t core_id, size_t head_id)
        -> size_t;
    static auto get_attn_out_wo_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t;
    static auto get_attn_out_wo_node_ids() -> std::vector<size_t>;
    static auto get_lm_w1_idx(configs::hardware_config& hw_config, size_t core_id) -> std::size_t;
    static auto get_lm_w1_ids() -> std::vector<std::size_t>;
    static auto get_logit_idx(configs::hardware_config& hw_config, size_t core_id) -> std::size_t;
    static auto get_logit_ids() -> std::vector<std::size_t>;
};