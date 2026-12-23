#pragma once

#include "core/error/error_utils.hpp"
#include "core/utils/logger.hpp"
#include "model_size/model_size.hpp"
#include "utils.hpp"
#include <array>
#include <cstddef>
#include <cstdlib>
#include <type_traits>
#include <vector>

// This file used only by model planner. DO not use it directly
namespace optimizer {

    struct ffn_decode_geometry
    {
        std::size_t vec_dim;
        std::size_t w1w2_N;
        std::size_t w1w2_N_rem;
        std::size_t w1w2_N_padded;
        std::size_t w1w2_per_Node;
        std::size_t w3_K;
        std::size_t w3_K_padded;
        std::size_t actual_parts_per_node;

        static constexpr auto construct(
            std::size_t vector_dim,
            std::size_t inner_dim,
            std::size_t nodes          = 4,
            std::size_t cores_per_node = 24) noexcept -> ffn_decode_geometry
        {
            const auto per_node = inner_dim / nodes;
            const auto per_core = (per_node + cores_per_node - 1) / cores_per_node;
            // w1/w2 column chunk per core, at AMX N  (16).
            const auto n = ((per_core + 15) / 16) * 16;
            // w3 row chunk per core, at AMX K  (128).
            const auto w3_k  = ((per_core + 127) / 128) * 128;
            const auto parts = (per_node + n - 1) / n;
            return { .vec_dim               = vector_dim,
                     .w1w2_N                = n,
                     .w1w2_N_rem            = per_node - ((parts - 1) * n),
                     .w1w2_N_padded         = cores_per_node * n,
                     .w1w2_per_Node         = per_node,
                     .w3_K                  = w3_k,
                     .w3_K_padded           = cores_per_node * w3_k,
                     .actual_parts_per_node = parts };
        }
    };

    // 96-core | 2 sockets | 4 NUMA nodes (2 nodes/socket)
    // input_x  : striped by socket (nodes 0,1 → part 0; nodes 2,3 → part 1)
    // w1       : striped by socket (nodes 0,1 → part 0; nodes 2,3 → part 1)
    // xw1_out  : one partition per NUMA node
    template <model_type M>
    struct partition_96core
    {
        static constexpr std::size_t nodes          = model_params<M>::i_xeon_96c::nodes;
        static constexpr std::size_t input_x_parts  = model_params<M>::i_xeon_96c::input_x_parts;
        static constexpr std::size_t lm_input_parts = model_params<M>::i_xeon_96c::lm_input_parts;
        static constexpr std::size_t ffn_weights_w1_parts =
            model_params<M>::i_xeon_96c::ffn_weights_w1_parts;
        static constexpr std::size_t ffn_weights_w2_parts =
            model_params<M>::i_xeon_96c::ffn_weights_w2_parts;
        static constexpr std::size_t ffn_weights_w3_parts =
            model_params<M>::i_xeon_96c::ffn_weights_w3_parts;
        static constexpr std::size_t ffn_out_xw1_parts =
            model_params<M>::i_xeon_96c::ffn_out_xw1_parts;
        static constexpr std::size_t ffn_out_xw2_parts =
            model_params<M>::i_xeon_96c::ffn_out_xw2_parts;
        static constexpr std::size_t ffn_out_o1_out_parts =
            model_params<M>::i_xeon_96c::ffn_out_o1_out_parts;
        static constexpr std::size_t ffn_out_w3_out_parts =
            model_params<M>::i_xeon_96c::ffn_out_w3_out_parts;
        static constexpr std::size_t lm_w1_parts = model_params<M>::i_xeon_96c::lm_w1_parts;
        static constexpr std::size_t logit_parts = model_params<M>::i_xeon_96c::logit_parts;
        static constexpr std::array<std::size_t, input_x_parts> input_x_node_id =
            model_params<M>::i_xeon_96c::input_x_node_id;
        static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id =
            model_params<M>::i_xeon_96c::lm_input_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id =
            model_params<M>::i_xeon_96c::ffn_weights_w1_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id =
            model_params<M>::i_xeon_96c::ffn_weights_w2_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id =
            model_params<M>::i_xeon_96c::ffn_weights_w3_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id =
            model_params<M>::i_xeon_96c::ffn_out_xw1_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id =
            model_params<M>::i_xeon_96c::ffn_out_xw2_node_id;
        static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id =
            model_params<M>::i_xeon_96c::ffn_out_o1_node_id;
        static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id =
            model_params<M>::i_xeon_96c::ffn_out_w3_out_node_id;
        static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id =
            model_params<M>::i_xeon_96c::lm_w1_node_id;
        static constexpr std::array<std::size_t, logit_parts> logit_node_id =
            model_params<M>::i_xeon_96c::logit_node_id;

        static constexpr std::array<std::size_t, nodes> input_x_idx =
            model_params<M>::i_xeon_96c::input_x_idx;
        static constexpr std::array<std::size_t, nodes> input_rms_out_idx =
            model_params<M>::i_xeon_96c::input_rms_out_idx;

        static constexpr std::array<std::size_t, nodes> lm_input_idx =
            model_params<M>::i_xeon_96c::lm_input_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx =
            model_params<M>::i_xeon_96c::ffn_weights_w1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx =
            model_params<M>::i_xeon_96c::ffn_weights_w2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx =
            model_params<M>::i_xeon_96c::ffn_weights_w3_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx =
            model_params<M>::i_xeon_96c::ffn_out_xw1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx =
            model_params<M>::i_xeon_96c::ffn_out_xw2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx =
            model_params<M>::i_xeon_96c::ffn_out_o1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx =
            model_params<M>::i_xeon_96c::ffn_out_w3_idx;
        static constexpr std::array<std::size_t, nodes> lm_w1_idx =
            model_params<M>::i_xeon_96c::lm_w1_idx;
        static constexpr std::array<std::size_t, nodes> logit_idx =
            model_params<M>::i_xeon_96c::logit_idx;

        // GQA
        static constexpr std::size_t attn_weights_wkv_parts =
            model_params<M>::i_xeon_96c::attn_weights_wkv_parts;
        static constexpr std::size_t attn_weights_wq_parts =
            model_params<M>::i_xeon_96c::attn_weights_wq_parts;
        static constexpr std::size_t attn_weights_wo_parts =
            model_params<M>::i_xeon_96c::attn_weights_wo_parts;
        static constexpr std::size_t attn_out_KV_parts =
            model_params<M>::i_xeon_96c::attn_out_KV_parts;
        static constexpr std::size_t attn_out_Q_parts =
            model_params<M>::i_xeon_96c::attn_out_Q_parts;
        static constexpr std::size_t attn_cache_KV_parts =
            model_params<M>::i_xeon_96c::attn_cache_KV_parts;
        static constexpr std::size_t attn_out_QKT_parts =
            model_params<M>::i_xeon_96c::attn_out_QKT_parts;
        static constexpr std::size_t attn_out_QKTV_parts =
            model_params<M>::i_xeon_96c::attn_out_QKTV_parts;
        static constexpr std::size_t attn_out_wo_parts =
            model_params<M>::i_xeon_96c::attn_out_wo_parts;

        static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id =
            model_params<M>::i_xeon_96c::attn_weights_wkv_node_id;
        static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id =
            model_params<M>::i_xeon_96c::attn_weights_wq_node_id;
        static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id =
            model_params<M>::i_xeon_96c::attn_weights_wo_node_id;
        static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id =
            model_params<M>::i_xeon_96c::attn_out_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id =
            model_params<M>::i_xeon_96c::attn_out_Q_node_id;
        static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id =
            model_params<M>::i_xeon_96c::attn_cache_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id =
            model_params<M>::i_xeon_96c::attn_out_QKT_node_id;
        static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id =
            model_params<M>::i_xeon_96c::attn_out_QKTV_node_id;
        static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id =
            model_params<M>::i_xeon_96c::attn_out_wo_node_id;

        static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx =
            model_params<M>::i_xeon_96c::attn_weights_wkv_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx =
            model_params<M>::i_xeon_96c::attn_weights_wq_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx =
            model_params<M>::i_xeon_96c::attn_weights_wo_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_KV_idx =
            model_params<M>::i_xeon_96c::attn_out_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_Q_idx =
            model_params<M>::i_xeon_96c::attn_out_Q_idx;
        static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx =
            model_params<M>::i_xeon_96c::attn_cache_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx =
            model_params<M>::i_xeon_96c::attn_out_QKTV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx =
            model_params<M>::i_xeon_96c::attn_out_QKT_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_wo_idx =
            model_params<M>::i_xeon_96c::attn_out_wo_idx;

        static constexpr std::array<std::size_t, 96> gqa_head_id_for_core =
            model_params<M>::i_xeon_96c::gqa_head_id_for_core;
        static constexpr std::array<std::size_t, 96> gqa_next_head_id_for_core =
            model_params<M>::i_xeon_96c::gqa_next_head_id_for_core;
        static constexpr std::array<std::size_t, 96> gqa_kv_head_id_for_core =
            model_params<M>::i_xeon_96c::gqa_kv_head_id_for_core;
        static constexpr std::array<std::size_t, 96> gqa_next_kv_head_id_for_core =
            model_params<M>::i_xeon_96c::gqa_next_kv_head_id_for_core;

        static constexpr std::size_t heads_per_node = model_params<M>::i_xeon_96c::heads_per_node;
        static constexpr std::size_t kv_heads_per_node =
            model_params<M>::i_xeon_96c::kv_heads_per_node;
        static constexpr std::size_t cores_per_head = model_params<M>::i_xeon_96c::cores_per_head;
        static constexpr std::size_t cores_per_head_next =
            model_params<M>::i_xeon_96c::cores_per_head_next;

        // When a node has more heads than
        // cores, single core will work on multiple heads. Defaults to 1 (one head per core group)
        // for every layout that does not declare it, so no other model header has to change.
        static constexpr std::size_t heads_per_core = []
        {
            if constexpr (requires { model_params<M>::i_xeon_96c::heads_per_core; })
            {
                return model_params<M>::i_xeon_96c::heads_per_core;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();
        static constexpr std::size_t heads_per_core_next = []
        {
            if constexpr (requires { model_params<M>::i_xeon_96c::heads_per_core_next; })
            {
                return model_params<M>::i_xeon_96c::heads_per_core_next;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();

        static constexpr std::size_t active_cores_per_node =
            cores_per_head * heads_per_node / heads_per_core;
        static constexpr std::size_t active_cores_per_node_next =
            cores_per_head_next * heads_per_node / heads_per_core_next;

        struct node_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_96c::node_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_x_row_M;
                }
                static const std::size_t value = buff_sz.value() / 2;
                return value;
            }
            static constexpr std::size_t sz_x_col_N =
                model_params<M>::i_xeon_96c::node_tiling::sz_x_col_N;
            static constexpr std::size_t sz_w1_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_w1_col_tile;
            static constexpr std::size_t sz_w2_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_w2_col_tile;
            static constexpr std::size_t sz_w3_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_w3_col_tile;
            static constexpr std::size_t sz_o1_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_o1_col_tile;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value() / 2;
                return value;
            }

            // Attention
            static constexpr std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_wkv_col_tile;
            static constexpr std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_col_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }

            static auto sz_cache_k_capacity_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_CACHE_KV_SZ",
                    model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_capacity_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_capacity_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
        };
        struct core_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            { // fallback to input size
                auto buff_sz =
                    get_env_size("KAI_X_SZ", model_params<M>::i_xeon_96c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::i_xeon_96c::core_tiling::sz_x_row_M);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::i_xeon_96c::core_tiling::sz_x_row_M;
                    }
                    static const std::size_t value = buff_sz.value() / 2;
                    return value;
                }
                return buff_sz.value();
            }

            static auto sz_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W1_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_96c::core_tiling::sz_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w2_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W2_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_96c::core_tiling::sz_w2_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w3_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W3_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_96c::core_tiling::sz_w3_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }

            static constexpr std::size_t sz_o1_col_tile =
                model_params<M>::i_xeon_96c::core_tiling::sz_o1_col_tile;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_96c::core_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value() / 2;
                return value;
            }

            // Attention
            static inline std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_96c::core_tiling::sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_96c::core_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_96c::core_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_96c::core_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_96c::core_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz =
                    get_env_size("KAI_X_SZ", model_params<M>::i_xeon_96c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                { // fallback to input size
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::i_xeon_96c::core_tiling::sz_x_row_M);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::i_xeon_96c::core_tiling::sz_x_row_M;
                    }
                    static const std::size_t value = buff_sz.value() / 2;
                    return value;
                }
                return buff_sz.value();
            }
        };
    };

    // 8 CCDs - 16c each -> viewd as 4 sockets of 2 nodes of 16c each. Weights are partitioned by
    // number of sockets and input is partitioned by nodes per socket

    template <model_type M>
    struct partition_128core
    {
        static constexpr std::size_t nodes         = model_params<M>::amd_epyc_128c::nodes;
        static constexpr std::size_t input_x_parts = model_params<M>::amd_epyc_128c::input_x_parts;
        static constexpr std::size_t lm_input_parts =
            model_params<M>::amd_epyc_128c::lm_input_parts;
        static constexpr std::size_t ffn_weights_w1_parts =
            model_params<M>::amd_epyc_128c::ffn_weights_w1_parts;
        static constexpr std::size_t ffn_weights_w2_parts =
            model_params<M>::amd_epyc_128c::ffn_weights_w2_parts;
        static constexpr std::size_t ffn_weights_w3_parts =
            model_params<M>::amd_epyc_128c::ffn_weights_w3_parts;
        static constexpr std::size_t ffn_out_xw1_parts =
            model_params<M>::amd_epyc_128c::ffn_out_xw1_parts;
        static constexpr std::size_t ffn_out_xw2_parts =
            model_params<M>::amd_epyc_128c::ffn_out_xw2_parts;
        static constexpr std::size_t ffn_out_o1_out_parts =
            model_params<M>::amd_epyc_128c::ffn_out_o1_out_parts;
        static constexpr std::size_t ffn_out_w3_out_parts =
            model_params<M>::amd_epyc_128c::ffn_out_w3_out_parts;
        static constexpr std::size_t lm_w1_parts = model_params<M>::amd_epyc_128c::lm_w1_parts;
        static constexpr std::size_t logit_parts = model_params<M>::amd_epyc_128c::logit_parts;
        static constexpr std::array<std::size_t, input_x_parts> input_x_node_id =
            model_params<M>::amd_epyc_128c::input_x_node_id;
        static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id =
            model_params<M>::amd_epyc_128c::lm_input_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id =
            model_params<M>::amd_epyc_128c::ffn_weights_w1_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id =
            model_params<M>::amd_epyc_128c::ffn_weights_w2_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id =
            model_params<M>::amd_epyc_128c::ffn_weights_w3_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id =
            model_params<M>::amd_epyc_128c::ffn_out_xw1_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id =
            model_params<M>::amd_epyc_128c::ffn_out_xw2_node_id;
        static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id =
            model_params<M>::amd_epyc_128c::ffn_out_o1_node_id;
        static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id =
            model_params<M>::amd_epyc_128c::ffn_out_w3_out_node_id;
        static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id =
            model_params<M>::amd_epyc_128c::lm_w1_node_id;
        static constexpr std::array<std::size_t, logit_parts> logit_node_id =
            model_params<M>::amd_epyc_128c::logit_node_id;

        static constexpr std::array<std::size_t, nodes> input_x_idx =
            model_params<M>::amd_epyc_128c::input_x_idx;
        static constexpr std::array<std::size_t, nodes> input_rms_out_idx =
            model_params<M>::amd_epyc_128c::input_rms_out_idx;

        static constexpr std::array<std::size_t, nodes> lm_input_idx =
            model_params<M>::amd_epyc_128c::lm_input_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx =
            model_params<M>::amd_epyc_128c::ffn_weights_w1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx =
            model_params<M>::amd_epyc_128c::ffn_weights_w2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx =
            model_params<M>::amd_epyc_128c::ffn_weights_w3_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx =
            model_params<M>::amd_epyc_128c::ffn_out_xw1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx =
            model_params<M>::amd_epyc_128c::ffn_out_xw2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx =
            model_params<M>::amd_epyc_128c::ffn_out_o1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx =
            model_params<M>::amd_epyc_128c::ffn_out_w3_idx;
        static constexpr std::array<std::size_t, nodes> lm_w1_idx =
            model_params<M>::amd_epyc_128c::lm_w1_idx;
        static constexpr std::array<std::size_t, nodes> logit_idx =
            model_params<M>::amd_epyc_128c::logit_idx;

        // GQA
        static constexpr std::size_t attn_weights_wkv_parts =
            model_params<M>::amd_epyc_128c::attn_weights_wkv_parts;
        static constexpr std::size_t attn_weights_wq_parts =
            model_params<M>::amd_epyc_128c::attn_weights_wq_parts;
        static constexpr std::size_t attn_weights_wo_parts =
            model_params<M>::amd_epyc_128c::attn_weights_wo_parts;
        static constexpr std::size_t attn_out_KV_parts =
            model_params<M>::amd_epyc_128c::attn_out_KV_parts;
        static constexpr std::size_t attn_out_Q_parts =
            model_params<M>::amd_epyc_128c::attn_out_Q_parts;
        static constexpr std::size_t attn_cache_KV_parts =
            model_params<M>::amd_epyc_128c::attn_cache_KV_parts;
        static constexpr std::size_t attn_out_QKT_parts =
            model_params<M>::amd_epyc_128c::attn_out_QKT_parts;
        static constexpr std::size_t attn_out_QKTV_parts =
            model_params<M>::amd_epyc_128c::attn_out_QKTV_parts;
        static constexpr std::size_t attn_out_wo_parts =
            model_params<M>::amd_epyc_128c::attn_out_wo_parts;

        static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id =
            model_params<M>::amd_epyc_128c::attn_weights_wkv_node_id;
        static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id =
            model_params<M>::amd_epyc_128c::attn_weights_wq_node_id;
        static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id =
            model_params<M>::amd_epyc_128c::attn_weights_wo_node_id;
        static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id =
            model_params<M>::amd_epyc_128c::attn_out_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id =
            model_params<M>::amd_epyc_128c::attn_out_Q_node_id;
        static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id =
            model_params<M>::amd_epyc_128c::attn_cache_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id =
            model_params<M>::amd_epyc_128c::attn_out_QKT_node_id;
        static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id =
            model_params<M>::amd_epyc_128c::attn_out_QKTV_node_id;
        static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id =
            model_params<M>::amd_epyc_128c::attn_out_wo_node_id;

        static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx =
            model_params<M>::amd_epyc_128c::attn_weights_wkv_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx =
            model_params<M>::amd_epyc_128c::attn_weights_wq_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx =
            model_params<M>::amd_epyc_128c::attn_weights_wo_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_KV_idx =
            model_params<M>::amd_epyc_128c::attn_out_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_Q_idx =
            model_params<M>::amd_epyc_128c::attn_out_Q_idx;
        static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx =
            model_params<M>::amd_epyc_128c::attn_cache_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx =
            model_params<M>::amd_epyc_128c::attn_out_QKTV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx =
            model_params<M>::amd_epyc_128c::attn_out_QKT_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_wo_idx =
            model_params<M>::amd_epyc_128c::attn_out_wo_idx;

        static constexpr std::array<std::size_t, 128> gqa_head_id_for_core =
            model_params<M>::amd_epyc_128c::gqa_head_id_for_core;
        static constexpr std::array<std::size_t, 128> gqa_next_head_id_for_core =
            model_params<M>::amd_epyc_128c::gqa_next_head_id_for_core;
        static constexpr std::array<std::size_t, 128> gqa_kv_head_id_for_core =
            model_params<M>::amd_epyc_128c::gqa_kv_head_id_for_core;
        static constexpr std::array<std::size_t, 128> gqa_next_kv_head_id_for_core =
            model_params<M>::amd_epyc_128c::gqa_next_kv_head_id_for_core;

        static constexpr std::size_t heads_per_node =
            model_params<M>::amd_epyc_128c::heads_per_node;
        static constexpr std::size_t kv_heads_per_node =
            model_params<M>::amd_epyc_128c::kv_heads_per_node;
        static constexpr std::size_t cores_per_head =
            model_params<M>::amd_epyc_128c::cores_per_head;
        static constexpr std::size_t cores_per_head_next =
            model_params<M>::amd_epyc_128c::cores_per_head_next;

        // Heads a single core walks in turn when a node has more heads than
        // cores. Defaults to 1 (one head per core group) for every layout that
        // does not declare it, so no other model header has to change.
        static constexpr std::size_t heads_per_core = []
        {
            if constexpr (requires { model_params<M>::amd_epyc_128c::heads_per_core; })
            {
                return model_params<M>::amd_epyc_128c::heads_per_core;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();
        static constexpr std::size_t heads_per_core_next = []
        {
            if constexpr (requires { model_params<M>::amd_epyc_128c::heads_per_core_next; })
            {
                return model_params<M>::amd_epyc_128c::heads_per_core_next;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();

        // Cores of a node that take part in the per-head attention passes.
        // Covers both regimes: cores cooperating on one head (cores_per_head >
        // 1) and one core walking several heads (heads_per_core > 1).
        static constexpr std::size_t active_cores_per_node =
            cores_per_head * heads_per_node / heads_per_core;
        static constexpr std::size_t active_cores_per_node_next =
            cores_per_head_next * heads_per_node / heads_per_core_next;

        struct node_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::amd_epyc_128c::node_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::amd_epyc_128c::node_tiling::sz_x_row_M;
                }
                static const std::size_t value = buff_sz.value() / 2;
                return value;
            }
            static constexpr std::size_t sz_x_col_N =
                model_params<M>::amd_epyc_128c::node_tiling::sz_x_col_N;
            static constexpr std::size_t sz_w1_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_w1_col_tile;
            static constexpr std::size_t sz_w2_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_w2_col_tile;
            static constexpr std::size_t sz_w3_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_w3_col_tile;
            static constexpr std::size_t sz_o1_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_o1_col_tile;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::amd_epyc_128c::node_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value() / 4;
                return value;
            }

            // Attention
            static constexpr std::size_t sz_wkv_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_wkv_col_tile;
            static constexpr std::size_t sz_wq_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::amd_epyc_128c::node_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::amd_epyc_128c::node_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::amd_epyc_128c::node_tiling::sz_cache_k_col_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }

            static auto sz_cache_k_capacity_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_CACHE_KV_SZ",
                    model_params<M>::amd_epyc_128c::node_tiling::sz_cache_k_capacity_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::amd_epyc_128c::node_tiling::sz_cache_k_capacity_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
        };
        struct core_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            { // fallback to input size
                auto buff_sz = get_env_size(
                    "KAI_X_SZ",
                    model_params<M>::amd_epyc_128c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::amd_epyc_128c::core_tiling::sz_x_row_M);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::amd_epyc_128c::core_tiling::sz_x_row_M;
                    }
                    static const std::size_t value = buff_sz.value() / 2;
                    return value;
                }
                return buff_sz.value();
            }

            static auto sz_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W1_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::amd_epyc_128c::core_tiling::sz_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w2_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W2_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::amd_epyc_128c::core_tiling::sz_w2_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w3_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W3_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::amd_epyc_128c::core_tiling::sz_w3_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }

            static constexpr std::size_t sz_o1_col_tile =
                model_params<M>::amd_epyc_128c::core_tiling::sz_o1_col_tile;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::amd_epyc_128c::core_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value() / 4;
                return value;
            }

            // Attention
            static inline std::size_t sz_wkv_col_tile =
                model_params<M>::amd_epyc_128c::core_tiling::sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile =
                model_params<M>::amd_epyc_128c::core_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::amd_epyc_128c::core_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::amd_epyc_128c::core_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::amd_epyc_128c::core_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_X_SZ",
                    model_params<M>::amd_epyc_128c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                { // fallback to input size
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::amd_epyc_128c::core_tiling::sz_x_row_M);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::amd_epyc_128c::core_tiling::sz_x_row_M;
                    }
                    static const std::size_t value = buff_sz.value() / 2;
                    return value;
                }
                return buff_sz.value();
            }
        };
    };

    // 24-core layout for the rest.
    template <model_type M>
    struct partition_72core
    {
        static constexpr std::size_t nodes          = model_params<M>::i_xeon_72c::nodes;
        static constexpr std::size_t input_x_parts  = model_params<M>::i_xeon_72c::input_x_parts;
        static constexpr std::size_t lm_input_parts = model_params<M>::i_xeon_72c::lm_input_parts;
        static constexpr std::size_t ffn_weights_w1_parts =
            model_params<M>::i_xeon_72c::ffn_weights_w1_parts;
        static constexpr std::size_t ffn_weights_w2_parts =
            model_params<M>::i_xeon_72c::ffn_weights_w2_parts;
        static constexpr std::size_t ffn_weights_w3_parts =
            model_params<M>::i_xeon_72c::ffn_weights_w3_parts;
        static constexpr std::size_t ffn_out_xw1_parts =
            model_params<M>::i_xeon_72c::ffn_out_xw1_parts;
        static constexpr std::size_t ffn_out_xw2_parts =
            model_params<M>::i_xeon_72c::ffn_out_xw2_parts;
        static constexpr std::size_t ffn_out_o1_out_parts =
            model_params<M>::i_xeon_72c::ffn_out_o1_out_parts;
        static constexpr std::size_t ffn_out_w3_out_parts =
            model_params<M>::i_xeon_72c::ffn_out_w3_out_parts;
        static constexpr std::size_t lm_w1_parts = model_params<M>::i_xeon_72c::lm_w1_parts;
        static constexpr std::size_t logit_parts = model_params<M>::i_xeon_72c::logit_parts;
        static constexpr std::array<std::size_t, input_x_parts> input_x_node_id =
            model_params<M>::i_xeon_72c::input_x_node_id;
        static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id =
            model_params<M>::i_xeon_72c::lm_input_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id =
            model_params<M>::i_xeon_72c::ffn_weights_w1_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id =
            model_params<M>::i_xeon_72c::ffn_weights_w2_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id =
            model_params<M>::i_xeon_72c::ffn_weights_w3_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id =
            model_params<M>::i_xeon_72c::ffn_out_xw1_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id =
            model_params<M>::i_xeon_72c::ffn_out_xw2_node_id;
        static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id =
            model_params<M>::i_xeon_72c::ffn_out_o1_node_id;
        static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id =
            model_params<M>::i_xeon_72c::ffn_out_w3_out_node_id;
        static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id =
            model_params<M>::i_xeon_72c::lm_w1_node_id;
        static constexpr std::array<std::size_t, logit_parts> logit_node_id =
            model_params<M>::i_xeon_72c::logit_node_id;

        static constexpr std::array<std::size_t, nodes> input_x_idx =
            model_params<M>::i_xeon_72c::input_x_idx;
        static constexpr std::array<std::size_t, nodes> input_rms_out_idx =
            model_params<M>::i_xeon_72c::input_rms_out_idx;

        static constexpr std::array<std::size_t, nodes> lm_input_idx =
            model_params<M>::i_xeon_72c::lm_input_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx =
            model_params<M>::i_xeon_72c::ffn_weights_w1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx =
            model_params<M>::i_xeon_72c::ffn_weights_w2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx =
            model_params<M>::i_xeon_72c::ffn_weights_w3_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx =
            model_params<M>::i_xeon_72c::ffn_out_xw1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx =
            model_params<M>::i_xeon_72c::ffn_out_xw2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx =
            model_params<M>::i_xeon_72c::ffn_out_o1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx =
            model_params<M>::i_xeon_72c::ffn_out_w3_idx;
        static constexpr std::array<std::size_t, nodes> lm_w1_idx =
            model_params<M>::i_xeon_72c::lm_w1_idx;
        static constexpr std::array<std::size_t, nodes> logit_idx =
            model_params<M>::i_xeon_72c::logit_idx;

        // GQA
        static constexpr std::size_t attn_weights_wkv_parts =
            model_params<M>::i_xeon_72c::attn_weights_wkv_parts;
        static constexpr std::size_t attn_weights_wq_parts =
            model_params<M>::i_xeon_72c::attn_weights_wq_parts;
        static constexpr std::size_t attn_weights_wo_parts =
            model_params<M>::i_xeon_72c::attn_weights_wo_parts;
        static constexpr std::size_t attn_out_KV_parts =
            model_params<M>::i_xeon_72c::attn_out_KV_parts;
        static constexpr std::size_t attn_out_Q_parts =
            model_params<M>::i_xeon_72c::attn_out_Q_parts;
        static constexpr std::size_t attn_cache_KV_parts =
            model_params<M>::i_xeon_72c::attn_cache_KV_parts;
        static constexpr std::size_t attn_out_QKT_parts =
            model_params<M>::i_xeon_72c::attn_out_QKT_parts;
        static constexpr std::size_t attn_out_QKTV_parts =
            model_params<M>::i_xeon_72c::attn_out_QKTV_parts;
        static constexpr std::size_t attn_out_wo_parts =
            model_params<M>::i_xeon_72c::attn_out_wo_parts;

        static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id =
            model_params<M>::i_xeon_72c::attn_weights_wkv_node_id;
        static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id =
            model_params<M>::i_xeon_72c::attn_weights_wq_node_id;
        static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id =
            model_params<M>::i_xeon_72c::attn_weights_wo_node_id;
        static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id =
            model_params<M>::i_xeon_72c::attn_out_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id =
            model_params<M>::i_xeon_72c::attn_out_Q_node_id;
        static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id =
            model_params<M>::i_xeon_72c::attn_cache_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id =
            model_params<M>::i_xeon_72c::attn_out_QKT_node_id;
        static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id =
            model_params<M>::i_xeon_72c::attn_out_QKTV_node_id;
        static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id =
            model_params<M>::i_xeon_72c::attn_out_wo_node_id;

        static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx =
            model_params<M>::i_xeon_72c::attn_weights_wkv_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx =
            model_params<M>::i_xeon_72c::attn_weights_wq_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx =
            model_params<M>::i_xeon_72c::attn_weights_wo_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_KV_idx =
            model_params<M>::i_xeon_72c::attn_out_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_Q_idx =
            model_params<M>::i_xeon_72c::attn_out_Q_idx;
        static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx =
            model_params<M>::i_xeon_72c::attn_cache_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx =
            model_params<M>::i_xeon_72c::attn_out_QKTV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx =
            model_params<M>::i_xeon_72c::attn_out_QKT_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_wo_idx =
            model_params<M>::i_xeon_72c::attn_out_wo_idx;

        static constexpr std::array<std::size_t, 72> gqa_head_id_for_core =
            model_params<M>::i_xeon_72c::gqa_head_id_for_core;
        static constexpr std::array<std::size_t, 72> gqa_next_head_id_for_core =
            model_params<M>::i_xeon_72c::gqa_next_head_id_for_core;
        static constexpr std::array<std::size_t, 72> gqa_kv_head_id_for_core =
            model_params<M>::i_xeon_72c::gqa_kv_head_id_for_core;
        static constexpr std::array<std::size_t, 72> gqa_next_kv_head_id_for_core =
            model_params<M>::i_xeon_72c::gqa_next_kv_head_id_for_core;

        static constexpr std::size_t heads_per_node = model_params<M>::i_xeon_72c::heads_per_node;
        static constexpr std::size_t kv_heads_per_node =
            model_params<M>::i_xeon_72c::kv_heads_per_node;
        static constexpr std::size_t cores_per_head = model_params<M>::i_xeon_72c::cores_per_head;
        static constexpr std::size_t cores_per_head_next =
            model_params<M>::i_xeon_72c::cores_per_head_next;

        static constexpr std::size_t heads_per_core = []
        {
            if constexpr (requires { model_params<M>::i_xeon_72c::heads_per_core; })
            {
                return model_params<M>::i_xeon_72c::heads_per_core;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();
        static constexpr std::size_t heads_per_core_next = []
        {
            if constexpr (requires { model_params<M>::i_xeon_72c::heads_per_core_next; })
            {
                return model_params<M>::i_xeon_72c::heads_per_core_next;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();

        // Cores of a node that take part in the per-head attention passes.
        // Covers both regimes: cores cooperating on one head (cores_per_head >
        // 1) and one core walking several heads (heads_per_core > 1).
        static constexpr std::size_t active_cores_per_node =
            cores_per_head * heads_per_node / heads_per_core;
        static constexpr std::size_t active_cores_per_node_next =
            cores_per_head_next * heads_per_node / heads_per_core_next;

        struct node_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_72c::node_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_72c::node_tiling::sz_x_row_M;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
            static constexpr std::size_t sz_x_col_N     = model_params<M>::vector_dim;
            static constexpr std::size_t sz_w1_col_tile = model_params<M>::inner_dim;
            static constexpr std::size_t sz_w2_col_tile = model_params<M>::inner_dim;
            static constexpr std::size_t sz_w3_col_tile =
                model_params<M>::i_xeon_72c::node_tiling::sz_w3_col_tile;
            static constexpr std::size_t sz_o1_col_tile = model_params<M>::inner_dim;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_72c::node_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            // Attention
            static constexpr std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_72c::node_tiling::sz_wkv_col_tile;
            static constexpr std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_72c::node_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_72c::node_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_72c::node_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_72c::node_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_72c::node_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_72c::node_tiling::sz_cache_k_col_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }

            static auto sz_cache_k_capacity_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_CACHE_KV_SZ",
                    model_params<M>::i_xeon_72c::node_tiling::sz_cache_k_capacity_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_72c::node_tiling::sz_cache_k_capacity_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
        };
        struct core_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            { // KAI_X_SZ first (as on 96c), whole KAI_BUFFER_IN_SZ otherwise —
              // single partition, so no socket halving.
                auto buff_sz =
                    get_env_size("KAI_X_SZ", model_params<M>::i_xeon_72c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::i_xeon_72c::core_tiling::sz_x_row_M);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::i_xeon_72c::core_tiling::sz_x_row_M;
                    }
                    static const std::size_t value = buff_sz.value();
                    return value;
                }
                return buff_sz.value();
            }
            static auto sz_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W1_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_72c::core_tiling::sz_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w2_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W2_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_72c::core_tiling::sz_w2_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w3_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W3_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_72c::core_tiling::sz_w3_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static constexpr std::size_t sz_o1_col_tile = model_params<M>::inner_dim;
            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1024);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_72c::core_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }

            // Attention
            static inline std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_72c::core_tiling::sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_72c::core_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_72c::core_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_72c::core_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_72c::core_tiling::sz_cache_k_row_tile;
            static auto sz_cache_k_col_tile() -> std::size_t
            { // KAI_X_SZ first (as on 96c): this is the prefill k_partition.
                auto buff_sz = get_env_size(
                    "KAI_X_SZ",
                    model_params<M>::i_xeon_72c::core_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::i_xeon_72c::core_tiling::sz_cache_k_col_tile);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::i_xeon_72c::core_tiling::sz_cache_k_col_tile;
                    }
                    static const std::size_t value = buff_sz.value();
                    return value;
                }
                return buff_sz.value();
            }
        };
    };

    // 48-core | 1 socket | 2 NUMA nodes
    // input_x  : striped by NUMA node
    // w1       : replicated across both nodes (single partition)
    // xw1_out  : one partition per NUMA node
    struct partition_48core
    {
    };

    // 24-core | 1 socket | 1 NUMA node
    // all tensors reside in a single partition
    template <model_type M>
    struct partition_24core
    {
        static constexpr std::size_t nodes          = model_params<M>::i_xeon_24c::nodes;
        static constexpr std::size_t input_x_parts  = model_params<M>::i_xeon_24c::input_x_parts;
        static constexpr std::size_t lm_input_parts = model_params<M>::i_xeon_24c::lm_input_parts;
        static constexpr std::size_t ffn_weights_w1_parts =
            model_params<M>::i_xeon_24c::ffn_weights_w1_parts;
        static constexpr std::size_t ffn_weights_w2_parts =
            model_params<M>::i_xeon_24c::ffn_weights_w2_parts;
        static constexpr std::size_t ffn_weights_w3_parts =
            model_params<M>::i_xeon_24c::ffn_weights_w3_parts;
        static constexpr std::size_t ffn_out_xw1_parts =
            model_params<M>::i_xeon_24c::ffn_out_xw1_parts;
        static constexpr std::size_t ffn_out_xw2_parts =
            model_params<M>::i_xeon_24c::ffn_out_xw2_parts;
        static constexpr std::size_t ffn_out_o1_out_parts =
            model_params<M>::i_xeon_24c::ffn_out_o1_out_parts;
        static constexpr std::size_t ffn_out_w3_out_parts =
            model_params<M>::i_xeon_24c::ffn_out_w3_out_parts;
        static constexpr std::size_t lm_w1_parts = model_params<M>::i_xeon_24c::lm_w1_parts;
        static constexpr std::size_t logit_parts = model_params<M>::i_xeon_24c::logit_parts;
        static constexpr std::array<std::size_t, input_x_parts> input_x_node_id =
            model_params<M>::i_xeon_24c::input_x_node_id;
        static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id =
            model_params<M>::i_xeon_24c::lm_input_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id =
            model_params<M>::i_xeon_24c::ffn_weights_w1_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id =
            model_params<M>::i_xeon_24c::ffn_weights_w2_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id =
            model_params<M>::i_xeon_24c::ffn_weights_w3_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id =
            model_params<M>::i_xeon_24c::ffn_out_xw1_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id =
            model_params<M>::i_xeon_24c::ffn_out_xw2_node_id;
        static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id =
            model_params<M>::i_xeon_24c::ffn_out_o1_node_id;
        static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id =
            model_params<M>::i_xeon_24c::ffn_out_w3_out_node_id;
        static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id =
            model_params<M>::i_xeon_24c::lm_w1_node_id;
        static constexpr std::array<std::size_t, logit_parts> logit_node_id =
            model_params<M>::i_xeon_24c::logit_node_id;

        static constexpr std::array<std::size_t, nodes> input_x_idx =
            model_params<M>::i_xeon_24c::input_x_idx;
        static constexpr std::array<std::size_t, nodes> input_rms_out_idx =
            model_params<M>::i_xeon_24c::input_rms_out_idx;

        static constexpr std::array<std::size_t, nodes> lm_input_idx =
            model_params<M>::i_xeon_24c::lm_input_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx =
            model_params<M>::i_xeon_24c::ffn_weights_w1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx =
            model_params<M>::i_xeon_24c::ffn_weights_w2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx =
            model_params<M>::i_xeon_24c::ffn_weights_w3_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx =
            model_params<M>::i_xeon_24c::ffn_out_xw1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx =
            model_params<M>::i_xeon_24c::ffn_out_xw2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx =
            model_params<M>::i_xeon_24c::ffn_out_o1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx =
            model_params<M>::i_xeon_24c::ffn_out_w3_idx;
        static constexpr std::array<std::size_t, nodes> lm_w1_idx =
            model_params<M>::i_xeon_24c::lm_w1_idx;
        static constexpr std::array<std::size_t, nodes> logit_idx =
            model_params<M>::i_xeon_24c::logit_idx;

        // GQA
        static constexpr std::size_t attn_weights_wkv_parts =
            model_params<M>::i_xeon_24c::attn_weights_wkv_parts;
        static constexpr std::size_t attn_weights_wq_parts =
            model_params<M>::i_xeon_24c::attn_weights_wq_parts;
        static constexpr std::size_t attn_weights_wo_parts =
            model_params<M>::i_xeon_24c::attn_weights_wo_parts;
        static constexpr std::size_t attn_out_KV_parts =
            model_params<M>::i_xeon_24c::attn_out_KV_parts;
        static constexpr std::size_t attn_out_Q_parts =
            model_params<M>::i_xeon_24c::attn_out_Q_parts;
        static constexpr std::size_t attn_cache_KV_parts =
            model_params<M>::i_xeon_24c::attn_cache_KV_parts;
        static constexpr std::size_t attn_out_QKT_parts =
            model_params<M>::i_xeon_24c::attn_out_QKT_parts;
        static constexpr std::size_t attn_out_QKTV_parts =
            model_params<M>::i_xeon_24c::attn_out_QKTV_parts;
        static constexpr std::size_t attn_out_wo_parts =
            model_params<M>::i_xeon_24c::attn_out_wo_parts;

        static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id =
            model_params<M>::i_xeon_24c::attn_weights_wkv_node_id;
        static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id =
            model_params<M>::i_xeon_24c::attn_weights_wq_node_id;
        static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id =
            model_params<M>::i_xeon_24c::attn_weights_wo_node_id;
        static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id =
            model_params<M>::i_xeon_24c::attn_out_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id =
            model_params<M>::i_xeon_24c::attn_out_Q_node_id;
        static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id =
            model_params<M>::i_xeon_24c::attn_cache_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id =
            model_params<M>::i_xeon_24c::attn_out_QKT_node_id;
        static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id =
            model_params<M>::i_xeon_24c::attn_out_QKTV_node_id;
        static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id =
            model_params<M>::i_xeon_24c::attn_out_wo_node_id;

        static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx =
            model_params<M>::i_xeon_24c::attn_weights_wkv_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx =
            model_params<M>::i_xeon_24c::attn_weights_wq_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx =
            model_params<M>::i_xeon_24c::attn_weights_wo_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_KV_idx =
            model_params<M>::i_xeon_24c::attn_out_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_Q_idx =
            model_params<M>::i_xeon_24c::attn_out_Q_idx;
        static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx =
            model_params<M>::i_xeon_24c::attn_cache_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx =
            model_params<M>::i_xeon_24c::attn_out_QKTV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx =
            model_params<M>::i_xeon_24c::attn_out_QKT_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_wo_idx =
            model_params<M>::i_xeon_24c::attn_out_wo_idx;

        static constexpr std::array<std::size_t, 24> gqa_head_id_for_core =
            model_params<M>::i_xeon_24c::gqa_head_id_for_core;
        static constexpr std::array<std::size_t, 24> gqa_next_head_id_for_core =
            model_params<M>::i_xeon_24c::gqa_next_head_id_for_core;
        static constexpr std::array<std::size_t, 24> gqa_kv_head_id_for_core =
            model_params<M>::i_xeon_24c::gqa_kv_head_id_for_core;
        static constexpr std::array<std::size_t, 24> gqa_next_kv_head_id_for_core =
            model_params<M>::i_xeon_24c::gqa_next_kv_head_id_for_core;

        static constexpr std::size_t heads_per_node = model_params<M>::i_xeon_24c::heads_per_node;
        static constexpr std::size_t kv_heads_per_node =
            model_params<M>::i_xeon_24c::kv_heads_per_node;
        static constexpr std::size_t cores_per_head = model_params<M>::i_xeon_24c::cores_per_head;
        static constexpr std::size_t cores_per_head_next =
            model_params<M>::i_xeon_24c::cores_per_head_next;

        static constexpr std::size_t heads_per_core = []
        {
            if constexpr (requires { model_params<M>::i_xeon_24c::heads_per_core; })
            {
                return model_params<M>::i_xeon_24c::heads_per_core;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();
        static constexpr std::size_t heads_per_core_next = []
        {
            if constexpr (requires { model_params<M>::i_xeon_24c::heads_per_core_next; })
            {
                return model_params<M>::i_xeon_24c::heads_per_core_next;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();

        static constexpr std::size_t active_cores_per_node =
            cores_per_head * heads_per_node / heads_per_core;
        static constexpr std::size_t active_cores_per_node_next =
            cores_per_head_next * heads_per_node / heads_per_core_next;

        struct node_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_24c::node_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_24c::node_tiling::sz_x_row_M;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
            static constexpr std::size_t sz_x_col_N     = model_params<M>::vector_dim;
            static constexpr std::size_t sz_w1_col_tile = model_params<M>::inner_dim;
            static constexpr std::size_t sz_w2_col_tile = model_params<M>::inner_dim;
            static constexpr std::size_t sz_w3_col_tile =
                model_params<M>::i_xeon_24c::node_tiling::sz_w3_col_tile;
            static constexpr std::size_t sz_o1_col_tile = model_params<M>::inner_dim;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_lm_w1_col_tile / 2;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            // Attention
            static constexpr std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_24c::node_tiling::sz_wkv_col_tile;
            static constexpr std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_24c::node_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_24c::node_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_24c::node_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_24c::node_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_24c::node_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_col_tile / 2;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }

            static auto sz_cache_k_capacity_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_CACHE_KV_SZ",
                    model_params<M>::i_xeon_24c::node_tiling::sz_cache_k_capacity_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_24c::node_tiling::sz_cache_k_capacity_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
        };
        struct core_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_24c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_24c::core_tiling::sz_x_row_M;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
            static auto sz_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W1_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_24c::core_tiling::sz_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w2_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W2_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_24c::core_tiling::sz_w2_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w3_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W3_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_24c::core_tiling::sz_w3_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static constexpr std::size_t sz_o1_col_tile = model_params<M>::inner_dim;
            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1024);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_24c::core_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }

            // Attention
            static inline std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_24c::core_tiling::sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_24c::core_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_24c::core_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_24c::core_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_24c::core_tiling::sz_cache_k_row_tile;
            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_96c::node_tiling::sz_cache_k_col_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
        };
    };

    template <model_type M>
    struct partition_8core
    {
        static constexpr std::size_t nodes          = model_params<M>::i_xeon_8c::nodes;
        static constexpr std::size_t input_x_parts  = model_params<M>::i_xeon_8c::input_x_parts;
        static constexpr std::size_t lm_input_parts = model_params<M>::i_xeon_8c::lm_input_parts;
        static constexpr std::size_t ffn_weights_w1_parts =
            model_params<M>::i_xeon_8c::ffn_weights_w1_parts;
        static constexpr std::size_t ffn_weights_w2_parts =
            model_params<M>::i_xeon_8c::ffn_weights_w2_parts;
        static constexpr std::size_t ffn_weights_w3_parts =
            model_params<M>::i_xeon_8c::ffn_weights_w3_parts;
        static constexpr std::size_t ffn_out_xw1_parts =
            model_params<M>::i_xeon_8c::ffn_out_xw1_parts;
        static constexpr std::size_t ffn_out_xw2_parts =
            model_params<M>::i_xeon_8c::ffn_out_xw2_parts;
        static constexpr std::size_t ffn_out_o1_out_parts =
            model_params<M>::i_xeon_8c::ffn_out_o1_out_parts;
        static constexpr std::size_t ffn_out_w3_out_parts =
            model_params<M>::i_xeon_8c::ffn_out_w3_out_parts;
        static constexpr std::size_t lm_w1_parts = model_params<M>::i_xeon_8c::lm_w1_parts;
        static constexpr std::size_t logit_parts = model_params<M>::i_xeon_8c::logit_parts;
        static constexpr std::array<std::size_t, input_x_parts> input_x_node_id =
            model_params<M>::i_xeon_8c::input_x_node_id;
        static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id =
            model_params<M>::i_xeon_8c::lm_input_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id =
            model_params<M>::i_xeon_8c::ffn_weights_w1_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id =
            model_params<M>::i_xeon_8c::ffn_weights_w2_node_id;
        static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id =
            model_params<M>::i_xeon_8c::ffn_weights_w3_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id =
            model_params<M>::i_xeon_8c::ffn_out_xw1_node_id;
        static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id =
            model_params<M>::i_xeon_8c::ffn_out_xw2_node_id;
        static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id =
            model_params<M>::i_xeon_8c::ffn_out_o1_node_id;
        static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id =
            model_params<M>::i_xeon_8c::ffn_out_w3_out_node_id;
        static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id =
            model_params<M>::i_xeon_8c::lm_w1_node_id;
        static constexpr std::array<std::size_t, logit_parts> logit_node_id =
            model_params<M>::i_xeon_8c::logit_node_id;

        static constexpr std::array<std::size_t, nodes> input_x_idx =
            model_params<M>::i_xeon_8c::input_x_idx;
        static constexpr std::array<std::size_t, nodes> input_rms_out_idx =
            model_params<M>::i_xeon_8c::input_rms_out_idx;

        static constexpr std::array<std::size_t, nodes> lm_input_idx =
            model_params<M>::i_xeon_8c::lm_input_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx =
            model_params<M>::i_xeon_8c::ffn_weights_w1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx =
            model_params<M>::i_xeon_8c::ffn_weights_w2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx =
            model_params<M>::i_xeon_8c::ffn_weights_w3_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx =
            model_params<M>::i_xeon_8c::ffn_out_xw1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx =
            model_params<M>::i_xeon_8c::ffn_out_xw2_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx =
            model_params<M>::i_xeon_8c::ffn_out_o1_idx;
        static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx =
            model_params<M>::i_xeon_8c::ffn_out_w3_idx;
        static constexpr std::array<std::size_t, nodes> lm_w1_idx =
            model_params<M>::i_xeon_8c::lm_w1_idx;
        static constexpr std::array<std::size_t, nodes> logit_idx =
            model_params<M>::i_xeon_8c::logit_idx;

        // GQA
        static constexpr std::size_t attn_weights_wkv_parts =
            model_params<M>::i_xeon_8c::attn_weights_wkv_parts;
        static constexpr std::size_t attn_weights_wq_parts =
            model_params<M>::i_xeon_8c::attn_weights_wq_parts;
        static constexpr std::size_t attn_weights_wo_parts =
            model_params<M>::i_xeon_8c::attn_weights_wo_parts;
        static constexpr std::size_t attn_out_KV_parts =
            model_params<M>::i_xeon_8c::attn_out_KV_parts;
        static constexpr std::size_t attn_out_Q_parts =
            model_params<M>::i_xeon_8c::attn_out_Q_parts;
        static constexpr std::size_t attn_cache_KV_parts =
            model_params<M>::i_xeon_8c::attn_cache_KV_parts;
        static constexpr std::size_t attn_out_QKT_parts =
            model_params<M>::i_xeon_8c::attn_out_QKT_parts;
        static constexpr std::size_t attn_out_QKTV_parts =
            model_params<M>::i_xeon_8c::attn_out_QKTV_parts;
        static constexpr std::size_t attn_out_wo_parts =
            model_params<M>::i_xeon_8c::attn_out_wo_parts;

        static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id =
            model_params<M>::i_xeon_8c::attn_weights_wkv_node_id;
        static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id =
            model_params<M>::i_xeon_8c::attn_weights_wq_node_id;
        static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id =
            model_params<M>::i_xeon_8c::attn_weights_wo_node_id;
        static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id =
            model_params<M>::i_xeon_8c::attn_out_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id =
            model_params<M>::i_xeon_8c::attn_out_Q_node_id;
        static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id =
            model_params<M>::i_xeon_8c::attn_cache_KV_node_id;
        static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id =
            model_params<M>::i_xeon_8c::attn_out_QKT_node_id;
        static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id =
            model_params<M>::i_xeon_8c::attn_out_QKTV_node_id;
        static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id =
            model_params<M>::i_xeon_8c::attn_out_wo_node_id;

        static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx =
            model_params<M>::i_xeon_8c::attn_weights_wkv_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx =
            model_params<M>::i_xeon_8c::attn_weights_wq_idx;
        static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx =
            model_params<M>::i_xeon_8c::attn_weights_wo_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_KV_idx =
            model_params<M>::i_xeon_8c::attn_out_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_Q_idx =
            model_params<M>::i_xeon_8c::attn_out_Q_idx;
        static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx =
            model_params<M>::i_xeon_8c::attn_cache_KV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx =
            model_params<M>::i_xeon_8c::attn_out_QKTV_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx =
            model_params<M>::i_xeon_8c::attn_out_QKT_idx;
        static constexpr std::array<std::size_t, nodes> attn_out_wo_idx =
            model_params<M>::i_xeon_8c::attn_out_wo_idx;

        static constexpr auto gqa_head_id_for_core =
            model_params<M>::i_xeon_8c::gqa_head_id_for_core;
        static constexpr auto gqa_next_head_id_for_core =
            model_params<M>::i_xeon_8c::gqa_next_head_id_for_core;
        static constexpr auto gqa_kv_head_id_for_core =
            model_params<M>::i_xeon_8c::gqa_kv_head_id_for_core;
        static constexpr auto gqa_next_kv_head_id_for_core =
            model_params<M>::i_xeon_8c::gqa_next_kv_head_id_for_core;

        static constexpr std::size_t heads_per_node = model_params<M>::i_xeon_8c::heads_per_node;
        static constexpr std::size_t kv_heads_per_node =
            model_params<M>::i_xeon_8c::kv_heads_per_node;
        static constexpr std::size_t cores_per_head = model_params<M>::i_xeon_8c::cores_per_head;
        static constexpr std::size_t cores_per_head_next =
            model_params<M>::i_xeon_8c::cores_per_head_next;

        // Heads a single core walks in turn when a node has more heads than
        // cores. Defaults to 1 (one head per core group) for every layout that
        // does not declare it, so no other model header has to change.
        static constexpr std::size_t heads_per_core = []
        {
            if constexpr (requires { model_params<M>::i_xeon_8c::heads_per_core; })
            {
                return model_params<M>::i_xeon_8c::heads_per_core;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();
        static constexpr std::size_t heads_per_core_next = []
        {
            if constexpr (requires { model_params<M>::i_xeon_8c::heads_per_core_next; })
            {
                return model_params<M>::i_xeon_8c::heads_per_core_next;
            }
            else
            {
                return std::size_t{ 1 };
            }
        }();

        static constexpr std::size_t active_cores_per_node =
            cores_per_head * heads_per_node / heads_per_core;
        static constexpr std::size_t active_cores_per_node_next =
            cores_per_head_next * heads_per_node / heads_per_core_next;

        struct node_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_8c::node_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_8c::node_tiling::sz_x_row_M;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
            static constexpr std::size_t sz_x_col_N     = model_params<M>::vector_dim;
            static constexpr std::size_t sz_w1_col_tile = model_params<M>::inner_dim;
            static constexpr std::size_t sz_w2_col_tile = model_params<M>::inner_dim;
            static constexpr std::size_t sz_w3_col_tile =
                model_params<M>::i_xeon_8c::node_tiling::sz_w3_col_tile;
            static constexpr std::size_t sz_o1_col_tile = model_params<M>::inner_dim;

            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_8c::node_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            // Attention
            static constexpr std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_8c::node_tiling::sz_wkv_col_tile;
            static constexpr std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_8c::node_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_8c::node_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_8c::node_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_8c::node_tiling::sz_cache_k_row_tile;

            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_BUFFER_IN_SZ",
                    model_params<M>::i_xeon_8c::node_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_8c::node_tiling::sz_cache_k_col_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }

            static auto sz_cache_k_capacity_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_CACHE_KV_SZ",
                    model_params<M>::i_xeon_8c::node_tiling::sz_cache_k_capacity_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    return model_params<M>::i_xeon_8c::node_tiling::sz_cache_k_capacity_tile;
                }
                static const std::size_t value = buff_sz.value();
                return value;
            }
        };
        struct core_tiling
        {
            static auto sz_x_row_M() -> std::size_t
            {
                auto buff_sz =
                    get_env_size("KAI_X_SZ", model_params<M>::i_xeon_8c::core_tiling::sz_x_row_M);
                if (status::check_and_parse_error(buff_sz))
                {
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::i_xeon_8c::core_tiling::sz_x_row_M);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::i_xeon_8c::core_tiling::sz_x_row_M;
                    }
                    static const std::size_t value = buff_sz.value();
                    return value;
                }
                return buff_sz.value();
            }
            static auto sz_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W1_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_8c::core_tiling::sz_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w2_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W2_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_8c::core_tiling::sz_w2_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static auto sz_w3_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_W3_VSZ", 1000);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_8c::core_tiling::sz_w3_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }
            static constexpr std::size_t sz_o1_col_tile = model_params<M>::inner_dim;
            static auto sz_lm_w1_col_tile() -> std::size_t
            {
                auto sz = get_env_size("KAI_CLASSIFIERS", 1024);
                if (status::check_error(sz))
                {
                    return model_params<M>::i_xeon_8c::core_tiling::sz_lm_w1_col_tile;
                }
                static const std::size_t value = sz.value();
                return value;
            }

            // Attention
            static inline std::size_t sz_wkv_col_tile =
                model_params<M>::i_xeon_8c::core_tiling::sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile =
                model_params<M>::i_xeon_8c::core_tiling::sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile =
                model_params<M>::i_xeon_8c::core_tiling::sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile =
                model_params<M>::i_xeon_8c::core_tiling::sz_wo_col_tile;

            // Cache KV -
            static constexpr std::size_t sz_cache_k_row_tile =
                model_params<M>::i_xeon_8c::core_tiling::sz_cache_k_row_tile;
            static auto sz_cache_k_col_tile() -> std::size_t
            {
                auto buff_sz = get_env_size(
                    "KAI_X_SZ",
                    model_params<M>::i_xeon_8c::core_tiling::sz_cache_k_col_tile);
                if (status::check_and_parse_error(buff_sz))
                {
                    auto buff_sz = get_env_size(
                        "KAI_BUFFER_IN_SZ",
                        model_params<M>::i_xeon_8c::core_tiling::sz_cache_k_col_tile);
                    if (status::check_and_parse_error(buff_sz))
                    {
                        return model_params<M>::i_xeon_8c::core_tiling::sz_cache_k_col_tile;
                    }
                    static const std::size_t value = buff_sz.value();
                    return value;
                }
                return buff_sz.value();
            }
        };
    };

    // compile-time selection: partition_for<96, M> → partition_96core<M>, etc.
    template <std::size_t Cores, model_type M>
    using partition_for = std::conditional_t<
        (Cores == 128),
        partition_128core<M>,
        std::conditional_t<
            (Cores == 96),
            partition_96core<M>,
            std::conditional_t<
                (Cores == 72),
                partition_72core<M>,
                std::conditional_t<
                    (Cores == 48),
                    partition_48core,
                    std::conditional_t<(Cores == 8), partition_8core<M>, partition_24core<M>>>>>>;

    // runtime partition: same interface as compile-time types, selected via
    // initialize()

    struct partition_runtime
    {
        static inline std::size_t nodes;
        static inline std::size_t input_x_parts;
        static inline std::size_t lm_input_parts;
        static inline std::size_t ffn_weights_w1_parts;
        static inline std::size_t ffn_weights_w2_parts;
        static inline std::size_t ffn_weights_w3_parts;
        static inline std::size_t ffn_out_xw1_parts;
        static inline std::size_t ffn_out_xw2_parts;
        static inline std::size_t ffn_out_o1_out_parts;
        static inline std::size_t ffn_out_w3_out_parts;
        static inline std::size_t lm_w1_parts;
        static inline std::size_t logit_parts;

        static inline std::vector<std::size_t> input_x_node_id;
        static inline std::vector<std::size_t> lm_input_node_id;
        static inline std::vector<std::size_t> ffn_weights_w1_node_id;
        static inline std::vector<std::size_t> ffn_weights_w2_node_id;
        static inline std::vector<std::size_t> ffn_weights_w3_node_id;
        static inline std::vector<std::size_t> ffn_out_xw1_node_id;
        static inline std::vector<std::size_t> ffn_out_xw2_node_id;
        static inline std::vector<std::size_t> ffn_out_o1_node_id;
        static inline std::vector<std::size_t> ffn_out_w3_out_node_id;
        static inline std::vector<std::size_t> lm_w1_node_id;
        static inline std::vector<std::size_t> logit_node_id;

        static inline std::vector<std::size_t> input_x_idx;
        static inline std::vector<std::size_t> input_rms_out_idx;

        static inline std::vector<std::size_t> lm_input_idx;
        static inline std::vector<std::size_t> ffn_weights_w1_idx;
        static inline std::vector<std::size_t> ffn_weights_w2_idx;
        static inline std::vector<std::size_t> ffn_weights_w3_idx;
        static inline std::vector<std::size_t> ffn_out_xw1_idx;
        static inline std::vector<std::size_t> ffn_out_xw2_idx;
        static inline std::vector<std::size_t> ffn_out_o1_idx;
        static inline std::vector<std::size_t> ffn_out_w3_idx;
        static inline std::vector<std::size_t> lm_w1_idx;
        static inline std::vector<std::size_t> logit_idx;

        // ATTention
        static inline std::size_t attn_weights_wkv_parts;
        static inline std::size_t attn_weights_wq_parts;
        static inline std::size_t attn_weights_wo_parts;
        static inline std::size_t attn_out_KV_parts;
        static inline std::size_t attn_out_Q_parts;
        static inline std::size_t attn_cache_KV_parts;
        static inline std::size_t attn_out_QKT_parts;
        static inline std::size_t attn_out_QKTV_parts;
        static inline std::size_t attn_out_wo_parts;

        static inline std::vector<std::size_t> attn_weights_wkv_node_id;
        static inline std::vector<std::size_t> attn_weights_wq_node_id;
        static inline std::vector<std::size_t> attn_weights_wo_node_id;
        static inline std::vector<std::size_t> attn_out_KV_node_id;
        static inline std::vector<std::size_t> attn_out_Q_node_id;
        static inline std::vector<std::size_t> attn_cache_KV_node_id;
        static inline std::vector<std::size_t> attn_out_QKT_node_id;
        static inline std::vector<std::size_t> attn_out_QKTV_node_id;
        static inline std::vector<std::size_t> attn_out_wo_node_id;

        static inline std::size_t attn_weights_qkv_per_node_parts;
        static inline std::vector<std::size_t> attn_weights_qkv_per_node_node_id;
        static inline std::vector<std::size_t> attn_weights_qkv_per_node_idx;

        static inline std::vector<std::size_t> attn_weights_wkv_idx;
        static inline std::vector<std::size_t> attn_weights_wq_idx;
        static inline std::vector<std::size_t> attn_weights_wo_idx;
        static inline std::vector<std::size_t> attn_out_KV_idx;
        static inline std::vector<std::size_t> attn_out_Q_idx;
        static inline std::vector<std::size_t> attn_cache_KV_idx;
        static inline std::vector<std::size_t> attn_out_QKTV_idx;
        static inline std::vector<std::size_t> attn_out_QKT_idx;
        static inline std::vector<std::size_t> attn_out_wo_idx;

        static inline std::vector<std::size_t> gqa_head_id_for_core;
        static inline std::vector<std::size_t> gqa_next_head_id_for_core;
        static inline std::vector<std::size_t> gqa_kv_head_id_for_core;
        static inline std::vector<std::size_t> gqa_next_kv_head_id_for_core;

        static inline std::size_t heads_per_node;
        static inline std::size_t kv_heads_per_node;
        static inline std::size_t cores_per_head;
        static inline std::size_t cores_per_head_next;

        static inline std::size_t heads_per_core;
        static inline std::size_t heads_per_core_next;

        static auto active_cores_per_node() -> std::size_t
        {
            return cores_per_head * heads_per_node / heads_per_core;
        }
        static auto active_cores_per_node_next() -> std::size_t
        {
            return cores_per_head_next * heads_per_node / heads_per_core_next;
        }

        struct node_tiling
        {
            static inline std::size_t sz_x_row_M;
            static inline std::size_t sz_x_col_N;

            // FFN
            static inline std::size_t sz_w1_col_tile;
            static inline std::size_t sz_w2_col_tile;
            static inline std::size_t sz_w3_col_tile;
            static inline std::size_t sz_o1_col_tile;

            // MHA
            static inline std::size_t sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile;

            // Cache KV -
            static inline std::size_t sz_cache_k_row_tile;
            static inline std::size_t sz_cache_k_col_tile;
            static inline std::size_t sz_cache_k_capacity_tile;
            static inline std::size_t sz_lm_w1_col_tile;

            static inline std::size_t sz_x_row_M_batch;
        };
        struct core_tiling
        {
            static inline std::size_t sz_x_row_M;
            static inline std::size_t sz_w1_col_tile;
            static inline std::size_t sz_w2_col_tile;
            static inline std::size_t sz_w3_col_tile;
            static inline std::size_t sz_o1_col_tile;

            static inline std::size_t sz_wkv_col_tile;
            static inline std::size_t sz_wq_col_tile;
            static inline std::size_t sz_wo_row_tile;
            static inline std::size_t sz_wo_col_tile;

            // Cache KV -
            static inline std::size_t sz_cache_k_row_tile;
            static inline std::size_t sz_cache_k_col_tile;
            static inline std::size_t sz_lm_w1_col_tile;

            static inline std::size_t sz_x_row_M_batch;
        };

        template <typename P>
        static void init_from()
        {
            nodes                = P::nodes;
            input_x_parts        = P::input_x_parts;
            lm_input_parts       = P::lm_input_parts;
            ffn_weights_w1_parts = P::ffn_weights_w1_parts;
            ffn_weights_w2_parts = P::ffn_weights_w2_parts;
            ffn_weights_w3_parts = P::ffn_weights_w3_parts;
            ffn_out_xw1_parts    = P::ffn_out_xw1_parts;
            ffn_out_xw2_parts    = P::ffn_out_xw2_parts;
            ffn_out_o1_out_parts = P::ffn_out_o1_out_parts;
            ffn_out_w3_out_parts = P::ffn_out_w3_out_parts;
            lm_w1_parts          = P::lm_w1_parts;
            logit_parts          = P::logit_parts;

            input_x_node_id.assign(P::input_x_node_id.begin(), P::input_x_node_id.end());

            lm_input_node_id.assign(P::lm_input_node_id.begin(), P::lm_input_node_id.end());
            ffn_weights_w1_node_id.assign(
                P::ffn_weights_w1_node_id.begin(),
                P::ffn_weights_w1_node_id.end());
            ffn_weights_w2_node_id.assign(
                P::ffn_weights_w2_node_id.begin(),
                P::ffn_weights_w2_node_id.end());
            ffn_weights_w3_node_id.assign(
                P::ffn_weights_w3_node_id.begin(),
                P::ffn_weights_w3_node_id.end());
            ffn_out_xw1_node_id.assign(
                P::ffn_out_xw1_node_id.begin(),
                P::ffn_out_xw1_node_id.end());
            ffn_out_xw2_node_id.assign(
                P::ffn_out_xw2_node_id.begin(),
                P::ffn_out_xw2_node_id.end());
            ffn_out_o1_node_id.assign(P::ffn_out_o1_node_id.begin(), P::ffn_out_o1_node_id.end());
            ffn_out_w3_out_node_id.assign(
                P::ffn_out_w3_out_node_id.begin(),
                P::ffn_out_w3_out_node_id.end());
            lm_w1_node_id.assign(P::lm_w1_node_id.begin(), P::lm_w1_node_id.end());
            logit_node_id.assign(P::logit_node_id.begin(), P::logit_node_id.end());

            input_x_idx.assign(P::input_x_idx.begin(), P::input_x_idx.end());
            input_rms_out_idx.assign(P::input_rms_out_idx.begin(), P::input_rms_out_idx.end());

            lm_input_idx.assign(P::lm_input_idx.begin(), P::lm_input_idx.end());
            ffn_weights_w1_idx.assign(P::ffn_weights_w1_idx.begin(), P::ffn_weights_w1_idx.end());
            ffn_weights_w2_idx.assign(P::ffn_weights_w2_idx.begin(), P::ffn_weights_w2_idx.end());
            ffn_weights_w3_idx.assign(P::ffn_weights_w3_idx.begin(), P::ffn_weights_w3_idx.end());
            ffn_out_xw1_idx.assign(P::ffn_out_xw1_idx.begin(), P::ffn_out_xw1_idx.end());
            ffn_out_xw2_idx.assign(P::ffn_out_xw2_idx.begin(), P::ffn_out_xw2_idx.end());
            ffn_out_o1_idx.assign(P::ffn_out_o1_idx.begin(), P::ffn_out_o1_idx.end());
            ffn_out_w3_idx.assign(P::ffn_out_w3_idx.begin(), P::ffn_out_w3_idx.end());
            lm_w1_idx.assign(P::lm_w1_idx.begin(), P::lm_w1_idx.end());
            logit_idx.assign(P::logit_idx.begin(), P::logit_idx.end());

            node_tiling::sz_x_row_M        = P::node_tiling::sz_x_row_M();
            node_tiling::sz_x_col_N        = P::node_tiling::sz_x_col_N;
            node_tiling::sz_w1_col_tile    = P::node_tiling::sz_w1_col_tile;
            node_tiling::sz_w2_col_tile    = P::node_tiling::sz_w2_col_tile;
            node_tiling::sz_w3_col_tile    = P::node_tiling::sz_w3_col_tile;
            node_tiling::sz_o1_col_tile    = P::node_tiling::sz_o1_col_tile;
            node_tiling::sz_lm_w1_col_tile = P::node_tiling::sz_lm_w1_col_tile();
            node_tiling::sz_x_row_M_batch  = 32;

            core_tiling::sz_x_row_M        = P::core_tiling::sz_x_row_M();
            core_tiling::sz_w1_col_tile    = P::core_tiling::sz_w1_col_tile();
            core_tiling::sz_w2_col_tile    = P::core_tiling::sz_w2_col_tile();
            core_tiling::sz_w3_col_tile    = P::core_tiling::sz_w3_col_tile();
            core_tiling::sz_o1_col_tile    = P::core_tiling::sz_o1_col_tile;
            core_tiling::sz_lm_w1_col_tile = P::core_tiling::sz_lm_w1_col_tile();
            core_tiling::sz_x_row_M_batch  = 32;
            // Attention
            attn_weights_wkv_parts = P::attn_weights_wkv_parts;
            attn_weights_wq_parts  = P::attn_weights_wq_parts;
            attn_weights_wo_parts  = P::attn_weights_wo_parts;
            attn_out_KV_parts      = P::attn_out_KV_parts;
            attn_out_Q_parts       = P::attn_out_Q_parts;
            attn_cache_KV_parts    = P::attn_cache_KV_parts;
            attn_out_QKT_parts     = P::attn_out_QKT_parts;
            attn_out_QKTV_parts    = P::attn_out_QKTV_parts;
            attn_out_wo_parts      = P::attn_out_wo_parts;

            attn_weights_wkv_node_id.assign(
                P::attn_weights_wkv_node_id.begin(),
                P::attn_weights_wkv_node_id.end());
            attn_weights_wq_node_id.assign(
                P::attn_weights_wq_node_id.begin(),
                P::attn_weights_wq_node_id.end());
            attn_weights_wo_node_id.assign(
                P::attn_weights_wo_node_id.begin(),
                P::attn_weights_wo_node_id.end());
            attn_out_KV_node_id.assign(
                P::attn_out_KV_node_id.begin(),
                P::attn_out_KV_node_id.end());
            attn_out_Q_node_id.assign(P::attn_out_Q_node_id.begin(), P::attn_out_Q_node_id.end());
            attn_cache_KV_node_id.assign(
                P::attn_cache_KV_node_id.begin(),
                P::attn_cache_KV_node_id.end());
            attn_out_QKT_node_id.assign(
                P::attn_out_QKT_node_id.begin(),
                P::attn_out_QKT_node_id.end());
            attn_out_QKTV_node_id.assign(
                P::attn_out_QKTV_node_id.begin(),
                P::attn_out_QKTV_node_id.end());
            attn_out_wo_node_id.assign(
                P::attn_out_wo_node_id.begin(),
                P::attn_out_wo_node_id.end());

            // One Q/K/V weight part per NUMA node, part i stored on node i.
            attn_weights_qkv_per_node_parts = nodes;
            attn_weights_qkv_per_node_node_id.resize(nodes);
            attn_weights_qkv_per_node_idx.resize(nodes);
            for (std::size_t n = 0; n < nodes; ++n)
            {
                attn_weights_qkv_per_node_node_id[n] = n;
                attn_weights_qkv_per_node_idx[n]     = n;
            }

            attn_weights_wkv_idx.assign(
                P::attn_weights_wkv_idx.begin(),
                P::attn_weights_wkv_idx.end());
            attn_weights_wq_idx.assign(
                P::attn_weights_wq_idx.begin(),
                P::attn_weights_wq_idx.end());
            attn_weights_wo_idx.assign(
                P::attn_weights_wo_idx.begin(),
                P::attn_weights_wo_idx.end());
            attn_out_KV_idx.assign(P::attn_out_KV_idx.begin(), P::attn_out_KV_idx.end());
            attn_out_Q_idx.assign(P::attn_out_Q_idx.begin(), P::attn_out_Q_idx.end());
            attn_cache_KV_idx.assign(P::attn_cache_KV_idx.begin(), P::attn_cache_KV_idx.end());
            attn_out_QKTV_idx.assign(P::attn_out_QKTV_idx.begin(), P::attn_out_QKTV_idx.end());
            attn_out_QKT_idx.assign(P::attn_out_QKT_idx.begin(), P::attn_out_QKT_idx.end());
            attn_out_wo_idx.assign(P::attn_out_wo_idx.begin(), P::attn_out_wo_idx.end());
            gqa_head_id_for_core.assign(
                P::gqa_head_id_for_core.begin(),
                P::gqa_head_id_for_core.end());
            gqa_next_head_id_for_core.assign(
                P::gqa_next_head_id_for_core.begin(),
                P::gqa_next_head_id_for_core.end());
            gqa_kv_head_id_for_core.assign(
                P::gqa_kv_head_id_for_core.begin(),
                P::gqa_kv_head_id_for_core.end());
            gqa_next_kv_head_id_for_core.assign(
                P::gqa_next_kv_head_id_for_core.begin(),
                P::gqa_next_kv_head_id_for_core.end());
            heads_per_node      = P::heads_per_node;
            kv_heads_per_node   = P::kv_heads_per_node;
            cores_per_head      = P::cores_per_head;
            cores_per_head_next = P::cores_per_head_next;
            heads_per_core      = P::heads_per_core;
            heads_per_core_next = P::heads_per_core_next;

            node_tiling::sz_wkv_col_tile          = P::node_tiling::sz_wkv_col_tile;
            node_tiling::sz_wq_col_tile           = P::node_tiling::sz_wq_col_tile;
            node_tiling::sz_cache_k_row_tile      = P::node_tiling::sz_cache_k_row_tile;
            node_tiling::sz_cache_k_col_tile      = P::node_tiling::sz_cache_k_col_tile();
            node_tiling::sz_cache_k_capacity_tile = P::node_tiling::sz_cache_k_capacity_tile();
            node_tiling::sz_wo_row_tile           = P::node_tiling::sz_wo_row_tile;
            node_tiling::sz_wo_col_tile           = P::node_tiling::sz_wo_col_tile;

            core_tiling::sz_wkv_col_tile     = P::core_tiling::sz_wkv_col_tile;
            core_tiling::sz_wq_col_tile      = P::core_tiling::sz_wq_col_tile;
            core_tiling::sz_wo_row_tile      = P::core_tiling::sz_wo_row_tile;
            core_tiling::sz_wo_col_tile      = P::core_tiling::sz_wo_col_tile;
            core_tiling::sz_cache_k_row_tile = P::core_tiling::sz_cache_k_row_tile;
            core_tiling::sz_cache_k_col_tile = P::core_tiling::sz_cache_k_col_tile();
        }

        static auto validate() -> bool
        {
            bool ok  = true;
            auto chk = [&](const char* name, std::size_t val)
            {
                LOG_INFO("  {:<44} = {}{}", name, val, val == 0 ? "  [ZERO]" : "");
                if (val == 0) ok = false;
            };

            LOG_INFO("[partition_runtime] scalar parts:");
            chk("nodes", nodes);
            chk("input_x_parts", input_x_parts);
            chk("lm_input_parts", lm_input_parts);
            chk("ffn_weights_w1_parts", ffn_weights_w1_parts);
            chk("ffn_weights_w2_parts", ffn_weights_w2_parts);
            chk("ffn_weights_w3_parts", ffn_weights_w3_parts);
            chk("ffn_out_xw1_parts", ffn_out_xw1_parts);
            chk("ffn_out_xw2_parts", ffn_out_xw2_parts);
            chk("ffn_out_o1_out_parts", ffn_out_o1_out_parts);
            chk("ffn_out_w3_out_parts", ffn_out_w3_out_parts);
            chk("lm_w1_parts", lm_w1_parts);
            chk("logit_parts", logit_parts);

            LOG_INFO("[partition_runtime] attention parts:");
            chk("attn_weights_wkv_parts", attn_weights_wkv_parts);
            chk("attn_weights_wq_parts", attn_weights_wq_parts);
            chk("attn_weights_wo_parts", attn_weights_wo_parts);
            chk("attn_out_KV_parts", attn_out_KV_parts);
            chk("attn_out_Q_parts", attn_out_Q_parts);
            chk("attn_cache_KV_parts", attn_cache_KV_parts);
            chk("attn_out_QKT_parts", attn_out_QKT_parts);
            chk("attn_out_QKTV_parts", attn_out_QKTV_parts);
            chk("attn_out_wo_parts", attn_out_wo_parts);

            LOG_INFO("[partition_runtime] GQA scalars:");
            chk("heads_per_node", heads_per_node);
            chk("kv_heads_per_node", kv_heads_per_node);
            chk("cores_per_head", cores_per_head);
            chk("cores_per_head_next", cores_per_head_next);
            chk("heads_per_core", heads_per_core);
            chk("heads_per_core_next", heads_per_core_next);
            chk("active_cores_per_node", active_cores_per_node());
            chk("active_cores_per_node_next", active_cores_per_node_next());

            LOG_INFO("[partition_runtime] node_tiling:");
            chk("node_tiling::sz_x_row_M", node_tiling::sz_x_row_M);
            chk("node_tiling::sz_x_col_N", node_tiling::sz_x_col_N);
            chk("node_tiling::sz_w1_col_tile", node_tiling::sz_w1_col_tile);
            chk("node_tiling::sz_w2_col_tile", node_tiling::sz_w2_col_tile);
            chk("node_tiling::sz_w3_col_tile", node_tiling::sz_w3_col_tile);
            chk("node_tiling::sz_o1_col_tile", node_tiling::sz_o1_col_tile);
            chk("node_tiling::sz_lm_w1_col_tile", node_tiling::sz_lm_w1_col_tile);
            chk("node_tiling::sz_wkv_col_tile", node_tiling::sz_wkv_col_tile);
            chk("node_tiling::sz_wq_col_tile", node_tiling::sz_wq_col_tile);
            chk("node_tiling::sz_wo_row_tile", node_tiling::sz_wo_row_tile);
            chk("node_tiling::sz_wo_col_tile", node_tiling::sz_wo_col_tile);
            chk("node_tiling::sz_cache_k_row_tile", node_tiling::sz_cache_k_row_tile);
            chk("node_tiling::sz_cache_k_col_tile", node_tiling::sz_cache_k_col_tile);
            chk("node_tiling::sz_cache_k_capacity_tile", node_tiling::sz_cache_k_capacity_tile);

            LOG_INFO("[partition_runtime] core_tiling:");
            chk("core_tiling::sz_x_row_M", core_tiling::sz_x_row_M);
            chk("core_tiling::sz_w1_col_tile", core_tiling::sz_w1_col_tile);
            chk("core_tiling::sz_w2_col_tile", core_tiling::sz_w2_col_tile);
            chk("core_tiling::sz_w3_col_tile", core_tiling::sz_w3_col_tile);
            chk("core_tiling::sz_o1_col_tile", core_tiling::sz_o1_col_tile);
            chk("core_tiling::sz_wkv_col_tile", core_tiling::sz_wkv_col_tile);
            chk("core_tiling::sz_wq_col_tile", core_tiling::sz_wq_col_tile);
            chk("core_tiling::sz_wo_row_tile", core_tiling::sz_wo_row_tile);
            chk("core_tiling::sz_wo_col_tile", core_tiling::sz_wo_col_tile);
            chk("core_tiling::sz_cache_k_row_tile", core_tiling::sz_cache_k_row_tile);
            chk("core_tiling::sz_cache_k_col_tile", core_tiling::sz_cache_k_col_tile);

            LOG_INFO(
                "[partition_runtime] validation {}",
                ok ? "PASSED" : "FAILED (zero values detected)");
            return ok;
        }

        template <optimizer::model_type M>
        static void init_for_cores(std::size_t cores)
        {
            if constexpr (requires { typename model_params<M>::amd_epyc_128c; })
            {
                if (cores >= 128)
                {
                    init_from<partition_128core<M>>();
                    return;
                }
            }
            if (cores >= 96)
            {
                init_from<partition_96core<M>>();
                return;
            }
            if constexpr (requires { typename model_params<M>::i_xeon_72c; })
            {
                if (cores >= 72)
                {
                    init_from<partition_72core<M>>();
                    return;
                }
            }
            if constexpr (requires { typename model_params<M>::i_xeon_8c; })
            {
                if (cores == 8)
                {
                    init_from<partition_8core<M>>();
                    return;
                }
            }
            init_from<partition_24core<M>>();
        }

        static void initialize(std::size_t cores, optimizer::model_type model)
        {
            LOG_INFO("Cores {}", cores);
            switch (model)
            {
            case optimizer::model_mistral_7b:
                init_for_cores<optimizer::model_mistral_7b>(cores);
                break;
            case optimizer::model_qwen25_1_5B:
                init_for_cores<optimizer::model_qwen25_1_5B>(cores);
                break;
            case optimizer::model_falcon3_1B:
                init_for_cores<optimizer::model_falcon3_1B>(cores);
                break;
            case optimizer::model_phi3_mini_128k_instruct:
                init_for_cores<optimizer::model_phi3_mini_128k_instruct>(cores);
                break;
            case optimizer::model_gemma2_2b_it:
                init_for_cores<optimizer::model_gemma2_2b_it>(cores);
                break;
            case optimizer::model_whisper_small:
                init_for_cores<optimizer::model_whisper_small>(cores);
                break;
            case optimizer::model_whisper_tiny:
                init_for_cores<optimizer::model_whisper_tiny>(cores);
                break;
            case optimizer::model_whisper_base:
                init_for_cores<optimizer::model_whisper_base>(cores);
                break;
            case optimizer::model_whisper_medium:
                init_for_cores<optimizer::model_whisper_medium>(cores);
                break;
            case optimizer::model_whisper_large_v2:
                init_for_cores<optimizer::model_whisper_large_v2>(cores);
                break;
            case optimizer::model_whisper_large_v3:
                init_for_cores<optimizer::model_whisper_large_v3>(cores);
                break;
            case optimizer::model_whisper_large_v3_turbo:
                init_for_cores<optimizer::model_whisper_large_v3_turbo>(cores);
                break;
            case optimizer::model_qwen3_1_7B:
                init_for_cores<optimizer::model_qwen3_1_7B>(cores);
                break;
            case optimizer::model_gemma3_1b_it:
                init_for_cores<optimizer::model_gemma3_1b_it>(cores);
                break;
            case optimizer::model_gemma4_e4b_it:
                init_for_cores<optimizer::model_gemma4_e4b_it>(cores);
                break;
            case optimizer::model_gemma4_e4b_it_full:
                init_for_cores<optimizer::model_gemma4_e4b_it_full>(cores);
                break;
            case optimizer::model_qwen3_4B:
                init_for_cores<optimizer::model_qwen3_4B>(cores);
                break;
            case optimizer::model_vit_base_patch16_224:
                init_for_cores<optimizer::model_vit_base_patch16_224>(cores);
                break;
            case optimizer::model_qwen3_8B:
                init_for_cores<optimizer::model_qwen3_8B>(cores);
                break;
            case optimizer::model_Llama3_1_8B:
                init_for_cores<optimizer::model_Llama3_1_8B>(cores);
                break;
            case optimizer::model_vit_large_patch16_224:
                init_for_cores<optimizer::model_vit_large_patch16_224>(cores);
                break;
            case optimizer::model_Llama3_2_3B_Instruct:
                init_for_cores<optimizer::model_Llama3_2_3B_Instruct>(cores);
                break;
            case optimizer::model_phi4_mini_instruct:
                init_for_cores<optimizer::model_phi4_mini_instruct>(cores);
                break;
            case optimizer::model_qwen25_7B:
                init_for_cores<optimizer::model_qwen25_7B>(cores);
                break;
            case optimizer::model_qwen3_14B:
                init_for_cores<optimizer::model_qwen3_14B>(cores);
                break;
            case optimizer::model_Llama3_2_1B_Instruct:
                init_for_cores<optimizer::model_Llama3_2_1B_Instruct>(cores);
                break;
            case optimizer::model_qwen3_0_6B:
                init_for_cores<optimizer::model_qwen3_0_6B>(cores);
                break;
            case optimizer::model_bert_base:
                init_for_cores<optimizer::model_bert_base>(cores);
                break;
            case optimizer::model_allMiniLM:
                init_for_cores<optimizer::model_allMiniLM>(cores);
                break;
            case optimizer::model_flan_t5_large:
                init_for_cores<optimizer::model_flan_t5_large>(cores);
                break;
            case optimizer::model_flan_t5_base:
                init_for_cores<optimizer::model_flan_t5_base>(cores);
                break;
            case optimizer::model_flan_t5_small:
                init_for_cores<optimizer::model_flan_t5_small>(cores);
                break;
            case optimizer::model_flan_t5_xl:
                init_for_cores<optimizer::model_flan_t5_xl>(cores);
                break;
            case optimizer::model_flan_t5_xxl:
                init_for_cores<optimizer::model_flan_t5_xxl>(cores);
                break;
            case optimizer::model_vit_huge_patch14_224:
                init_for_cores<optimizer::model_vit_huge_patch14_224>(cores);
                break;
            };
        }
    };
} // namespace optimizer
