#pragma once
#include <array>
#include <cstddef>

// Gemma 4 E4B (text) partition tables: 24, 96 and 128 cores.
//
// Gemma 4 has two attention shapes, and the attention tile sizes below equal head_dim:
//   model_gemma4_e4b_it       head_dim 256  sliding layers (35 of 42). Selected by KAI_MODEL.
//   model_gemma4_e4b_it_full  head_dim 512  full layers (5, 11, ..., 41). Made active only
//                                           while the full layers are constructed.
// The dk-sized tiles (sz_wkv/sz_wq/sz_wo_row/sz_cache_k_row) are read only at construction
// (weights, buffers, KV cache), never inside kernels, so switching tables between the two
// construction passes is enough. Everything else is identical in both types, so the
// runtime thread/head mapping is the same for every layer.
//
// Head layout follows model_qwen25_1_5B, which also has 2 KV heads:
//   8 Q heads, 2 KV heads (groups of 4).
//   4-node layouts: nodes 0,1 = Q heads 0-3 + KV head 0 (x halves 0 and 1)
//                   nodes 2,3 = Q heads 4-7 + KV head 1 (x halves 0 and 1)
//   amd_epyc_128c = the same 4-node layout with 32 cores per node (2 CCDs per imaginary node).

namespace optimizer {

    template <std::size_t DK>
    struct gemma4_e4b_layout
    {
        static constexpr std::size_t input_size = 128;
        static constexpr std::size_t vector_dim = 2560;
        static constexpr std::size_t inner_dim  = 10240;
        static constexpr std::size_t vocab_size = 262144;

        static constexpr std::size_t head_dim     = DK;
        static constexpr std::size_t num_heads    = 8;
        static constexpr std::size_t num_kv_heads = 2;

        // ------------------------------------------------------------------ 24 cores, 1 node
        struct i_xeon_24c
        {
            static constexpr std::size_t nodes                = 1;
            static constexpr std::size_t input_x_parts        = 1;
            static constexpr std::size_t lm_input_parts       = 1;
            static constexpr std::size_t ffn_weights_w1_parts = 1;
            static constexpr std::size_t ffn_weights_w2_parts = 1;
            static constexpr std::size_t ffn_weights_w3_parts = 1;
            static constexpr std::size_t ffn_out_xw1_parts    = 1;
            static constexpr std::size_t ffn_out_xw2_parts    = 1;
            static constexpr std::size_t ffn_out_o1_out_parts = 1;
            static constexpr std::size_t ffn_out_w3_out_parts = 1;
            static constexpr std::size_t lm_w1_parts          = 1;
            static constexpr std::size_t logit_parts          = 1;

            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id               = { 0 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id             = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id       = { 0 };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id       = { 0 };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id     = { 0 };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id = { 0 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id                   = { 0 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id                   = { 0 };

            static constexpr std::array<std::size_t, nodes> input_x_idx        = { 0 };
            static constexpr std::array<std::size_t, nodes> input_rms_out_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> lm_input_idx       = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx     = { 0 };
            static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx     = { 0 };
            static constexpr std::array<std::size_t, nodes> lm_w1_idx          = { 0 };
            static constexpr std::array<std::size_t, nodes> logit_idx          = { 0 };

            // GQA
            static constexpr std::size_t attn_weights_wkv_parts = 1;
            static constexpr std::size_t attn_weights_wq_parts  = 1;
            static constexpr std::size_t attn_weights_wo_parts  = 1;
            static constexpr std::size_t attn_out_KV_parts      = 1;
            static constexpr std::size_t attn_out_Q_parts       = 1;
            static constexpr std::size_t attn_cache_KV_parts    = 1;
            static constexpr std::size_t attn_out_QKT_parts     = 8; // number of heads
            static constexpr std::size_t attn_out_QKTV_parts    = 1;
            static constexpr std::size_t attn_out_wo_parts      = 1;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id = { 0 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id   = { 0 };
            static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id   = { 0 };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id           = { 0 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id             = { 0 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id       = { 0 };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id = {
                0, 0, 0, 0, 0, 0, 0, 0
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id = { 0 };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id     = { 0 };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0 };

            // 8 Q heads x 3 cores. Heads 0-3 -> KV head 0, heads 4-7 -> KV head 1.
            static constexpr std::array<std::size_t, 24> gqa_head_id_for_core = {
                0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7
            };
            static constexpr std::array<std::size_t, 24> gqa_next_head_id_for_core = gqa_head_id_for_core;
            static constexpr std::array<std::size_t, 24> gqa_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
            };
            static constexpr std::array<std::size_t, 24> gqa_next_kv_head_id_for_core = gqa_kv_head_id_for_core;

            static constexpr std::size_t heads_per_node      = 8;
            static constexpr std::size_t kv_heads_per_node   = 2;
            static constexpr std::size_t cores_per_head      = 3;
            static constexpr std::size_t cores_per_head_next = 3;

            struct node_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size;
                static constexpr std::size_t sz_x_col_N        = vector_dim;
                static constexpr std::size_t sz_w1_col_tile    = inner_dim;
                static constexpr std::size_t sz_w2_col_tile    = inner_dim;
                static constexpr std::size_t sz_w3_col_tile    = vector_dim;
                static constexpr std::size_t sz_o1_col_tile    = inner_dim;
                static constexpr std::size_t sz_lm_w1_col_tile = vocab_size;

                static constexpr std::size_t sz_wkv_col_tile = DK * num_kv_heads; // both KV heads
                static constexpr std::size_t sz_wq_col_tile  = DK * num_heads;    // all Q heads
                static constexpr std::size_t sz_wo_row_tile  = DK * num_heads;
                static constexpr std::size_t sz_wo_col_tile  = vector_dim;

                static constexpr std::size_t sz_cache_k_row_tile      = DK * num_kv_heads;
                static constexpr std::size_t sz_cache_k_col_tile      = input_size;
                static constexpr std::size_t sz_cache_k_capacity_tile = 2048;
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size;
                static constexpr std::size_t sz_w1_col_tile    = inner_dim;
                static constexpr std::size_t sz_w2_col_tile    = inner_dim;
                static constexpr std::size_t sz_w3_col_tile    = vector_dim / 2;
                static constexpr std::size_t sz_o1_col_tile    = inner_dim;
                static constexpr std::size_t sz_lm_w1_col_tile = vocab_size;

                static constexpr std::size_t sz_wkv_col_tile = DK; // one head per tile
                static constexpr std::size_t sz_wq_col_tile  = DK;
                static constexpr std::size_t sz_wo_row_tile  = DK;
                static constexpr std::size_t sz_wo_col_tile  = vector_dim;

                static constexpr std::size_t sz_cache_k_row_tile = DK;
                static constexpr std::size_t sz_cache_k_col_tile = input_size;
            };
        };

        // ------------------------------------------- 4 nodes, CORES/4 cores per node
        // Used for i_xeon_96c (24 cores/node) and amd_epyc_128c (32 cores/node).
        template <std::size_t CORES>
        struct four_node
        {
            static constexpr std::size_t cores_per_node = CORES / 4;

            static constexpr std::size_t nodes                = 4;
            static constexpr std::size_t input_x_parts        = 2;
            static constexpr std::size_t lm_input_parts       = 1;
            static constexpr std::size_t ffn_weights_w1_parts = 2;
            static constexpr std::size_t ffn_weights_w2_parts = 2;
            static constexpr std::size_t ffn_weights_w3_parts = 2;
            static constexpr std::size_t ffn_out_xw1_parts    = 4;
            static constexpr std::size_t ffn_out_xw2_parts    = 4;
            static constexpr std::size_t ffn_out_o1_out_parts = 2;
            static constexpr std::size_t ffn_out_w3_out_parts = 4;
            static constexpr std::size_t lm_w1_parts          = 2;
            static constexpr std::size_t logit_parts          = 2;

            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id               = { 0, 1 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id             = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id       = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id       = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id     = { 0, 1 };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts> ffn_out_w3_out_node_id = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id                   = { 0, 2 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id                   = { 0, 2 };

            static constexpr std::array<std::size_t, nodes> input_x_idx        = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> input_rms_out_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> lm_input_idx       = { 1, 1, 1, 1 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx    = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx    = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx     = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx     = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> lm_w1_idx          = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> logit_idx          = { 0, 0, 1, 1 };

            // GQA — K/V weights and cache split by KV head (node pair), Q split by head group.
            static constexpr std::size_t attn_weights_wkv_parts = 2;
            static constexpr std::size_t attn_weights_wq_parts  = 2;
            static constexpr std::size_t attn_weights_wo_parts  = 2;
            static constexpr std::size_t attn_out_KV_parts      = 4;
            static constexpr std::size_t attn_out_Q_parts       = 4;
            static constexpr std::size_t attn_cache_KV_parts    = 2;
            static constexpr std::size_t attn_out_QKT_parts     = 16; // heads * 2 (x halves)
            static constexpr std::size_t attn_out_QKTV_parts    = 2;  // x halves
            static constexpr std::size_t attn_out_wo_parts      = 4;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts> attn_weights_wkv_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id   = { 0, 2 };
            static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id   = { 0, 2 };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id   = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id     = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id = {
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id = { 0, 1 };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id     = { 0, 1, 2, 3 };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0, 1, 2, 3 };

            static constexpr std::size_t heads_per_node      = 4; // num_heads / 2
            static constexpr std::size_t kv_heads_per_node   = 1; // num_kv_heads / 2
            static constexpr std::size_t cores_per_head      = cores_per_node / heads_per_node; // 6 | 8
            static constexpr std::size_t cores_per_head_next = CORES / num_heads;               // 12 | 16

            // Prefill: node n works on Q heads (n/2)*4 .. +3, cores_per_head cores each.
            static constexpr auto make_head_map()
            {
                std::array<std::size_t, CORES> a{};
                for (std::size_t t = 0; t < CORES; ++t)
                {
                    const std::size_t node = t / cores_per_node;
                    a[t] = (node / 2) * heads_per_node + (t % cores_per_node) / cores_per_head;
                }
                return a;
            }
            // Prefill: the KV head is fixed per node pair.
            static constexpr auto make_kv_map()
            {
                std::array<std::size_t, CORES> a{};
                for (std::size_t t = 0; t < CORES; ++t) { a[t] = (t / cores_per_node) / 2; }
                return a;
            }
            // Decode: all cores on one row; head h owns cores h*cph_next .. +cph_next-1.
            static constexpr auto make_next_head_map()
            {
                std::array<std::size_t, CORES> a{};
                for (std::size_t t = 0; t < CORES; ++t) { a[t] = t / cores_per_head_next; }
                return a;
            }
            // Decode: heads 0-3 -> KV head 0 (first half of cores), 4-7 -> KV head 1.
            static constexpr auto make_next_kv_map()
            {
                std::array<std::size_t, CORES> a{};
                for (std::size_t t = 0; t < CORES; ++t)
                {
                    a[t] = (t / cores_per_head_next) / (num_heads / num_kv_heads);
                }
                return a;
            }

            static constexpr std::array<std::size_t, CORES> gqa_head_id_for_core         = make_head_map();
            static constexpr std::array<std::size_t, CORES> gqa_kv_head_id_for_core      = make_kv_map();
            static constexpr std::array<std::size_t, CORES> gqa_next_head_id_for_core    = make_next_head_map();
            static constexpr std::array<std::size_t, CORES> gqa_next_kv_head_id_for_core = make_next_kv_map();

            struct node_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 64; // set by KAI_BUFFER_IN_SZ
                static constexpr std::size_t sz_x_col_N        = vector_dim;
                static constexpr std::size_t sz_w1_col_tile    = inner_dim / 2;
                static constexpr std::size_t sz_w2_col_tile    = inner_dim / 2;
                static constexpr std::size_t sz_w3_col_tile    = vector_dim / 2;
                static constexpr std::size_t sz_o1_col_tile    = inner_dim;
                static constexpr std::size_t sz_lm_w1_col_tile = vocab_size / 2;

                static constexpr std::size_t sz_wkv_col_tile = DK * kv_heads_per_node; // one KV head
                static constexpr std::size_t sz_wq_col_tile  = DK * heads_per_node;    // 4 Q heads
                static constexpr std::size_t sz_wo_row_tile  = DK * num_heads;         // full Q width
                static constexpr std::size_t sz_wo_col_tile  = vector_dim / 2;

                static constexpr std::size_t sz_cache_k_row_tile      = DK * kv_heads_per_node;
                static constexpr std::size_t sz_cache_k_col_tile      = 256;  // set by env
                static constexpr std::size_t sz_cache_k_capacity_tile = 2048; // set by env
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_w1_col_tile    = 64;
                static constexpr std::size_t sz_w2_col_tile    = 64;
                static constexpr std::size_t sz_w3_col_tile    = 32;
                static constexpr std::size_t sz_o1_col_tile    = inner_dim; // row major, no tiling
                static constexpr std::size_t sz_lm_w1_col_tile = 64;

                static constexpr std::size_t sz_wkv_col_tile = DK; // one head per tile
                static constexpr std::size_t sz_wq_col_tile  = DK;
                static constexpr std::size_t sz_wo_row_tile  = DK;
                static constexpr std::size_t sz_wo_col_tile  = 128;

                static constexpr std::size_t sz_cache_k_row_tile = DK;
                static constexpr std::size_t sz_cache_k_col_tile = 64;
            };

            // ---- consistency checks ----
            static_assert(CORES % 4 == 0);
            static_assert(cores_per_head * heads_per_node == cores_per_node);
            static_assert(cores_per_head_next * num_heads == CORES);
            static_assert(node_tiling::sz_w1_col_tile % core_tiling::sz_w1_col_tile == 0);
            static_assert(node_tiling::sz_w3_col_tile % core_tiling::sz_w3_col_tile == 0);
            static_assert(node_tiling::sz_lm_w1_col_tile % core_tiling::sz_lm_w1_col_tile == 0);
            static_assert(node_tiling::sz_wo_col_tile % core_tiling::sz_wo_col_tile == 0);
            static_assert(node_tiling::sz_wq_col_tile % core_tiling::sz_wq_col_tile == 0);
            static_assert(node_tiling::sz_cache_k_row_tile % core_tiling::sz_cache_k_row_tile == 0);
        };

        using i_xeon_96c    = four_node<96>;
        using amd_epyc_128c = four_node<128>;
    };

    // Sliding layers (default; what KAI_MODEL selects).
    struct model_gemma4_e4b_it : gemma4_e4b_layout<256>
    {
    };

    // Full-attention layers. Only active while those layers are being constructed.
    struct model_gemma4_e4b_it_full : gemma4_e4b_layout<512>
    {
    };

} // namespace optimizer