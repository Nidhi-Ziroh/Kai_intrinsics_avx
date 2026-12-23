#pragma once
#include <array>
#include <cstddef>

namespace optimizer {
    struct model_vit_large_patch16_224
    {
        static constexpr std::size_t input_size = 256; // padded seq_len
        static constexpr std::size_t vector_dim = 1024;
        static constexpr std::size_t inner_dim  = 4096;
        static constexpr std::size_t vocab_size = 1000;

        // ------------------------------------------------------------------ //
        //  Single-node  –  24-core Xeon
        // ------------------------------------------------------------------ //
        struct i_xeon_24c
        {
            static constexpr std::size_t nodes = 1;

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

            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id   = { 0 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts>
                ffn_weights_w1_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w2_parts>
                ffn_weights_w2_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w3_parts>
                ffn_weights_w3_node_id                                                      = { 0 };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id = {
                0
            };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts>
                ffn_out_w3_out_node_id                                          = { 0 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id = { 0 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id = { 0 };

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

            static constexpr std::size_t attn_weights_wkv_parts = 1;
            static constexpr std::size_t attn_weights_wq_parts  = 1;
            static constexpr std::size_t attn_weights_wo_parts  = 1;
            static constexpr std::size_t attn_out_KV_parts      = 1;
            static constexpr std::size_t attn_out_Q_parts       = 1;
            static constexpr std::size_t attn_cache_KV_parts    = 1;
            static constexpr std::size_t attn_out_QKT_parts     = 16;
            static constexpr std::size_t attn_out_QKTV_parts    = 1;
            static constexpr std::size_t attn_out_wo_parts      = 1;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts>
                attn_weights_wkv_node_id = { 0 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts>
                attn_weights_wq_node_id = { 0 };
            static constexpr std::array<std::size_t, attn_weights_wo_parts>
                attn_weights_wo_node_id                                                     = { 0 };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id = { 0 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id   = { 0 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id = {
                0
            };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id = {
                0
            };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id = { 0 };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0 };

            static constexpr std::array<std::size_t, 24> gqa_head_id_for_core = {
                0,  1,  2,  3,  4,     5,     6,     7,     8,     9,     10,    11,
                12, 13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 24> gqa_next_head_id_for_core = {
                0,  1,  2,  3,  4,     5,     6,     7,     8,     9,     10,    11,
                12, 13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 24> gqa_kv_head_id_for_core = {
                0,  1,  2,  3,  4,     5,     6,     7,     8,     9,     10,    11,
                12, 13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 24> gqa_next_kv_head_id_for_core = {
                0,  1,  2,  3,  4,     5,     6,     7,     8,     9,     10,    11,
                12, 13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };

            static constexpr std::size_t heads_per_node      = 16;
            static constexpr std::size_t kv_heads_per_node   = 16;
            static constexpr std::size_t cores_per_head      = 1;
            static constexpr std::size_t cores_per_head_next = 1;

            struct node_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size; // 256
                static constexpr std::size_t sz_x_col_N        = vector_dim; // 1024
                static constexpr std::size_t sz_w1_col_tile    = inner_dim;  // 4096
                static constexpr std::size_t sz_w2_col_tile    = inner_dim;  // 4096
                static constexpr std::size_t sz_w3_col_tile    = vector_dim; // 1024
                static constexpr std::size_t sz_o1_col_tile    = inner_dim;  // 4096
                static constexpr std::size_t sz_lm_w1_col_tile = vocab_size; // 100

                static constexpr std::size_t sz_wkv_col_tile = 2048; // 2*64*16
                static constexpr std::size_t sz_wq_col_tile  = 1024; // 64*12
                static constexpr std::size_t sz_wo_row_tile  = 1024;
                static constexpr std::size_t sz_wo_col_tile  = 1024;

                static constexpr std::size_t sz_cache_k_row_tile      = 1024; // 64*12
                static constexpr std::size_t sz_cache_k_col_tile      = 256;
                static constexpr std::size_t sz_cache_k_capacity_tile = 256;
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size; // 256
                static constexpr std::size_t sz_w1_col_tile    = inner_dim;
                static constexpr std::size_t sz_w2_col_tile    = inner_dim;
                static constexpr std::size_t sz_w3_col_tile    = vector_dim;
                static constexpr std::size_t sz_o1_col_tile    = inner_dim;
                static constexpr std::size_t sz_lm_w1_col_tile = vocab_size;

                static constexpr std::size_t sz_wkv_col_tile = 64;   // head_dim
                static constexpr std::size_t sz_wq_col_tile  = 64;   // head_dim
                static constexpr std::size_t sz_wo_row_tile  = 64;   // head_dim
                static constexpr std::size_t sz_wo_col_tile  = 1024; // vector_dim

                static constexpr std::size_t sz_cache_k_row_tile = 64; // head_dim
                static constexpr std::size_t sz_cache_k_col_tile = 256;
            };
        };

        // ------------------------------------------------------------------ //
        //  4-node  –  96-core Xeon cluster
        // ------------------------------------------------------------------ //
        struct i_xeon_96c
        {
            static constexpr std::size_t nodes = 4;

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

            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id   = { 0, 1 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts>
                ffn_weights_w1_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, ffn_weights_w2_parts>
                ffn_weights_w2_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, ffn_weights_w3_parts>
                ffn_weights_w3_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id   = { 0,
                                                                                                  1,
                                                                                                  2,
                                                                                                  3 };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id   = { 0,
                                                                                                  1,
                                                                                                  2,
                                                                                                  3 };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id = {
                0,
                1
            };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts>
                ffn_out_w3_out_node_id                                          = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id = { 0, 2 };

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

            // 12 heads across 4 nodes => 3 heads/node
            // input_x_parts=1 so no node duplication
            // node0=heads0-2, node1=heads3-5, node2=heads6-8, node3=heads9-11
            // cores_per_head = 24/3 = 8
            static constexpr std::size_t attn_weights_wkv_parts = 2;
            static constexpr std::size_t attn_weights_wq_parts  = 2;
            static constexpr std::size_t attn_weights_wo_parts  = 2;
            static constexpr std::size_t attn_out_KV_parts      = 4;
            static constexpr std::size_t attn_out_Q_parts       = 4;
            static constexpr std::size_t attn_cache_KV_parts    = 2;
            static constexpr std::size_t attn_out_QKT_parts     = 32;
            static constexpr std::size_t attn_out_QKTV_parts    = 2;
            static constexpr std::size_t attn_out_wo_parts      = 4;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts>
                attn_weights_wkv_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts>
                attn_weights_wq_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, attn_weights_wo_parts>
                attn_weights_wo_node_id = { 0, 2 };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id = { 0,
                                                                                                1,
                                                                                                2,
                                                                                                3 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id   = { 0,
                                                                                                1,
                                                                                                2,
                                                                                                3 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id = {
                0,
                2
            };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id = {
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id = {
                0,
                1
            };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id = { 0,
                                                                                                1,
                                                                                                2,
                                                                                                3 };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0, 1, 2, 3 };

            static constexpr std::array<std::size_t, 96> gqa_head_id_for_core = {
                0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
                6,  7,  7,  7,  0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,
                5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 11, 11, 11,
                12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 8,  8,  8,  9,  9,  9,  10, 10,
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15
            };
            static constexpr std::array<std::size_t, 96> gqa_next_head_id_for_core = {
                0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
                6,  7,  7,  7,  0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,
                5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 11, 11, 11,
                12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 8,  8,  8,  9,  9,  9,  10, 10,
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15
            };
            // MHA: kv_head == q_head
            static constexpr std::array<std::size_t, 96> gqa_kv_head_id_for_core = {
                0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
                6,  7,  7,  7,  0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,
                5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 11, 11, 11,
                12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 8,  8,  8,  9,  9,  9,  10, 10,
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15
            };
            static constexpr std::array<std::size_t, 96> gqa_next_kv_head_id_for_core = {
                0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
                6,  7,  7,  7,  0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,
                5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 11, 11, 11,
                12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 8,  8,  8,  9,  9,  9,  10, 10,
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15
            };

            static constexpr std::size_t heads_per_node      = 8; // 32/2
            static constexpr std::size_t kv_heads_per_node   = 8; // MHA: kv==q
            static constexpr std::size_t cores_per_head      = 3; // 24/8
            static constexpr std::size_t cores_per_head_next = 3;

            struct node_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 99;
                static constexpr std::size_t sz_x_col_N        = 1024;     // 1024
                static constexpr std::size_t sz_w1_col_tile    = 4096 / 2; // 2048
                static constexpr std::size_t sz_w2_col_tile    = 4096 / 2; // 2048
                static constexpr std::size_t sz_w3_col_tile    = 1024 / 2; // 512
                static constexpr std::size_t sz_o1_col_tile    = 4096;     // 4096
                static constexpr std::size_t sz_lm_w1_col_tile = 1024 / 2; // 50

                static constexpr std::size_t sz_wkv_col_tile = 512; // dk*kv_heads_per_socket
                static constexpr std::size_t sz_wq_col_tile  = 512;

                static constexpr std::size_t sz_cache_k_row_tile      = 512; // 64 * kv head split
                static constexpr std::size_t sz_cache_k_col_tile      = 256;
                static constexpr std::size_t sz_cache_k_capacity_tile = 256;

                static constexpr std::size_t sz_wo_row_tile = 1024; // full vector_dim
                static constexpr std::size_t sz_wo_col_tile = 512;
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 99;
                static constexpr std::size_t sz_w1_col_tile    = 4096 / 2;
                static constexpr std::size_t sz_w2_col_tile    = 4096 / 2;
                static constexpr std::size_t sz_w3_col_tile    = 1024 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 4096;
                static constexpr std::size_t sz_lm_w1_col_tile = 1024 / 2;

                static constexpr std::size_t sz_wkv_col_tile = 64;  // head_dim
                static constexpr std::size_t sz_wq_col_tile  = 64;  // head_dim
                static constexpr std::size_t sz_wo_row_tile  = 64;  // head_dim
                static constexpr std::size_t sz_wo_col_tile  = 512; // vector_dim/2

                static constexpr std::size_t sz_cache_k_row_tile = 64; // head_dim
                static constexpr std::size_t sz_cache_k_col_tile = 128;
            };
        };
    };
} // namespace optimizer