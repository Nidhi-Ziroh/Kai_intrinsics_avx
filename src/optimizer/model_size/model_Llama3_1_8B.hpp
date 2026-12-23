#pragma once
// #include "optimizer/model_size/model_size.hpp"
#include <array>
#include <cstddef>
namespace optimizer {
    struct model_Llama3_1_8B
    {
        static constexpr std::size_t input_size = 128;
        static constexpr std::size_t vector_dim = 4096;
        static constexpr std::size_t inner_dim  = 14336;
        static constexpr std::size_t vocab_size = 128256;
        // static constexpr std::size_t batch_size = 64;

        struct i_xeon_24c
        {
            static constexpr std::size_t nodes                                        = 1;
            static constexpr std::size_t input_x_parts                                = 1;
            static constexpr std::size_t lm_input_parts                               = 1;
            static constexpr std::size_t ffn_weights_w1_parts                         = 1;
            static constexpr std::size_t ffn_weights_w2_parts                         = 1;
            static constexpr std::size_t ffn_weights_w3_parts                         = 1;
            static constexpr std::size_t ffn_out_xw1_parts                            = 1;
            static constexpr std::size_t ffn_out_xw2_parts                            = 1;
            static constexpr std::size_t ffn_out_o1_out_parts                         = 1;
            static constexpr std::size_t ffn_out_w3_out_parts                         = 1;
            static constexpr std::size_t lm_w1_parts                                  = 1;
            static constexpr std::size_t logit_parts                                  = 1;
            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id   = { 0 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id{
                0
            };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id{
                0
            };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id{
                0
            };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id = {
                0
            };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts>
                ffn_out_w3_out_node_id                                          = { 0 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id = { 0 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id = { 0 };

            static constexpr std::array<std::size_t, nodes> input_x_idx       = { 0 };
            static constexpr std::array<std::size_t, nodes> input_rms_out_idx = { 0 };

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
            static constexpr std::size_t attn_out_QKT_parts     = 32; // Number of heads
            static constexpr std::size_t attn_out_QKTV_parts    = 1;
            static constexpr std::size_t attn_out_wo_parts      = 1;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts>
                attn_weights_wkv_node_id{ 0 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id{ 0 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id{ 0 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id{ 0 };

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
                0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11
            };
            static constexpr std::array<std::size_t, 24> gqa_next_head_id_for_core = {
                0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11
            };

            static constexpr std::array<std::size_t, 24> gqa_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
            };

            static constexpr std::array<std::size_t, 24> gqa_next_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
            };

            static constexpr std::size_t heads_per_node      = 32;
            static constexpr std::size_t kv_heads_per_node   = 8;
            static constexpr std::size_t cores_per_head      = 3;
            static constexpr std::size_t cores_per_head_next = 3;

            struct node_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 128;
                static constexpr std::size_t sz_w1_col_tile    = 14336;
                static constexpr std::size_t sz_w2_col_tile    = 14336;
                static constexpr std::size_t sz_w3_col_tile    = 4096;
                static constexpr std::size_t sz_o1_col_tile    = 14336;
                static constexpr std::size_t sz_lm_w1_col_tile = 128256;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 1024; // 2 kv heads
                static constexpr std::size_t sz_wq_col_tile  = 4096; // 12 heads
                static constexpr std::size_t sz_wo_row_tile  = 4096;
                static constexpr std::size_t sz_wo_col_tile  = 4096;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 1024; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile = 128;  // Input size
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size;
                static constexpr std::size_t sz_w1_col_tile    = 14336;
                static constexpr std::size_t sz_w2_col_tile    = 14336;
                static constexpr std::size_t sz_w3_col_tile    = 4096;
                static constexpr std::size_t sz_o1_col_tile    = 14336;
                static constexpr std::size_t sz_lm_w1_col_tile = 128256;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 128; // dk
                static constexpr std::size_t sz_wq_col_tile  = 128; // dk
                static constexpr std::size_t sz_wo_row_tile  = 128;
                static constexpr std::size_t sz_wo_col_tile  = 4096;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile =
                    128; // 256; // KV cache Buffer preallocation
            };
        };

        // 72-core | 1 socket | 1 NUMA node: every tensor lives in a single
        // partition (same layout as i_xeon_24c); GQA per-core maps cover 72
        // cores with the real 8B geometry (32 Q heads, 8 KV heads, dk=128).
        struct i_xeon_72c
        {
            static constexpr std::size_t nodes                                        = 1;
            static constexpr std::size_t input_x_parts                                = 1;
            static constexpr std::size_t lm_input_parts                               = 1;
            static constexpr std::size_t ffn_weights_w1_parts                         = 1;
            static constexpr std::size_t ffn_weights_w2_parts                         = 1;
            static constexpr std::size_t ffn_weights_w3_parts                         = 1;
            static constexpr std::size_t ffn_out_xw1_parts                            = 1;
            static constexpr std::size_t ffn_out_xw2_parts                            = 1;
            static constexpr std::size_t ffn_out_o1_out_parts                         = 1;
            static constexpr std::size_t ffn_out_w3_out_parts                         = 1;
            static constexpr std::size_t lm_w1_parts                                  = 1;
            static constexpr std::size_t logit_parts                                  = 1;
            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id   = { 0 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id{
                0
            };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id{
                0
            };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id{
                0
            };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id = {
                0
            };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts>
                ffn_out_w3_out_node_id                                          = { 0 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id = { 0 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id = { 0 };

            static constexpr std::array<std::size_t, nodes> input_x_idx       = { 0 };
            static constexpr std::array<std::size_t, nodes> input_rms_out_idx = { 0 };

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
            static constexpr std::size_t attn_out_QKT_parts     = 32; // Number of heads
            static constexpr std::size_t attn_out_QKTV_parts    = 1;
            static constexpr std::size_t attn_out_wo_parts      = 1;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts>
                attn_weights_wkv_node_id{ 0 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id{ 0 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id{ 0 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id{
                0
            };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id{ 0 };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0 };

            // 2 cores per Q head: head h on cores 2h, 2h+1 (64 active cores,
            // 8 idle = 1000).
            static constexpr std::array<std::size_t, 72> gqa_head_id_for_core = {
                0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,
                6,    6,    7,    7,    8,    8,    9,    9,    10,   10,   11,   11,
                12,   12,   13,   13,   14,   14,   15,   15,   16,   16,   17,   17,
                18,   18,   19,   19,   20,   20,   21,   21,   22,   22,   23,   23,
                24,   24,   25,   25,   26,   26,   27,   27,   28,   28,   29,   29,
                30,   30,   31,   31,   1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 72> gqa_next_head_id_for_core = {
                0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,
                6,    6,    7,    7,    8,    8,    9,    9,    10,   10,   11,   11,
                12,   12,   13,   13,   14,   14,   15,   15,   16,   16,   17,   17,
                18,   18,   19,   19,   20,   20,   21,   21,   22,   22,   23,   23,
                24,   24,   25,   25,   26,   26,   27,   27,   28,   28,   29,   29,
                30,   30,   31,   31,   1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };

            // kv head = q head / 4 (32 Q heads : 8 KV heads), so 8 cores per
            // KV head.
            static constexpr std::array<std::size_t, 72> gqa_kv_head_id_for_core = {
                0,    0,    0,    0,    0,    0,    0,    0,    1,    1,    1,    1,
                1,    1,    1,    1,    2,    2,    2,    2,    2,    2,    2,    2,
                3,    3,    3,    3,    3,    3,    3,    3,    4,    4,    4,    4,
                4,    4,    4,    4,    5,    5,    5,    5,    5,    5,    5,    5,
                6,    6,    6,    6,    6,    6,    6,    6,    7,    7,    7,    7,
                7,    7,    7,    7,    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };

            static constexpr std::array<std::size_t, 72> gqa_next_kv_head_id_for_core = {
                0,    0,    0,    0,    0,    0,    0,    0,    1,    1,    1,    1,
                1,    1,    1,    1,    2,    2,    2,    2,    2,    2,    2,    2,
                3,    3,    3,    3,    3,    3,    3,    3,    4,    4,    4,    4,
                4,    4,    4,    4,    5,    5,    5,    5,    5,    5,    5,    5,
                6,    6,    6,    6,    6,    6,    6,    6,    7,    7,    7,    7,
                7,    7,    7,    7,    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };

            static constexpr std::size_t heads_per_node      = 32;
            static constexpr std::size_t kv_heads_per_node   = 8;
            static constexpr std::size_t cores_per_head      = 2;
            static constexpr std::size_t cores_per_head_next = 2;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 128;
                static constexpr std::size_t sz_x_col_N        = 4096;
                static constexpr std::size_t sz_w1_col_tile    = 14336;
                static constexpr std::size_t sz_w2_col_tile    = 14336;
                static constexpr std::size_t sz_w3_col_tile    = 4096;
                static constexpr std::size_t sz_o1_col_tile    = 14336;
                static constexpr std::size_t sz_lm_w1_col_tile = 128256;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 1024; // 8 kv heads * dk
                static constexpr std::size_t sz_wq_col_tile  = 4096; // 32 heads * dk
                static constexpr std::size_t sz_wo_row_tile  = 4096;
                static constexpr std::size_t sz_wo_col_tile  = 4096;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 1024; // dk*kv heads per node
                static constexpr std::size_t sz_cache_k_col_tile = 128;  // Input size
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation
            };

            struct core_tiling
            {
                // Per-core tile granularities: same as i_xeon_96c (they shape
                // weight tiles and per-core scratch, independent of the
                // node/socket partitioning).
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_w1_col_tile    = 7168 / 28;
                static constexpr std::size_t sz_w2_col_tile    = 7168 / 28;
                static constexpr std::size_t sz_w3_col_tile    = 128;
                static constexpr std::size_t sz_o1_col_tile    = 14336;
                static constexpr std::size_t sz_lm_w1_col_tile = 128;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 128; // dk
                static constexpr std::size_t sz_wq_col_tile  = 128; // dk
                static constexpr std::size_t sz_wo_row_tile  = 128;
                static constexpr std::size_t sz_wo_col_tile  = 4096;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // dk
                static constexpr std::size_t sz_cache_k_col_tile = 128;
            };
        };

        struct i_xeon_96c
        {
            static constexpr std::size_t nodes                                        = 4;
            static constexpr std::size_t input_x_parts                                = 2;
            static constexpr std::size_t lm_input_parts                               = 1;
            static constexpr std::size_t ffn_weights_w1_parts                         = 2;
            static constexpr std::size_t ffn_weights_w2_parts                         = 2;
            static constexpr std::size_t ffn_weights_w3_parts                         = 2;
            static constexpr std::size_t ffn_out_xw1_parts                            = 4;
            static constexpr std::size_t ffn_out_xw2_parts                            = 4;
            static constexpr std::size_t ffn_out_o1_out_parts                         = 2;
            static constexpr std::size_t ffn_out_w3_out_parts                         = 4;
            static constexpr std::size_t lm_w1_parts                                  = 2;
            static constexpr std::size_t logit_parts                                  = 2;
            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id   = { 0, 1 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w1_node_id{
                0,
                2
            };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w2_node_id{
                0,
                2
            };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts> ffn_weights_w3_node_id{
                0,
                2
            };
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
                1,
            };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts>
                ffn_out_w3_out_node_id = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id{ 0, 2 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id{ 0, 2 };

            static constexpr std::array<std::size_t, nodes> input_x_idx       = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> input_rms_out_idx = { 0, 0, 1, 1 };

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

            // Attention
            static constexpr std::size_t attn_weights_wkv_parts = 2;
            static constexpr std::size_t attn_weights_wq_parts  = 2;
            static constexpr std::size_t attn_weights_wo_parts  = 2;
            static constexpr std::size_t attn_out_KV_parts      = 4;
            static constexpr std::size_t attn_out_Q_parts       = 4;
            static constexpr std::size_t attn_cache_KV_parts    = 4;
            static constexpr std::size_t attn_out_QKT_parts     = 64; // Number of heads * 2
            static constexpr std::size_t attn_out_QKTV_parts    = 2;  // Based on x partitions
            static constexpr std::size_t attn_out_wo_parts      = 4;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts>
                attn_weights_wkv_node_id{ 0, 2 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts> attn_weights_wq_node_id{
                0,
                2
            };
            static constexpr std::array<std::size_t, attn_weights_wo_parts> attn_weights_wo_node_id{
                0,
                2
            };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id{ 0,
                                                                                             1,
                                                                                             2,
                                                                                             3 };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id{ 0,
                                                                                           1,
                                                                                           2,
                                                                                           3 };
            static constexpr std::array<std::size_t, attn_cache_KV_parts>
                attn_cache_KV_node_id{ 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id{
                0,
                1
            };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id{ 0,
                                                                                             1,
                                                                                             2,
                                                                                             3 };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0, 1, 2, 3 };

            // 10000 for when there is no head to work on that
            static constexpr std::array<std::size_t, 96> gqa_head_id_for_core = {
                0,  1,  2,  3,  4,     5,     6,     7,     8,     9,     10,    11,
                12, 13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                0,  1,  2,  3,  4,     5,     6,     7,     8,     9,     10,    11,
                12, 13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                16, 17, 18, 19, 20,    21,    22,    23,    24,    25,    26,    27,
                28, 29, 30, 31, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                16, 17, 18, 19, 20,    21,    22,    23,    24,    25,    26,    27,
                28, 29, 30, 31, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_head_id_for_core = {
                0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
                6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 11, 11, 11, 12, 12, 12, 13,
                13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19, 19, 19,
                20, 20, 20, 21, 21, 21, 22, 22, 22, 23, 23, 23, 24, 24, 24, 25, 25, 25, 26, 26,
                26, 27, 27, 27, 28, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31
            };
            static constexpr std::array<std::size_t, 96> gqa_kv_head_id_for_core = {
                0, 0, 0, 0, 1,     1,     1,     1,     2,     2,     2,     2,
                3, 3, 3, 3, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                0, 0, 0, 0, 1,     1,     1,     1,     2,     2,     2,     2,
                3, 3, 3, 3, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                4, 4, 4, 4, 5,     5,     5,     5,     6,     6,     6,     6,
                7, 7, 7, 7, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                4, 4, 4, 4, 5,     5,     5,     5,     6,     6,     6,     6,
                7, 7, 7, 7, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
                4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
                6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7
            };

            static constexpr std::size_t heads_per_node      = 16; // num_attn_heads / 2
            static constexpr std::size_t kv_heads_per_node   = 4;  // num_kv_heads / 2
            static constexpr std::size_t cores_per_head      = 1;  //
            static constexpr std::size_t cores_per_head_next = 3;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M = 64;
                static constexpr std::size_t sz_x_col_N = 4096;
                // static constexpr std::size_t sz_lm_rows        = batch_size / 2;
                static constexpr std::size_t sz_w1_col_tile    = 14336 / 2;
                static constexpr std::size_t sz_w2_col_tile    = 14336 / 2;
                static constexpr std::size_t sz_w3_col_tile    = 4096 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 14336;
                static constexpr std::size_t sz_lm_w1_col_tile = 128256 / 2;

                // Attention
                // Q,K,V caclc
                static constexpr std::size_t sz_wkv_col_tile =
                    512; // K per socket; dk*kv_heads_per_socket
                static constexpr std::size_t sz_wq_col_tile = 2048; // Q per socket 128 * 6 heads

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 256; // dk*kv heads per node
                static constexpr std::size_t sz_cache_k_col_tile = 128; // Input size- 1024
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation

                static constexpr std::size_t sz_wo_row_tile = 4096;
                static constexpr std::size_t sz_wo_col_tile = 2048;
            };
            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_w1_col_tile    = 7168 / 28; // 14336 / 2;
                static constexpr std::size_t sz_w2_col_tile    = 7168 / 28; // 14336 / 2;
                static constexpr std::size_t sz_w3_col_tile    = 128;       // 4096 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 14336;
                static constexpr std::size_t sz_lm_w1_col_tile = 128;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 128;
                static constexpr std::size_t sz_wq_col_tile  = 128;
                static constexpr std::size_t sz_wo_row_tile  = 128;
                static constexpr std::size_t sz_wo_col_tile  = 128;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // dk
                static constexpr std::size_t sz_cache_k_col_tile = 64;  // 256;whichever is greater
            };
        };
    };
} // namespace optimizer
