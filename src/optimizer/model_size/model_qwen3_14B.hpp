#pragma once
#include <array>
#include <cstddef>
namespace optimizer {
    struct model_qwen3_14B
    {
        static constexpr std::size_t input_size = 128;
        static constexpr std::size_t vector_dim = 5120;
        static constexpr std::size_t inner_dim  = 17408;
        static constexpr std::size_t vocab_size = 151936;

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
            static constexpr std::size_t attn_out_QKT_parts     = 16; // Number of heads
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

            static constexpr std::array<std::size_t, 24> gqa_head_id_for_core = {
                0,  1,  2,  3,     4,     5,     6,     7,     8,     9,     10,   11, 12,
                13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
                // 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15
            };
            static constexpr std::array<std::size_t, 24> gqa_next_head_id_for_core = {
                0,  1,  2,  3,     4,     5,     6,     7,     8,     9,     10,   11, 12,
                13, 14, 15, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
                // 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15
            };

            static constexpr std::array<std::size_t, 24> gqa_kv_head_id_for_core = {
                0, 0, 1, 1,     2,     2,     3,     3,     4,     4,     5,    5, 6,
                6, 7, 7, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
                // 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 4, 5, 6, 7, 0, 1, 2, 3
            };

            static constexpr std::array<std::size_t, 24> gqa_next_kv_head_id_for_core = {
                0, 0, 1, 1,     2,     2,     3,     3,     4,     4,     5,    5, 6,
                6, 7, 7, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
                // 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 4, 5, 6, 7, 0, 1, 2, 3
            };

            static constexpr std::size_t heads_per_node      = 16;
            static constexpr std::size_t kv_heads_per_node   = 8;
            static constexpr std::size_t cores_per_head      = 1;
            static constexpr std::size_t cores_per_head_next = 1;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 128;
                static constexpr std::size_t sz_x_col_N        = 1024;
                static constexpr std::size_t sz_w1_col_tile    = 3072;
                static constexpr std::size_t sz_w2_col_tile    = 3072;
                static constexpr std::size_t sz_w3_col_tile    = 1024;
                static constexpr std::size_t sz_o1_col_tile    = 3072;
                static constexpr std::size_t sz_lm_w1_col_tile = 151936;
                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 1024; // 8 kv heads
                static constexpr std::size_t sz_wq_col_tile  = 2048; // 16 heads
                static constexpr std::size_t sz_wo_row_tile  = 2048;
                static constexpr std::size_t sz_wo_col_tile  = 2048;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 1024; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile = 128;  // Input size
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size;
                static constexpr std::size_t sz_w1_col_tile    = 6144;
                static constexpr std::size_t sz_w2_col_tile    = 6144;
                static constexpr std::size_t sz_w3_col_tile    = 5120;
                static constexpr std::size_t sz_o1_col_tile    = 6144;
                static constexpr std::size_t sz_lm_w1_col_tile = 151936;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 128; // dk
                static constexpr std::size_t sz_wq_col_tile  = 128; // dk
                static constexpr std::size_t sz_wo_row_tile  = 128;
                static constexpr std::size_t sz_wo_col_tile  = 2048;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // 128; // dk
                static constexpr std::size_t sz_cache_k_col_tile =
                    128; // 256; // KV cache Buffer preallocation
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
            static constexpr std::size_t attn_cache_KV_parts    = 2;
            static constexpr std::size_t attn_out_QKT_parts     = 80; // Number of heads * 2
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
            static constexpr std::array<std::size_t, attn_cache_KV_parts> attn_cache_KV_node_id{
                0,
                2
            };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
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
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0, 0, 1, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0, 1, 2, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0, 1, 2, 3 };

            // 10000 for when there is no head to work on that
            static constexpr std::array<std::size_t, 96> gqa_head_id_for_core = {
                0,  1,  2,  3,  4,  5,  6,  7,  8,     9,     10,    11,
                12, 13, 14, 15, 16, 17, 18, 19, 10000, 10000, 10000, 10000,
                0,  1,  2,  3,  4,  5,  6,  7,  8,     9,     10,    11,
                12, 13, 14, 15, 16, 17, 18, 19, 10000, 10000, 10000, 10000,
                20, 21, 22, 23, 24, 25, 26, 27, 28,    29,    30,    31,
                32, 33, 34, 35, 36, 37, 38, 39, 10000, 10000, 10000, 10000,
                20, 21, 22, 23, 24, 25, 26, 27, 28,    29,    30,    31,
                32, 33, 34, 35, 36, 37, 38, 39, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_head_id_for_core = {
                0,  0,  1,  1,  2,     2,     3,     3,     4,     4,     5,     5,
                6,  6,  7,  7,  8,     8,     9,     9,     10,    10,    11,    11,
                12, 12, 13, 13, 14,    14,    15,    15,    16,    16,    17,    17,
                18, 18, 19, 19, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                20, 20, 21, 21, 22,    22,    23,    23,    24,    24,    25,    25,
                26, 26, 27, 27, 28,    28,    29,    29,    30,    30,    31,    31,
                32, 32, 33, 33, 34,    34,    35,    35,    36,    36,    37,    37,
                38, 38, 39, 39, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000

            };
            static constexpr std::array<std::size_t, 96> gqa_kv_head_id_for_core = {
                0, 0, 0, 0, 0,     1,     1,     1,     1, 1, 2, 2, 2,     2,     2,     3,
                3, 3, 3, 3, 10000, 10000, 10000, 10000, 0, 0, 0, 0, 0,     1,     1,     1,
                1, 1, 2, 2, 2,     2,     2,     3,     3, 3, 3, 3, 10000, 10000, 10000, 10000,
                4, 4, 4, 4, 4,     5,     5,     5,     5, 5, 6, 6, 6,     6,     6,     7,
                7, 7, 7, 7, 10000, 10000, 10000, 10000, 4, 4, 4, 4, 4,     5,     5,     5,
                5, 5, 6, 6, 6,     6,     6,     7,     7, 7, 7, 7, 10000, 10000, 10000, 10000

            };
            static constexpr std::array<std::size_t, 96> gqa_next_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0,     0,     1,     1,     1,     1,     1,     1,
                1, 1, 1, 1, 2, 2, 2, 2, 2,     2,     2,     2,     2,     2,     3,     3,
                3, 3, 3, 3, 3, 3, 3, 3, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                4, 4, 4, 4, 4, 4, 4, 4, 4,     4,     5,     5,     5,     5,     5,     5,
                5, 5, 5, 5, 6, 6, 6, 6, 6,     6,     6,     6,     6,     6,     7,     7,
                7, 7, 7, 7, 7, 7, 7, 7, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };

            static constexpr std::size_t heads_per_node      = 20; // num_attn_heads / 2
            static constexpr std::size_t kv_heads_per_node   = 4;  // num_kv_heads / 2
            static constexpr std::size_t cores_per_head      = 1;
            static constexpr std::size_t cores_per_head_next = 2;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_x_col_N        = 5120;
                static constexpr std::size_t sz_w1_col_tile    = 17408 / 2;
                static constexpr std::size_t sz_w2_col_tile    = 17408 / 2;
                static constexpr std::size_t sz_w3_col_tile    = 5120 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 17408;
                static constexpr std::size_t sz_lm_w1_col_tile = 151936 / 2;

                // Attention
                // Q,K,V caclc
                static constexpr std::size_t sz_wkv_col_tile =
                    512; // K per socket; dk*kv_heads_per_socket
                static constexpr std::size_t sz_wq_col_tile = 2560; // Q per socket 128 * 6 heads

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 512; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile = 128; // Input size- 1024
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation

                static constexpr std::size_t sz_wo_row_tile = 5120; // vector dim
                static constexpr std::size_t sz_wo_col_tile = 2560; // vector dim/2
            };
            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_w1_col_tile    = 256; // 24;
                static constexpr std::size_t sz_w2_col_tile    = 256; // 24;
                static constexpr std::size_t sz_w3_col_tile    = 128; // / 32;
                static constexpr std::size_t sz_o1_col_tile    = 17408;
                static constexpr std::size_t sz_lm_w1_col_tile = 64;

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
