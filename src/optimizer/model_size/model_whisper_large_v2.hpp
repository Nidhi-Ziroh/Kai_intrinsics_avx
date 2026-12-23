#pragma once

#include <array>
#include <cstddef>
namespace optimizer {
    struct model_whisper_large_v2
    {
        static constexpr std::size_t input_size = 1536;
        static constexpr std::size_t vector_dim = 1280;
        static constexpr std::size_t inner_dim  = 5120;
        static constexpr std::size_t vocab_size = 51865;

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
            static constexpr std::size_t attn_out_QKT_parts     = 20; // Number of heads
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
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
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
                0,  1,  2,  3,  4,  5,  6,  7,  8,     9,     10,    11,
                12, 13, 14, 15, 16, 17, 18, 19, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 24> gqa_next_head_id_for_core = {
                0,  1,  2,  3,  4,  5,  6,  7,  8,     9,     10,    11,
                12, 13, 14, 15, 16, 17, 18, 19, 10000, 10000, 10000, 10000
            };

            static constexpr std::array<std::size_t, 24> gqa_kv_head_id_for_core = {
                0,  1,  2,  3,  4,  5,  6,  7,  8,     9,     10,    11,
                12, 13, 14, 15, 16, 17, 18, 19, 10000, 10000, 10000, 10000
            };

            static constexpr std::array<std::size_t, 24> gqa_next_kv_head_id_for_core = {
                0,  1,  2,  3,  4,  5,  6,  7,  8,     9,     10,    11,
                12, 13, 14, 15, 16, 17, 18, 19, 10000, 10000, 10000, 10000
            };

            static constexpr std::size_t heads_per_node      = 20;
            static constexpr std::size_t kv_heads_per_node   = 20;
            static constexpr std::size_t cores_per_head      = 1;
            static constexpr std::size_t cores_per_head_next = 1;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M     = 1536; // same as of rows of X (input)
                static constexpr std::size_t sz_x_col_N     = 1280; // vector dim
                static constexpr std::size_t sz_w1_col_tile = 5120; // hidden dim
                static constexpr std::size_t sz_w2_col_tile = 5120; // Random value for feasibility
                static constexpr std::size_t sz_w3_col_tile = 1280;
                static constexpr std::size_t sz_o1_col_tile = 5120; // hidden dim
                static constexpr std::size_t sz_lm_w1_col_tile = 51865;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 1280; // col of weight of k and v
                static constexpr std::size_t sz_wq_col_tile  = 1280; // col of weight of q
                static constexpr std::size_t sz_wo_row_tile  = 1280;
                static constexpr std::size_t sz_wo_col_tile  = 1280;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 1280; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile = 1536; // Input size
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M =
                    1536; // make sz_cache_k_col_tile same , subtiling per core wise on a node
                static constexpr std::size_t sz_w1_col_tile    = 5120; // hidden dim
                static constexpr std::size_t sz_w2_col_tile    = 5120; // hidden dim
                static constexpr std::size_t sz_w3_col_tile    = 1280 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 5120; // hidden dim
                static constexpr std::size_t sz_lm_w1_col_tile = 51865;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 64; // dk
                static constexpr std::size_t sz_wq_col_tile  = 64; // dk
                static constexpr std::size_t sz_wo_row_tile  = 64;
                static constexpr std::size_t sz_wo_col_tile  = 1280;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 64; // dk
                static constexpr std::size_t sz_cache_k_col_tile =
                    1536; // this should be same as of sz_x_row_M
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
            static constexpr std::size_t attn_out_QKT_parts     = 40; // Number of heads * 2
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
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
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
                0,  0,  1,  1,  2,  2,  3,  3,  4,     4,     5,     5,
                6,  6,  7,  7,  8,  8,  9,  9,  10000, 10000, 10000, 10000,
                0,  0,  1,  1,  2,  2,  3,  3,  4,     4,     5,     5,
                6,  6,  7,  7,  8,  8,  9,  9,  10000, 10000, 10000, 10000,
                10, 10, 11, 11, 12, 12, 13, 13, 14,    14,    15,    15,
                16, 16, 17, 17, 18, 18, 19, 19, 10000, 10000, 10000, 10000,
                10, 10, 11, 11, 12, 12, 13, 13, 14,    14,    15,    15,
                16, 16, 17, 17, 18, 18, 19, 19, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_head_id_for_core = {
                0,  0,  0,  0,  1,     1,     1,     1,     2,     2,     2,     2,
                3,  3,  3,  3,  4,     4,     4,     4,     5,     5,     5,     5,
                6,  6,  6,  6,  7,     7,     7,     7,     8,     8,     8,     8,
                9,  9,  9,  9,  10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                10, 10, 10, 10, 11,    11,    11,    11,    12,    12,    12,    12,
                13, 13, 13, 13, 14,    14,    14,    14,    15,    15,    15,    15,
                16, 16, 16, 16, 17,    17,    17,    17,    18,    18,    18,    18,
                19, 19, 19, 19, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 96> gqa_kv_head_id_for_core = {
                0,  0,  1,  1,  2,  2,  3,  3,  4,     4,     5,     5,
                6,  6,  7,  7,  8,  8,  9,  9,  10000, 10000, 10000, 10000,
                0,  0,  1,  1,  2,  2,  3,  3,  4,     4,     5,     5,
                6,  6,  7,  7,  8,  8,  9,  9,  10000, 10000, 10000, 10000,
                10, 10, 11, 11, 12, 12, 13, 13, 14,    14,    15,    15,
                16, 16, 17, 17, 18, 18, 19, 19, 10000, 10000, 10000, 10000,
                10, 10, 11, 11, 12, 12, 13, 13, 14,    14,    15,    15,
                16, 16, 17, 17, 18, 18, 19, 19, 10000, 10000, 10000, 10000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_kv_head_id_for_core = {
                0,  0,  0,  0,  1,     1,     1,     1,     2,     2,     2,     2,
                3,  3,  3,  3,  4,     4,     4,     4,     5,     5,     5,     5,
                6,  6,  6,  6,  7,     7,     7,     7,     8,     8,     8,     8,
                9,  9,  9,  9,  10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000,
                10, 10, 10, 10, 11,    11,    11,    11,    12,    12,    12,    12,
                13, 13, 13, 13, 14,    14,    14,    14,    15,    15,    15,    15,
                16, 16, 16, 16, 17,    17,    17,    17,    18,    18,    18,    18,
                19, 19, 19, 19, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
            };
            static constexpr std::size_t heads_per_node      = 10; // num_attn_heads / 2
            static constexpr std::size_t kv_heads_per_node   = 10; // num_kv_heads / 2
            static constexpr std::size_t cores_per_head      = 2;  //
            static constexpr std::size_t cores_per_head_next = 4;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 768;
                static constexpr std::size_t sz_x_col_N        = 1280;
                static constexpr std::size_t sz_w1_col_tile    = 5120 / 2;
                static constexpr std::size_t sz_w2_col_tile    = 5120 / 2;
                static constexpr std::size_t sz_w3_col_tile    = 1280 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 5120;
                static constexpr std::size_t sz_lm_w1_col_tile = 51865 / 2;

                // Attention
                // Q,K,V caclc
                static constexpr std::size_t sz_wkv_col_tile =
                    1280 / 2; // K per socket; dk*kv_heads_per_socket
                static constexpr std::size_t sz_wq_col_tile = 1280 / 2; // Q per socket 64 * 3 heads

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile =
                    1280 / 2;                                            // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile = 1536; // Input size- 1536
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation

                static constexpr std::size_t sz_wo_row_tile = 1280; // wo weight diemension in gqa
                static constexpr std::size_t sz_wo_col_tile =
                    1280 / 2; // wo weight dimenstion in gqa
            };
            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 768;
                static constexpr std::size_t sz_w1_col_tile    = 64;
                static constexpr std::size_t sz_w2_col_tile    = 64;
                static constexpr std::size_t sz_w3_col_tile    = 64;
                static constexpr std::size_t sz_o1_col_tile    = 5120;
                static constexpr std::size_t sz_lm_w1_col_tile = 51865 / 2;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 64;       // dk
                static constexpr std::size_t sz_wq_col_tile  = 64;       // dk
                static constexpr std::size_t sz_wo_row_tile  = 64;       // dk
                static constexpr std::size_t sz_wo_col_tile  = 1280 / 2; // dk

                // Cache KV
                static constexpr std::size_t sz_cache_k_row_tile = 64; // dk
                static constexpr std::size_t sz_cache_k_col_tile =
                    768; // in x_partition tiling in gqa
            };
        };
    };
} // namespace optimizer