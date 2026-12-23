#pragma once
#include <array>
#include <cstddef>
namespace optimizer {
    struct model_qwen25_7B
    {
        static constexpr std::size_t input_size = 128;
        static constexpr std::size_t vector_dim = 3584;
        static constexpr std::size_t inner_dim  = 18944;
        static constexpr std::size_t vocab_size = 152064;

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
            static constexpr std::size_t attn_out_QKT_parts     = 12; // Number of heads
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

            static constexpr std::size_t heads_per_node      = 28;
            static constexpr std::size_t kv_heads_per_node   = 4;
            static constexpr std::size_t cores_per_head      = 2; // TBD
            static constexpr std::size_t cores_per_head_next = 2; // TBD

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 128;
                static constexpr std::size_t sz_x_col_N        = 1536;
                static constexpr std::size_t sz_w1_col_tile    = 8960;
                static constexpr std::size_t sz_w2_col_tile    = 8960;
                static constexpr std::size_t sz_w3_col_tile    = 1536;
                static constexpr std::size_t sz_o1_col_tile    = 8960;
                static constexpr std::size_t sz_lm_w1_col_tile = 151936;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 256;  // 2 kv heads
                static constexpr std::size_t sz_wq_col_tile  = 1536; // 12 heads
                static constexpr std::size_t sz_wo_row_tile  = 1536;
                static constexpr std::size_t sz_wo_col_tile  = 1536;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 256; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile = 128; // Input size
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size;
                static constexpr std::size_t sz_w1_col_tile    = 8960;
                static constexpr std::size_t sz_w2_col_tile    = 8960;
                static constexpr std::size_t sz_w3_col_tile    = 1536 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 8960;
                static constexpr std::size_t sz_lm_w1_col_tile = 151936;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 128; // dk
                static constexpr std::size_t sz_wq_col_tile  = 128; // dk
                static constexpr std::size_t sz_wo_row_tile  = 128;
                static constexpr std::size_t sz_wo_col_tile  = 1536;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // dk*kv heads per socket
                static constexpr std::size_t sz_cache_k_col_tile =
                    128; // 256; // KV cache Buffer preallocation
            };
        };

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
            static constexpr std::size_t attn_out_QKT_parts     = 28; // Number of heads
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
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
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

            // 2 cores per Q head: head h on cores 2h, 2h+1 (56 active cores,
            // 16 idle = 1000).
            static constexpr std::array<std::size_t, 72> gqa_head_id_for_core = {
                0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,
                6,    6,    7,    7,    8,    8,    9,    9,    10,   10,   11,   11,
                12,   12,   13,   13,   14,   14,   15,   15,   16,   16,   17,   17,
                18,   18,   19,   19,   20,   20,   21,   21,   22,   22,   23,   23,
                24,   24,   25,   25,   26,   26,   27,   27,   1000, 1000, 1000, 1000,
                1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 72> gqa_next_head_id_for_core = {
                0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,
                6,    6,    7,    7,    8,    8,    9,    9,    10,   10,   11,   11,
                12,   12,   13,   13,   14,   14,   15,   15,   16,   16,   17,   17,
                18,   18,   19,   19,   20,   20,   21,   21,   22,   22,   23,   23,
                24,   24,   25,   25,   26,   26,   27,   27,   1000, 1000, 1000, 1000,
                1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };

            // kv head = q head / 7 (28 Q heads : 4 KV heads), so 14 cores per
            // KV head.
            static constexpr std::array<std::size_t, 72> gqa_kv_head_id_for_core = {
                0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,
                0,    0,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,
                1,    1,    1,    1,    2,    2,    2,    2,    2,    2,    2,    2,
                2,    2,    2,    2,    2,    2,    3,    3,    3,    3,    3,    3,
                3,    3,    3,    3,    3,    3,    3,    3,    1000, 1000, 1000, 1000,
                1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };

            static constexpr std::array<std::size_t, 72> gqa_next_kv_head_id_for_core = {
                0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,
                0,    0,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,
                1,    1,    1,    1,    2,    2,    2,    2,    2,    2,    2,    2,
                2,    2,    2,    2,    2,    2,    3,    3,    3,    3,    3,    3,
                3,    3,    3,    3,    3,    3,    3,    3,    1000, 1000, 1000, 1000,
                1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };

            static constexpr std::size_t heads_per_node      = 28;
            static constexpr std::size_t kv_heads_per_node   = 4;
            static constexpr std::size_t cores_per_head      = 2;
            static constexpr std::size_t cores_per_head_next = 2;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 128;
                static constexpr std::size_t sz_x_col_N        = 3584;
                static constexpr std::size_t sz_w1_col_tile    = 18944;
                static constexpr std::size_t sz_w2_col_tile    = 18944;
                static constexpr std::size_t sz_w3_col_tile    = 3584;
                static constexpr std::size_t sz_o1_col_tile    = 18944;
                static constexpr std::size_t sz_lm_w1_col_tile = 152064;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 512;  // 4 kv heads * dk
                static constexpr std::size_t sz_wq_col_tile  = 3584; // 28 heads * dk
                static constexpr std::size_t sz_wo_row_tile  = 3584;
                static constexpr std::size_t sz_wo_col_tile  = 3584;

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 512; // dk*kv heads per node
                static constexpr std::size_t sz_cache_k_col_tile = 128; // Input size
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation
            };

            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = input_size;
                static constexpr std::size_t sz_w1_col_tile    = 256;
                static constexpr std::size_t sz_w2_col_tile    = 256;
                static constexpr std::size_t sz_w3_col_tile    = 3584 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 18944;
                static constexpr std::size_t sz_lm_w1_col_tile = 512;

                // Attention
                static constexpr std::size_t sz_wkv_col_tile = 128; // dk
                static constexpr std::size_t sz_wq_col_tile  = 128; // dk
                static constexpr std::size_t sz_wo_row_tile  = 128;
                static constexpr std::size_t sz_wo_col_tile  = 128;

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

            static constexpr std::size_t attn_cache_KV_parts = 4;
            static constexpr std::size_t attn_out_QKT_parts  = 56; // Number of heads * 2
            static constexpr std::size_t attn_out_QKTV_parts = 2;  // Based on x partitions
            static constexpr std::size_t attn_out_wo_parts   = 4;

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
                1,
                2,
                3,
            };
            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 14 heads on node 0
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 14 heads on node 1
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // 14 heads on node 2
                3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3  // 14 heads on node 3
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id{
                0,
                1,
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

            static constexpr std::array<std::size_t, 96> gqa_head_id_for_core = {
                0,    1,    2,    3,    4,    5,    6,    7,    8,    9,    10,   11,   12,   13,
                1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0,    1,    2,    3,
                4,    5,    6,    7,    8,    9,    10,   11,   12,   13,   1000, 1000, 1000, 1000,
                1000, 1000, 1000, 1000, 1000, 1000, 14,   15,   16,   17,   18,   19,   20,   21,
                22,   23,   24,   25,   26,   27,   1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                1000, 1000, 14,   15,   16,   17,   18,   19,   20,   21,   22,   23,   24,   25,
                26,   27,   1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_head_id_for_core = {
                0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,    3,    4,    4,    4,    5,
                5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,    9,    9,    9,    10,   10,
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 1000, 1000, 1000, 1000, 1000, 1000,
                14, 14, 14, 15, 15, 15, 16, 16, 16, 17, 17,   17,   18,   18,   18,   19,
                19, 19, 20, 20, 20, 21, 21, 21, 22, 22, 22,   23,   23,   23,   24,   24,
                24, 25, 25, 25, 26, 26, 26, 27, 27, 27, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 96> gqa_kv_head_id_for_core = {
                0,    0,    0,    0,    0,    0,    0,    1,    1,    1,    1,    1,    1,    1,
                1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0,    0,    0,    0,
                0,    0,    0,    1,    1,    1,    1,    1,    1,    1,    1000, 1000, 1000, 1000,
                1000, 1000, 1000, 1000, 1000, 1000, 2,    2,    2,    2,    2,    2,    2,    3,
                3,    3,    3,    3,    3,    3,    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                1000, 1000, 2,    2,    2,    2,    2,    2,    2,    3,    3,    3,    3,    3,
                3,    3,    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 96> gqa_next_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,    0,    0,    0,    0,    0,
                0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1,    1,    1,    1,    1,    1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1000, 1000, 1000, 1000, 1000, 1000,
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,    2,    2,    2,    2,    2,
                2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,    3,    3,    3,    3,    3,
                3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1000, 1000, 1000, 1000, 1000, 1000
            };

            static constexpr std::size_t heads_per_node      = 14;
            static constexpr std::size_t kv_heads_per_node   = 2;
            static constexpr std::size_t cores_per_head      = 1;
            static constexpr std::size_t cores_per_head_next = 3;

            struct node_tiling
            {
                // FFN
                static constexpr std::size_t sz_x_row_M        = 64; // Set by ENV
                static constexpr std::size_t sz_x_col_N        = 3584;
                static constexpr std::size_t sz_w1_col_tile    = 18944 / 2;
                static constexpr std::size_t sz_w2_col_tile    = 18944 / 2;
                static constexpr std::size_t sz_w3_col_tile    = 3584 / 2;
                static constexpr std::size_t sz_o1_col_tile    = 18944;
                static constexpr std::size_t sz_lm_w1_col_tile = 152064 / 2;

                // Attention
                // Q,K,V caclc
                static constexpr std::size_t sz_wkv_col_tile =
                    256; // K per socket; dk*kv_heads_per_socket
                static constexpr std::size_t sz_wq_col_tile = 1792; // Q per socket 128 * 6 heads

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // dk*kv heads per part (1)
                static constexpr std::size_t sz_cache_k_col_tile =
                    128; // 128; // Input size- 1024. //Must be same as input size //Set By ENV
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation //Set By ENV

                static constexpr std::size_t sz_wo_row_tile = 3584;
                static constexpr std::size_t sz_wo_col_tile = 1792;
            };
            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_w1_col_tile    = 64;
                static constexpr std::size_t sz_w2_col_tile    = 64;
                static constexpr std::size_t sz_w3_col_tile    = 64;
                static constexpr std::size_t sz_o1_col_tile    = 18944; // Row major. So no tiling
                static constexpr std::size_t sz_lm_w1_col_tile = 32;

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

        // 8 CCDs - 16c each -> viewd as 4 sockets of 2 nodes of 16c each. Weights are partitioned
        // by number of sockets and input is partitioned by nodes per socket
        struct amd_epyc_128c
        {
            static constexpr std::size_t nodes                = 8;
            static constexpr std::size_t input_x_parts        = 2;
            static constexpr std::size_t lm_input_parts       = 1;
            static constexpr std::size_t ffn_weights_w1_parts = 4;
            static constexpr std::size_t ffn_weights_w2_parts = 4;
            static constexpr std::size_t ffn_weights_w3_parts = 4;
            static constexpr std::size_t ffn_out_xw1_parts    = 8;
            static constexpr std::size_t ffn_out_xw2_parts    = 8;
            static constexpr std::size_t ffn_out_o1_out_parts = 2;
            static constexpr std::size_t ffn_out_w3_out_parts = 8;
            static constexpr std::size_t lm_w1_parts          = 4;
            static constexpr std::size_t logit_parts          = 4;

            static constexpr std::array<std::size_t, input_x_parts> input_x_node_id   = { 0, 1 };
            static constexpr std::array<std::size_t, lm_input_parts> lm_input_node_id = { 0 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts>
                ffn_weights_w1_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts>
                ffn_weights_w2_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, ffn_weights_w1_parts>
                ffn_weights_w3_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, ffn_out_xw1_parts> ffn_out_xw1_node_id = {
                0, 1, 2, 3, 4, 5, 6, 7
            };
            static constexpr std::array<std::size_t, ffn_out_xw2_parts> ffn_out_xw2_node_id = {
                0, 1, 2, 3, 4, 5, 6, 7
            };
            static constexpr std::array<std::size_t, ffn_out_o1_out_parts> ffn_out_o1_node_id = {
                0,
                1,
            };
            static constexpr std::array<std::size_t, ffn_out_w3_out_parts>
                ffn_out_w3_out_node_id = { 0, 1, 2, 3, 4, 5, 6, 7 };
            static constexpr std::array<std::size_t, lm_w1_parts> lm_w1_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, logit_parts> logit_node_id{ 0, 2, 4, 6 };

            // node -> partition index
            static constexpr std::array<std::size_t, nodes> input_x_idx = {
                0, 1, 0, 1, 0, 1, 0, 1
            };

            static constexpr std::array<std::size_t, nodes> input_rms_out_idx = { 0, 0, 0, 0,
                                                                                  1, 1, 1, 1 };

            // last x part holds the newest token (input_x_parts - 1)
            static constexpr std::array<std::size_t, nodes> lm_input_idx = {
                1, 1, 1, 1, 1, 1, 1, 1
            };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w1_idx = { 0, 0, 1, 1,
                                                                                   2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w2_idx = { 0, 0, 1, 1,
                                                                                   2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> ffn_weights_w3_idx = { 0, 0, 1, 1,
                                                                                   2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> ffn_out_xw1_idx    = { 0, 1, 2, 3,
                                                                                   4, 5, 6, 7 };
            static constexpr std::array<std::size_t, nodes> ffn_out_xw2_idx    = { 0, 1, 2, 3,
                                                                                   4, 5, 6, 7 };
            static constexpr std::array<std::size_t, nodes> ffn_out_o1_idx     = { 0, 1, 0, 1,
                                                                                   0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> ffn_out_w3_idx     = { 0, 1, 2, 3,
                                                                                   4, 5, 6, 7 };
            static constexpr std::array<std::size_t, nodes> lm_w1_idx = { 0, 0, 1, 1, 2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> logit_idx = { 0, 0, 1, 1, 2, 2, 3, 3 };

            // Attention
            static constexpr std::size_t attn_weights_wkv_parts = 4;
            static constexpr std::size_t attn_weights_wq_parts  = 4;
            static constexpr std::size_t attn_weights_wo_parts  = 4;
            static constexpr std::size_t attn_out_KV_parts      = 8;
            static constexpr std::size_t attn_out_Q_parts       = 8;

            static constexpr std::size_t attn_cache_KV_parts = 4;  // one KV head each
            static constexpr std::size_t attn_out_QKT_parts  = 56; // nodes * heads_per_node
            static constexpr std::size_t attn_out_QKTV_parts = 2;  // Based on x partitions
            static constexpr std::size_t attn_out_wo_parts   = 8;

            static constexpr std::array<std::size_t, attn_weights_wkv_parts>
                attn_weights_wkv_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, attn_weights_wq_parts>
                attn_weights_wq_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, attn_weights_wo_parts>
                attn_weights_wo_node_id{ 0, 2, 4, 6 };
            static constexpr std::array<std::size_t, attn_out_KV_parts> attn_out_KV_node_id{
                0, 1, 2, 3, 4, 5, 6, 7
            };
            static constexpr std::array<std::size_t, attn_out_Q_parts> attn_out_Q_node_id{ 0, 1, 2,
                                                                                           3, 4, 5,
                                                                                           6, 7 };
            // Cache part s holds KV head s on the first node of socket s; batch
            // prompts past the halfway mark land on the socket's second node
            // (kv_cache::construct offsets by b / batch_per_node).
            static constexpr std::array<std::size_t, attn_cache_KV_parts>
                attn_cache_KV_node_id{ 0, 2, 4, 6 };

            static constexpr std::array<std::size_t, attn_out_QKT_parts> attn_out_QKT_node_id = {
                0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
                4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7
            };
            static constexpr std::array<std::size_t, attn_out_QKTV_parts> attn_out_QKTV_node_id{
                0,
                1,
            };
            static constexpr std::array<std::size_t, attn_out_wo_parts> attn_out_wo_node_id{
                0, 1, 2, 3, 4, 5, 6, 7
            };

            static constexpr std::array<std::size_t, nodes> attn_weights_wkv_idx = { 0, 0, 1, 1,
                                                                                     2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wq_idx  = { 0, 0, 1, 1,
                                                                                     2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> attn_weights_wo_idx  = { 0, 0, 1, 1,
                                                                                     2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_KV_idx      = { 0, 1, 2, 3,
                                                                                     4, 5, 6, 7 };
            static constexpr std::array<std::size_t, nodes> attn_out_Q_idx       = { 0, 1, 2, 3,
                                                                                     4, 5, 6, 7 };
            static constexpr std::array<std::size_t, nodes> attn_cache_KV_idx    = { 0, 0, 1, 1,
                                                                                     2, 2, 3, 3 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKTV_idx    = { 0, 1, 0, 1,
                                                                                     0, 1, 0, 1 };
            static constexpr std::array<std::size_t, nodes> attn_out_QKT_idx     = { 0, 1, 2, 3,
                                                                                     4, 5, 6, 7 };
            static constexpr std::array<std::size_t, nodes> attn_out_wo_idx      = { 0, 1, 2, 3,
                                                                                     4, 5, 6, 7 };

            static constexpr std::array<std::size_t, 128> gqa_head_id_for_core = {
                0,  1,  2,  3,  4,  5,  6,  1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                0,  1,  2,  3,  4,  5,  6,  1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                7,  8,  9,  10, 11, 12, 13, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                7,  8,  9,  10, 11, 12, 13, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                14, 15, 16, 17, 18, 19, 20, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                14, 15, 16, 17, 18, 19, 20, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                21, 22, 23, 24, 25, 26, 27, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                21, 22, 23, 24, 25, 26, 27, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 128> gqa_next_head_id_for_core = {
                0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,    3,    3,    3,
                4,  4,  4,  4,  5,  5,  5,  5,  6,  6,  6,  6,  1000, 1000, 1000, 1000,
                7,  7,  7,  7,  8,  8,  8,  8,  9,  9,  9,  9,  10,   10,   10,   10,
                11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 1000, 1000, 1000, 1000,
                14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17,   17,   17,   17,
                18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20, 20, 1000, 1000, 1000, 1000,
                21, 21, 21, 21, 22, 22, 22, 22, 23, 23, 23, 23, 24,   24,   24,   24,
                25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 128> gqa_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                0, 0, 0, 0, 0, 0, 0, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                1, 1, 1, 1, 1, 1, 1, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                1, 1, 1, 1, 1, 1, 1, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                2, 2, 2, 2, 2, 2, 2, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                2, 2, 2, 2, 2, 2, 2, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                3, 3, 3, 3, 3, 3, 3, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                3, 3, 3, 3, 3, 3, 3, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
            };
            static constexpr std::array<std::size_t, 128> gqa_next_kv_head_id_for_core = {
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,    0,    0,    0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1000, 1000, 1000, 1000,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,    1,    1,    1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1000, 1000, 1000, 1000,
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,    2,    2,    2,
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1000, 1000, 1000, 1000,
                3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,    3,    3,    3,
                3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1000, 1000, 1000, 1000
            };

            static constexpr std::size_t heads_per_node    = 7; // per socket, 28 / 4
            static constexpr std::size_t kv_heads_per_node = 1; // per socket, 4 / 4
            // prefill: one core per head, 7 of the node's 16 cores.  Keeping a
            // head's score-V sum on a single core is what makes this layout
            // token-identical to i_xeon_96c; raising this to 2 (and reworking
            // gqa_head_id_for_core / gqa_kv_head_id_for_core to 2 cores per head)
            // fills 14 of 16 cores but reassociates that sum, so tokens then
            // drift from the 96c reference at batch > 1.
            static constexpr std::size_t cores_per_head = 1;
            // decode: 7 heads x 4 cores = 28 of the socket's 32 cores
            static constexpr std::size_t cores_per_head_next = 4;

            struct node_tiling
            {
                // FFN -- w1/w2 striped over inner_dim, w3 over vector_dim
                static constexpr std::size_t sz_x_row_M        = 64; // Set by ENV
                static constexpr std::size_t sz_x_col_N        = 3584;
                static constexpr std::size_t sz_w1_col_tile    = 18944 / 4;
                static constexpr std::size_t sz_w2_col_tile    = 18944 / 4;
                static constexpr std::size_t sz_w3_col_tile    = 3584 / 4;
                static constexpr std::size_t sz_o1_col_tile    = 18944;
                static constexpr std::size_t sz_lm_w1_col_tile = 152064 / 4;

                // Attention
                // Q,K,V caclc
                static constexpr std::size_t sz_wkv_col_tile =
                    128; // K per socket; dk * kv_heads_per_socket (1)
                static constexpr std::size_t sz_wq_col_tile = 896; // Q per socket 128 * 7 heads

                // Cache KV -
                static constexpr std::size_t sz_cache_k_row_tile = 128; // dk*kv heads per part (1)
                static constexpr std::size_t sz_cache_k_col_tile =
                    128; // Input size. //Must be same as input size //Set By ENV
                static constexpr std::size_t sz_cache_k_capacity_tile =
                    2048; // KV cache Buffer preallocation //Set By ENV

                static constexpr std::size_t sz_wo_row_tile = 3584; // all heads feed every socket
                static constexpr std::size_t sz_wo_col_tile = 896;  // 3584 / 4 output cols
            };
            struct core_tiling
            {
                static constexpr std::size_t sz_x_row_M        = 64;
                static constexpr std::size_t sz_w1_col_tile    = 64;
                static constexpr std::size_t sz_w2_col_tile    = 64;
                static constexpr std::size_t sz_w3_col_tile    = 64;
                static constexpr std::size_t sz_o1_col_tile    = 18944; // Row major. So no tiling
                static constexpr std::size_t sz_lm_w1_col_tile = 32;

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
