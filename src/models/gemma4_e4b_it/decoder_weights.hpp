#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace gemma4_e4b_it {
        
        struct attention_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type q;                   // [2560, 8*hd]
            matrix_type o;                   // [8*hd, 2560]
            std::vector<value_type> q_norm;  // [hd], applied per head, no +1

            std::optional<matrix_type> k;                  // [2560, 2*hd]
            std::optional<matrix_type> v;                  // [2560, 2*hd]
            std::optional<std::vector<value_type>> k_norm; // [hd], no +1

            // v_norm has no weight (with_scale=False): plain x / rms(x) per head.

            auto computes_kv() const noexcept -> bool
            {
                return k.has_value() && v.has_value() && k_norm.has_value();
            }

            attention_weights(
                matrix_type q,
                matrix_type o,
                std::vector<value_type> qn,
                std::optional<matrix_type> k,
                std::optional<matrix_type> v,
                std::optional<std::vector<value_type>> kn) noexcept
                : q(std::move(q)),
                  o(std::move(o)),
                  q_norm(std::move(qn)),
                  k(std::move(k)),
                  v(std::move(v)),
                  k_norm(std::move(kn))
            {
            }

            static auto construct(
                matrix_type q,
                matrix_type o,
                std::vector<value_type> qn,
                std::optional<matrix_type> k,
                std::optional<matrix_type> v,
                std::optional<std::vector<value_type>> kn) noexcept -> attention_weights
            {
                return { std::move(q), std::move(o), std::move(qn),
                         std::move(k), std::move(v), std::move(kn) };
            }
        };

        struct mlp_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type gate;
            matrix_type up;
            matrix_type down;

            mlp_weights(matrix_type gate, matrix_type up, matrix_type down) noexcept
                : gate(std::move(gate)), up(std::move(up)), down(std::move(down))
            {
            }

            static auto construct(matrix_type gate, matrix_type up, matrix_type down) noexcept
                -> mlp_weights
            {
                return { std::move(gate), std::move(up), std::move(down) };
            }
        };

        // NEW: the PLE mini-block at the end of every layer.
        //   g = gelu_tanh(x @ input_gate) * ple_i
        //   x = x + post_norm(g @ projection)
        struct ple_weights
        {
            using value_type  = __bf16;
            using matrix_type = basic::matrix<value_type, row_major>;

            matrix_type input_gate;            // per_layer_input_gate,      [2560, 256]
            matrix_type projection;            // per_layer_projection,      [256, 2560]
            std::vector<value_type> post_norm; // post_per_layer_input_norm, [2560], no +1

            ple_weights(matrix_type gate, matrix_type proj, std::vector<value_type> norm) noexcept
                : input_gate(std::move(gate)), projection(std::move(proj)), post_norm(std::move(norm))
            {
            }

            static auto construct(
                matrix_type gate,
                matrix_type proj,
                std::vector<value_type> norm) noexcept -> ple_weights
            {
                return { std::move(gate), std::move(proj), std::move(norm) };
            }
        };

        struct block_layer_weights
        {
            // All [2560], stored as-is: Gemma 4 norms multiply by w, NOT (1 + w).
            std::vector<__bf16> input_rmsnorm;
            std::vector<__bf16> post_attn_rmsnorm;
            std::vector<__bf16> pre_ffn_rmsnorm;
            std::vector<__bf16> post_ffn_rmsnorm;

            attention_weights attn;
            mlp_weights mlp;
            ple_weights ple;
            float layer_scalar;

            block_layer_weights(
                std::vector<__bf16> input_rmsnorm,
                std::vector<__bf16> post_attn_rmsnorm,
                std::vector<__bf16> pre_ffn_rmsnorm,
                std::vector<__bf16> post_ffn_rmsnorm,
                attention_weights attn,
                mlp_weights mlp,
                ple_weights ple,
                float layer_scalar) noexcept
                : input_rmsnorm(std::move(input_rmsnorm)),
                  post_attn_rmsnorm(std::move(post_attn_rmsnorm)),
                  pre_ffn_rmsnorm(std::move(pre_ffn_rmsnorm)),
                  post_ffn_rmsnorm(std::move(post_ffn_rmsnorm)),
                  attn(std::move(attn)),
                  mlp(std::move(mlp)),
                  ple(std::move(ple)),
                  layer_scalar(layer_scalar)
            {
            }

            static auto construct(
                std::vector<__bf16> input_rmsnorm,
                std::vector<__bf16> post_attn_rmsnorm,
                std::vector<__bf16> pre_ffn_rmsnorm,
                std::vector<__bf16> post_ffn_rmsnorm,
                attention_weights attn,
                mlp_weights mlp,
                ple_weights ple,
                float layer_scalar) noexcept -> block_layer_weights
            {
                return { std::move(input_rmsnorm),
                         std::move(post_attn_rmsnorm),
                         std::move(pre_ffn_rmsnorm),
                         std::move(post_ffn_rmsnorm),
                         std::move(attn),
                         std::move(mlp),
                         std::move(ple),
                         layer_scalar };
            }
        };

        struct decoder_weights
        {
            using value_type = __bf16;
            block_layer_weights layer_wts;
        };
    } // namespace gemma4_e4b_it
} // namespace model