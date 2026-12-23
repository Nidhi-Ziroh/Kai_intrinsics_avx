#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <optional>
#include <vector>

namespace model {
    namespace smollm {
        struct attention
        {
            std::optional<basic::matrix<__bf16, row_major>> q;
            std::optional<basic::matrix<__bf16, row_major>> k;
            std::optional<basic::matrix<__bf16, row_major>> v;
            std::optional<basic::matrix<__bf16, row_major>> o;

            auto is_valid() const -> bool
            {
                return q.has_value() && k.has_value() && v.has_value() && o.has_value();
            }
        };

        struct mlp_layer
        {
            std::optional<basic::matrix<__bf16, row_major>> down_proj;
            std::optional<basic::matrix<__bf16, row_major>> up_proj;
            std::optional<basic::matrix<__bf16, row_major>> gate_proj;

            auto is_valid() const -> bool
            {
                return down_proj.has_value() && up_proj.has_value() && gate_proj.has_value();
            }
        };

        struct layer
        {
            std::vector<__bf16> post_attn_ln;
            attention self_attn;
            std::vector<__bf16> input_ln;
            mlp_layer mlp;
            auto is_valid() const -> bool
            {
                return !post_attn_ln.empty() && !input_ln.empty() && self_attn.is_valid() &&
                       mlp.is_valid();
            }
        };
    }

}