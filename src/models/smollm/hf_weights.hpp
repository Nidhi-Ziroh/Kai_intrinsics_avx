#pragma once

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "decoder_weight.hpp"

#include <optional>
#include <print>
#include <vector>

namespace model {
    namespace smollm {

        struct hf_weights
        {
            std::optional<basic::matrix<__bf16, row_major>> embedding;
            std::vector<layer> layers;
            std::vector<__bf16> norm;

            auto layer_block_count() const -> int { return static_cast<int>(layers.size()); }

            auto is_valid() const -> bool
            {
                if (!embedding)
                {
                    std::println("invalid: embedding missing");
                    return false;
                }
                if (norm.empty())
                {
                    std::println("invalid: norm missing");
                    return false;
                }
                for (const auto& l : layers)
                {
                    if (!l.is_valid()) { return false; }
                }
                return true;
            }            // shared embedding (encoder + decoder)
        };
    } // namespace smollm

} // namespace model