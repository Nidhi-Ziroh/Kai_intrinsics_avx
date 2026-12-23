#pragma once

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <cstddef>
#include <expected>
#include <format>
#include <ranges>
#include <utility>
#include <vector>

namespace qk_norm {
    namespace component {

        struct kv_cache
        {
            using value_type  = __bf16;
            using matrix_type = tiled::row_row_major_numa_bf16;

            std::size_t max_batch_prompts = 16;

            std::vector<matrix_type> cache_K;
            std::vector<matrix_type> cache_V;

            kv_cache(std::vector<matrix_type> cacheK, std::vector<matrix_type> cacheV)
                : cache_K(std::move(cacheK)), cache_V(std::move(cacheV))
            {
            }

            static auto construct(const configs::model_config& model_config) noexcept
                -> std::expected<kv_cache, status::error>;

            auto validate() const noexcept -> bool;
        };
    } // namespace component
} // namespace qk_norm