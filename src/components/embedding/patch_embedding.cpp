#include "patch_embedding.hpp"

#include "core/error/error.hpp"
#include "core/kernel/cnn_parallel.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "optimizer/model_planner.hpp"

#include <cstddef>
#include <expected>
#include <omp.h>
#include <span>

namespace component {

    auto patch_embed::apply(matrix_type& output, matrix_type& image) noexcept
        -> std::expected<void, error_type>
    {
        using namespace kernel::cnn_parallel;

        const std::size_t total_cores = model_planner::max_threads;

        std::expected<void, error_type> result = {};

#pragma omp parallel num_threads(total_cores)
        {
            auto tid = static_cast<std::size_t>(omp_get_thread_num());

            auto res = conv2d_tm_tm_tm_bias(
                output.view(),
                image.view(),
                m_weights.view(),
                std::span<const value_type>(m_bias),
                total_cores,
                tid);

            if (!res)
            {
#pragma omp critical
                {
                    result = res.error().propagate();
                }
            }
        }

        return result;
    }

} // namespace component
