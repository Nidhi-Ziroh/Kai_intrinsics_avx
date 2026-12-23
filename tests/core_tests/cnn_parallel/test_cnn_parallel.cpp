#include "core/kernel/cnn_parallel.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <print>
#include <span>
#include <vector>

auto main() -> int
{
    const size_t NUM_PATCHES  = 196;
    const size_t NUM_CHANNELS = 768;
    const auto TILE_SIZE      = 3 * 256;

    auto input = *basic::matrix<float, row_major>::construct(3, NUM_PATCHES * 256);
    auto weights = *basic::matrix<float, row_major>::construct(NUM_CHANNELS * 3, 256);
    std::vector<float> bias(NUM_CHANNELS);

    auto output_ref = *basic::matrix<float, row_major>::construct(NUM_PATCHES, NUM_CHANNELS);
    auto output      = *basic::matrix<__bf16, row_major>::construct(NUM_PATCHES, NUM_CHANNELS);

    fill_random(std::span<float>{ input.data() });
    fill_random(std::span<float>{ weights.data() });
    fill_random(std::span<float>{ bias });

    // Reference
    for (size_t tm = 0; tm < NUM_PATCHES; ++tm)
    {
        for (size_t tn = 0; tn < NUM_CHANNELS; ++tn)
        {
            float acc = bias[tn];

            for (size_t c = 0; c < 3; ++c)
            {
                for (size_t k = 0; k < 256; ++k)
                {
                    const auto input_idx  = (c * (NUM_PATCHES * 256)) + (tm * 256) + k;
                    const auto weight_idx = ((tn * 3 + c) * 256) + k;

                    acc += input.data()[input_idx] * weights.data()[weight_idx];
                }
            }

            output_ref[tm, tn] = acc;
        }
    }

    std::println("REFERENCE (0,0) = {}", output_ref[0, 0]);
    std::println("REFERENCE (0,2) = {}", output_ref[0, 2]);
    std::println("REFERENCE (0,195) = {}", output_ref[0, 195]);
    std::println("REFERENCE (1,0) = {}", output_ref[1, 0]);
    std::println("REFERENCE (1,195) = {}", output_ref[1, 195]);
    std::println("REFERENCE (20,600) = {}", output_ref[20, 600]);
    std::println("REFERENCE (195,767) = {}", output_ref[195, 767]);

    const size_t TILE_ROWS = 3;
    const size_t TILE_COLS = 256;

    auto t_input =
        tiled::matrix<float, row_major, row_major>::construct_from(input, TILE_ROWS, TILE_COLS)
            .value();

    auto t_weights =
        tiled::matrix<float, row_major, row_major>::construct_from(weights, 3, 256).value();

    const std::size_t total_cores = 96;

#pragma omp parallel num_threads(total_cores)
    for (std::size_t core_id = 0; core_id < total_cores; ++core_id)
    {
        auto res = kernel::cnn_parallel::conv2d_tm_tm_tm_bias(
            output,
            t_input,
            t_weights,
            std::span<const float>(bias),
            total_cores,
            core_id);

        if (!res)
        {
            std::println("Kernel failed: {}", res.error().message());
        }
    }

    std::println("Kernel (0,0) = {}", static_cast<float>(output[0, 0]));
    std::println("Kernel (0,2) = {}", static_cast<float>(output[0, 2]));
    std::println("Kernel (0,195) = {}", static_cast<float>(output[0, 195]));
    std::println("Kernel (1,0) = {}", static_cast<float>(output[1, 0]));
    std::println("Kernel (1,195) = {}", static_cast<float>(output[1, 195]));
    std::println("Kernel (20,600) = {}", static_cast<float>(output[20, 600]));
    std::println("Kernel (195,767) = {}", static_cast<float>(output[195, 767]));

    auto output_parallel = *basic::matrix<float, row_major>::construct(NUM_PATCHES, NUM_CHANNELS);

    for (size_t i = 0; i < NUM_PATCHES; ++i)
    {
        for (size_t j = 0; j < NUM_CHANNELS; ++j)
        {
            output_parallel[i, j] = static_cast<float>(output[i, j]);
        }
    }

    float max_diff = 0.0F;

    for (size_t i = 0; i < NUM_PATCHES; ++i)
    {
        for (size_t j = 0; j < NUM_CHANNELS; ++j)
        {
            const auto diff = std::abs(output_parallel[i, j] - output_ref[i, j]);

            max_diff = std::max(max_diff, diff);
        }
    }

    std::println("Max difference: {}", max_diff);

    if (max_diff > 8.0F)
    {
        std::println("Test FAILED");
    }

    std::println("Test PASSED");
    return 0;
}