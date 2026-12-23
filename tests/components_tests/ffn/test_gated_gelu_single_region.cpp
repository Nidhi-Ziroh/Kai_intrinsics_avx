// A/B for ffn_gated_gelu::forward_next_parallel_single_region: the fused
// single-OMP-region decode has to reproduce the two-region forward_next_parallel
// bit for bit. Random weights are fine - only the two code paths are compared,
// never the numerics against a reference.

#include "components/config/model_config.hpp"
#include "components/ffn/gated_gelu/ffn_gated_gelu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"

#include <cstddef>
#include <cstring>
#include <memory>
#include <print>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

    auto snapshot(std::vector<tiled::row_row_major_numa_bf16>& io, std::size_t cols)
        -> std::vector<__bf16>
    {
        auto row = io[0].tile(0, 0).ith_row(0);
        return std::vector<__bf16>(row.begin(), row.begin() + cols);
    }

    void restore(
        std::vector<tiled::row_row_major_numa_bf16>& io,
        const std::vector<__bf16>& saved)
    {
        auto row = io[0].tile(0, 0).ith_row(0);
        std::memcpy(row.data(), saved.data(), saved.size() * sizeof(__bf16));
    }

    auto run() -> int
    {
        auto model_config = configs::model_config::construct(
            16,
            1536,
            12,
            2,
            128,
            28,
            1e-06F,
            1000000.0F,
            8960,
            151936,
            "Qwen2.5-1.5B",
            std::unordered_set<std::size_t>{ 2 });

        const auto vec_dim = model_config.vector_dim();

        using basic_matrix = basic::matrix<__bf16, row_major>;
        auto w1            = *basic_matrix::construct(vec_dim, model_config.inner_dim());
        auto w2            = *basic_matrix::construct(vec_dim, model_config.inner_dim());
        auto w3            = *basic_matrix::construct(model_config.inner_dim(), vec_dim);
        fill_random(std::span{ w1.data() });
        fill_random(std::span{ w2.data() });
        fill_random(std::span{ w3.data() });

        auto make_block = [&]
        {
            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            auto shared     = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));
            // Runs with KAI_OPT_L1 unset, so construct yields the bf16 tiles.
            auto wts = weights::ffn_weights::construct(w1, w2, w3);
            auto wts_ptr = std::make_unique<weights::ffn_weights>(std::move(*wts));
            auto block   = component::ffn_gated_gelu::construct(model_config, shared, wts_ptr);
            block.resize_for_next_token_generation();
            return block;
        };

        auto io_ = buffer::io_buffer::construct();
        auto io  = std::move(*io_);
        io.resize_for_next_token_generation();

        fill_random(std::span{ io.buffer1[0].tile(0, 0).ith_row(0).data(), vec_dim });
        const auto input = snapshot(io.buffer1, vec_dim);

        auto block_a = make_block();
        block_a.forward_next_parallel(io.buffer1, io.buffer1);
        const auto out_two_region = snapshot(io.buffer1, vec_dim);

        restore(io.buffer1, input);
        auto block_b = make_block();
        block_b.forward_next_parallel_single_region(io.buffer1, io.buffer1);
        const auto out_single_region = snapshot(io.buffer1, vec_dim);

        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < vec_dim; ++i)
        {
            __bf16 a = out_two_region[i];
            __bf16 b = out_single_region[i];
            if (std::memcmp(&a, &b, sizeof(__bf16)) != 0)
            {
                if (mismatches < 8)
                {
                    std::println(
                        "  col {}: two-region {} vs single-region {}",
                        i,
                        static_cast<float>(a),
                        static_cast<float>(b));
                }
                ++mismatches;
            }
        }

        // Guard against a vacuous pass: two all-zero outputs would match too.
        double checksum  = 0.0;
        std::size_t zeros = 0;
        for (std::size_t i = 0; i < vec_dim; ++i)
        {
            const auto v = static_cast<float>(out_two_region[i]);
            checksum += v;
            if (v == 0.0F) { ++zeros; }
        }
        std::println("  output checksum {:.6f}, {}/{} zero columns", checksum, zeros, vec_dim);
        if (zeros == vec_dim)
        {
            std::println("FAIL: output is all zeros - the A/B proves nothing");
            return 1;
        }

        if (mismatches == 0)
        {
            std::println("PASS: gated_gelu single-region output byte-identical over {} cols", vec_dim);
            return 0;
        }
        std::println("FAIL: {}/{} columns differ", mismatches, vec_dim);
        return 1;
    }

} // namespace

auto main() -> int { return run(); }
