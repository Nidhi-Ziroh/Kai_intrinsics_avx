#include "components/config/model_config.hpp"
#include "components/ffn/gelu/ffn_gelu.hpp"
#include "components/ffn/gelu/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <unordered_set>
#include <utility>

namespace {

    void fill_random_deterministic(std::span<__bf16> data)
    {
        static std::mt19937 gen(42);
        static std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

        for (auto& v : data) { v = static_cast<__bf16>(dist(gen)); }
    }

    auto compute_checksum(const tiled::matrix<__bf16, row_major, row_major>& m) -> double
    {
        const auto& storage = m.data();

        double sum = 0.0;

        for (const auto& v : storage) { sum += static_cast<float>(v); }

        return sum;
    }

    void test_ffn_gelu()
    {
        using basic_matrix = basic::matrix<__bf16, row_major>;

        auto model_config = configs::model_config::construct(
            32,
            16384,
            3072,
            24,
            2,
            30,
            1e-5F,
            999999.44F,
            12288,
            49152,
            "starcoder2-3b",
            32,
            std::unordered_set<std::size_t>{ 0 });

        auto ffn_buffer_ = buffer::ffn_buffer::construct(model_config);

        if (!ffn_buffer_)
        {
            std::println("Buffer allocation failed");
            return;
        }

        auto ffn_buffer = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer_));

        auto w1 = *basic_matrix::construct(model_config.vector_dim(), model_config.inner_dim());

        auto w2 = *basic_matrix::construct(model_config.inner_dim(), model_config.vector_dim());

        fill_random_deterministic(std::span{ w1.data() });
        fill_random_deterministic(std::span{ w2.data() });

        const bool disable_bias = true;

        auto b1 = *basic_matrix::construct(1, model_config.inner_dim());
        auto b2 = *basic_matrix::construct(1, model_config.vector_dim());

        if (!disable_bias)
        {
            fill_random_deterministic(std::span{ b1.data() });
            fill_random_deterministic(std::span{ b2.data() });
        }
        else
        {
            for (auto& v : b1.data()) { v = static_cast<__bf16>(0); }

            for (auto& v : b2.data()) { v = static_cast<__bf16>(0); }
        }

        auto weights = weights::ffn_gelu_weights::construct(w1, w2, b1, b2);

        if (!weights)
        {
            std::println("Weight construction failed: {}", weights.error().message());
            return;
        }

        auto weights_ptr = std::make_unique<weights::ffn_gelu_weights>(std::move(*weights));

        auto ffn_block = component::ffn_gelu::construct(model_config, ffn_buffer, weights_ptr);

        using tiled_mat = tiled::matrix<__bf16, row_major, row_major>;

        auto x =
            *tiled_mat::construct(32, model_config.vector_dim(), 32, model_config.vector_dim());

        auto x_result =
            *tiled_mat::construct(32, model_config.vector_dim(), 32, model_config.vector_dim());

        fill_random_deterministic(std::span{ x.data() });

        auto status = ffn_block.forward(x_result.view(), x.view(), 32);

        if (!status)
        {
            std::println("FFN GELU failed: {}", status.error().message());
            return;
        }

        logging::print_matrix(x_result, "FFN_GELU_Output");

        auto checksum = compute_checksum(x_result);

        std::println("Checksum: {:.10f}", checksum);
    }

} // namespace

auto main() -> int
{
    test_ffn_gelu();
    return 0;
}