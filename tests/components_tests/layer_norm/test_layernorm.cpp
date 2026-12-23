#include "components/config/model_config.hpp"
#include "components/normalization/layer_norm/layer_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <memory>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
    void test_layer_norm()
    {
        auto model_config = configs::model_config::construct(
            32,
            1024,
            768,
            12,
            12,
            12,
            1e-5F,
            0.0F,
            3072,
            50257,
            "gpt2-small",
            32,
            std::unordered_set<std::size_t>{ 50256 });

        auto layernorm_buffer = buffer::layernorm_buffer::construct(model_config);
        auto layernorm_buffer_shared =
            std::make_shared<buffer::layernorm_buffer>(std::move(*layernorm_buffer));

        const std::vector<__bf16> initial_layernorm_gamma(model_config.vector_dim(), 0);
        const std::vector<__bf16> initial_layernorm_beta(model_config.vector_dim(), 0);

        auto layernorm_block = component::layer_norm::construct(
            model_config,
            std::move(layernorm_buffer_shared),
            initial_layernorm_gamma,
            initial_layernorm_beta);

        auto x_input_ = tiled::matrix<__bf16, row_major, row_major>::construct(
            model_config.seq_len(),
            model_config.vector_dim(),
            model_config.seq_len(),
            model_config.vector_dim());
        auto x_result_ = tiled::matrix<__bf16, row_major, row_major>::construct(
            model_config.seq_len(),
            model_config.vector_dim(),
            model_config.seq_len(),
            model_config.vector_dim());

        auto x_input  = (*x_input_).view();
        auto x_result = (*x_result_).view();
        layernorm_block.forward(x_result, x_input);
        logging::print_matrix(x_result, "layernorm result");
    }
}

auto main() -> int
{
    test_layer_norm();
    std::print("\n DONE!");
    return 0;
}