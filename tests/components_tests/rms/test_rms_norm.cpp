
#include "components/config/model_config.hpp"
#include "components/rms/rms_norm.hpp"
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
    void test_rms_norm()
    {
        auto model_config = configs::model_config::construct(
            16,
            131072,
            1536,
            12,
            2,
            28,
            1000000.0F,
            1e-06F,
            8960,
            151936,
            "Qwen2.5-1.5B",
            32,
            std::unordered_set<std::size_t>{ 2 });

        auto rms_buffer        = buffer::rms_buffer::construct(model_config);
        auto rms_buffer_shared = std::make_shared<buffer::rms_buffer>(std::move(*rms_buffer));
        const std::vector<__bf16> initial_rms_gamma(model_config.vector_dim(), 0);
        auto rms_block = component::rms_norm::construct(
            model_config,
            std::move(rms_buffer_shared),
            initial_rms_gamma);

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
        rms_block.forward(x_result, x_input, x_input.rows());
        logging::print_matrix(x_result, "rms1 result");
    }
}
auto main() -> int
{
    test_rms_norm();
    std::print("\n DONE!");
    return 0;
}