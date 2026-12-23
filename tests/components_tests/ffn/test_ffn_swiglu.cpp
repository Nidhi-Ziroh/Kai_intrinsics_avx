
#include "components/config/model_config.hpp"
#include "components/ffn/swiglu/ffn_swiglu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <unordered_set>
#include <utility>

namespace {
    void test_ffn_swiglu()
    {

        using matrix_type = basic::matrix<__bf16, row_major>;

        auto model_config = configs::model_config::construct(
            16,
            131072,
            32,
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

        auto ffn_buffer        = buffer::ffn_buffer::construct(model_config);
        auto ffn_buffer_shared = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

        // Construct FFN Block
        auto w1 = *matrix_type::construct(model_config.vector_dim(), model_config.inner_dim());
        auto w2 = *matrix_type::construct(model_config.vector_dim(), model_config.inner_dim());
        auto w3 = *matrix_type::construct(model_config.inner_dim(), model_config.vector_dim());

        fill_random(std::span{ w1.data() });
        fill_random(std::span{ w2.data() });
        fill_random(std::span{ w3.data() });

        auto w1_tiled_ =
            tiled::matrix<__bf16, row_major, row_major>::construct_from(w1, w1.rows(), w1.cols());
        auto& w1_tiled = *w1_tiled_;
        auto w2_tiled_ =
            tiled::matrix<__bf16, row_major, row_major>::construct_from(w2, w2.rows(), w2.cols());
        auto& w2_tiled = *w2_tiled_;
        auto w3_tiled_ =
            tiled::matrix<__bf16, row_major, row_major>::construct_from(w3, w3.rows(), w3.cols());
        auto& w3_tiled = *w3_tiled_;

        auto ffn_weights = weights::ffn_weights::construct(
            std::move(w1_tiled),
            std::move(w2_tiled),
            std::move(w3_tiled));
        auto ffn_weights_ptr = std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));
        auto ffn_block       = component::ffn_swiglu::construct(
            model_config,
            std::move(ffn_buffer_shared),
            ffn_weights_ptr);

        using matrix_type_input = tiled::matrix<__bf16, row_major, row_major>;
        auto x                  = *matrix_type_input::construct(
            16,
            model_config.vector_dim(),
            16,
            model_config.vector_dim());
        auto x_result = *matrix_type_input::construct(
            16,
            model_config.vector_dim(),
            16,
            model_config.vector_dim());

        fill_random(std::span{ x.data() });

        ffn_block.forward(x_result.view(), x.view());
        logging::print_matrix(x_result, "ffn");
    }
}

auto main() -> int
{
    test_ffn_swiglu();
    return 0;
}