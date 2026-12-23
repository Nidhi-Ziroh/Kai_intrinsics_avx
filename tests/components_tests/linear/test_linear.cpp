#include "components/config/model_config.hpp"
#include "components/linear/linear.hpp"
#include "components/linear/weights.hpp"
#include "components/shared_storage/buffer.hpp"

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"

#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

    template <typename T>
    void fill_sequence(std::span<T> data)
    {
        for (std::size_t i = 0; i < data.size(); ++i) { data[i] = static_cast<T>(i + 1); }
    }
    void test_linear_bert()
    {
        using basic_matrix = basic::matrix<__bf16, row_major>;
        using tiled_matrix = tiled::matrix<__bf16, row_major, row_major>;

        auto model_config = configs::model_config::construct(
            128,
            512,
            768,
            12,
            12,
            12,
            1e-12F,
            0.0F,
            3072,
            30522,
            "bert-base-uncased",
            128,
            std::unordered_set<std::size_t>{ 0 },
            std::nullopt);

        auto linear_buffer = buffer::linear_buffer::construct(model_config);
        auto linear_buffer_shared =
            std::make_shared<buffer::linear_buffer>(std::move(*linear_buffer));

        auto weight =
            *basic_matrix::construct(model_config.vector_dim(), model_config.vector_dim());

        auto bias = *basic_matrix::construct(1, model_config.vector_dim());

        fill_sequence(std::span{ weight.data() });
        fill_sequence(std::span{ bias.data() });

        std::optional<basic_matrix> const bias_opt{ std::move(bias) };

        auto linear_weights = weights::linear_weights::construct(weight, bias_opt);

        auto linear_weights_ptr =
            std::make_unique<weights::linear_weights>(std::move(*linear_weights));

        auto linear_block = component::linear::construct(
            model_config,
            std::move(linear_buffer_shared),
            std::move(linear_weights_ptr));

        auto x = *tiled_matrix::construct(
            128,
            model_config.vector_dim(),
            128,
            model_config.vector_dim());

        fill_sequence(std::span{ x.data() });

        logging::print_matrix(x, "linear input");

        auto out_seq = *tiled_matrix::construct(
            128,
            model_config.vector_dim(),
            128,
            model_config.vector_dim());

        linear_block.forward(out_seq.view(), x.view(), x.rows());

        logging::print_matrix(out_seq, "linear forward");

        std::vector<tiled_matrix> input_vec;
        std::vector<tiled_matrix> output_vec;

        input_vec.emplace_back(std::move(x));

        auto out_par = *tiled_matrix::construct(
            128,
            model_config.vector_dim(),
            128,
            model_config.vector_dim());

        output_vec.emplace_back(std::move(out_par));

        logging::print_matrix(input_vec[0], "linear input parallel");

        linear_block.forward_parallel(output_vec, input_vec);

        logging::print_matrix(output_vec[0], "linear forward parallel");
    }

    void test_linear_next_bert()
    {
        using basic_matrix = basic::matrix<__bf16, row_major>;
        using tiled_matrix = tiled::matrix<__bf16, row_major, row_major>;

        auto model_config = configs::model_config::construct(
            128,
            512,
            768,
            12,
            12,
            12,
            1e-12F,
            0.0F,
            3072,
            30522,
            "bert-base-uncased",
            128,
            std::unordered_set<std::size_t>{ 0 },
            std::nullopt);

        auto linear_buffer = buffer::linear_buffer::construct(model_config);
        auto linear_buffer_shared =
            std::make_shared<buffer::linear_buffer>(std::move(*linear_buffer));

        auto weight =
            *basic_matrix::construct(model_config.vector_dim(), model_config.vector_dim());

        auto bias = *basic_matrix::construct(1, model_config.vector_dim());

        fill_sequence(std::span{ weight.data() });
        fill_sequence(std::span{ bias.data() });

        std::optional<basic_matrix> const bias_opt{ std::move(bias) };

        auto linear_weights = weights::linear_weights::construct(weight, bias_opt);

        auto linear_weights_ptr =
            std::make_unique<weights::linear_weights>(std::move(*linear_weights));

        auto linear_block = component::linear::construct(
            model_config,
            std::move(linear_buffer_shared),
            std::move(linear_weights_ptr));

        auto x_seq =
            *tiled_matrix::construct(1, model_config.vector_dim(), 1, model_config.vector_dim());

        fill_sequence(std::span{ x_seq.data() });

        logging::print_matrix(x_seq, "linear next input");

        auto out_seq =
            *tiled_matrix::construct(1, model_config.vector_dim(), 1, model_config.vector_dim());

        linear_block.forward_next(out_seq.view(), x_seq.view());

        logging::print_matrix(out_seq, "linear forward next");

        auto x_par =
            *tiled_matrix::construct(1, model_config.vector_dim(), 1, model_config.vector_dim());

        for (std::size_t i = 0; i < x_seq.rows(); ++i)
        {
            for (std::size_t j = 0; j < x_seq.cols(); ++j) { x_par[i, j] = x_seq[i, j]; }
        }

        auto out_par =
            *tiled_matrix::construct(1, model_config.vector_dim(), 1, model_config.vector_dim());

        std::vector<tiled_matrix> input_vec;
        std::vector<tiled_matrix> output_vec;

        input_vec.emplace_back(std::move(x_par));
        output_vec.emplace_back(std::move(out_par));

        logging::print_matrix(input_vec[0], "linear next input parallel");

        linear_block.forward_next_parallel(output_vec, input_vec);

        logging::print_matrix(output_vec[0], "linear forward next parallel");
    }

} // namespace

auto main() -> int
{
    test_linear_bert();
    test_linear_next_bert();
    return 0;
}