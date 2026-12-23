#include "mean_pool.hpp"

#include "core/kernel/elementwise.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace component {

    auto mean_pooling::forward(
        std::vector<tiled_type>& last_hidden_state,
        std::size_t seq_len) noexcept -> basic::matrix<float, row_major>
    {
        const std::size_t hidden_dim = last_hidden_state[0].cols();

        std::vector<float> sum(hidden_dim, 0.0F);
        std::vector<float> token_fp32(hidden_dim);

        std::size_t tokens_counted = 0;

        for (auto& partition : last_hidden_state)
        {
            auto part_view = partition.view();

            for (std::size_t tok = 0; tok < partition.rows() && tokens_counted < seq_len;
                 ++tok, ++tokens_counted)
            {
                auto token_row = part_view.ith_row(tok);

                for (std::size_t c = 0; c < token_row.chunk_count(); ++c)
                {
                    auto chunk            = token_row.chunk(c);
                    std::size_t const off = c * token_row.chunk_size();

                    kernel::bf16_to_fp32(
                        chunk,
                        std::span<float>(token_fp32).subspan(off, chunk.size()));
                }

                kernel::accumulate(std::span<float>(sum), std::span<const float>(token_fp32));
            }
        }

        const float inv_count = 1.0F / static_cast<float>(tokens_counted);
        kernel::scale_parallel(std::span<float>(sum), inv_count);

        return *basic::matrix<float, row_major>::construct_from(sum, 1, hidden_dim);
    }

} // namespace component
