#include "preprocessing.hpp"
#include "core/error/error.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cmath>
#include <cstddef>
#include <expected>

namespace component {

    auto reorder_image::apply(matrix_type& output, matrix_type& input, std::size_t patch_size) noexcept
        -> std::expected<void, error_type>
    {

        const std::size_t C = input.rows();
        const std::size_t HW = input.cols();
        const auto H = static_cast<std::size_t>(std::sqrt(HW));
        const std::size_t W = H;
        const std::size_t nph = H / patch_size;
        const std::size_t npw = W / patch_size;
        std::size_t dst_idx = 0;

        for (std::size_t pr = 0; pr < nph; ++pr)
        {
            for (std::size_t pc = 0; pc < npw; ++pc)
            {
                for (std::size_t c = 0; c < C; ++c)
                {
                    for (std::size_t y = 0; y < patch_size; ++y)
                    {
                        for (std::size_t x = 0; x < patch_size; ++x)
                        {
                            const std::size_t src_y = (pr * patch_size) + y;

                            const std::size_t src_x = (pc * patch_size) + x;

                            const std::size_t src_idx = (c * (H * W)) + (src_y * W) + src_x;

                            output.data()[dst_idx++] = input.data()[src_idx];
                        }
                    }
                }
            }
        }

        return {};
    }

} // namespace component
