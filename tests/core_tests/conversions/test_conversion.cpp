#include "core/utils/constexpr_conversions.hpp"
#include "core/utils/data_types.hpp"
#include "core/utils/random.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <ranges>
#include <vector>

namespace {
    auto test1() noexcept -> bool
    {
        static constexpr std::size_t size = 1259;
        std::vector<bf16> data(size);
        std::vector<bf16> bf16_data(size);
        std::vector<fp32> fp32_data(size);

        fill_random<bf16>(data);

        bf16_to_fp32(data, fp32_data);
        fp32_to_bf16(fp32_data, bf16_data);

        for (auto&& [x, x_fp32] : std::ranges::views::zip(data, fp32_data))
        {
            const auto x_bf16 = fp32_to_bf16(x_fp32);
            if (x != x_bf16) { return false; }
        }

        for (auto&& [x, x_bf16] : std::ranges::views::zip(data, bf16_data))
        {
            if (x != x_bf16) { return false; }
        }

        return true;
    }

    auto test2() noexcept -> bool
    {
        static constexpr std::size_t size = 1259;
        std::vector<fp32> fp32_data(size);
        std::vector<bf16> bf16_data(size);

        fill_random<fp32>(fp32_data);

        fp32_to_bf16(fp32_data, bf16_data);

        return std::ranges::all_of(
            std::ranges::views::zip(bf16_data, fp32_data),
            [](const auto& data) noexcept -> bool
            {
                const auto& [x_bf16, x_fp32] = data;
                const auto val               = fp32_to_bf16(x_fp32);
                return val == x_bf16;
            });
    }
} // namespace

int main()
{
    if (!test1() or !test2()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}