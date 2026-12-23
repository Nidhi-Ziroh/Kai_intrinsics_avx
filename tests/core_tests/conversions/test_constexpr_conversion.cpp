#include "core/utils/constexpr_conversions.hpp"

#ifndef __clang__
    #include "core/utils/data_types.hpp"

    #include <algorithm>
    #include <array>
    #include <ranges>
#endif

#include <cstdlib>

namespace {
    constexpr auto test_constexpr_conversion() noexcept -> bool
    {
#ifndef __clang__
        static constexpr std::array data = {
            0.0BF16,      -0.0BF16,    1.0BF16,     -1.0BF16,     2.0BF16,      -2.0BF16,
            0.5BF16,      -0.5BF16,    0.25BF16,    -0.25BF16,    1.25BF16,     -1.25BF16,
            1.5BF16,      -1.5BF16,    1.75BF16,    -1.75BF16,    2.5BF16,      -2.5BF16,
            4.0BF16,      -4.0BF16,    8.0BF16,     -8.0BF16,     16.0BF16,     -16.0BF16,
            32.0BF16,     -32.0BF16,   64.0BF16,    -64.0BF16,    128.0BF16,    -128.0BF16,
            256.0BF16,    -256.0BF16,  1024.0BF16,  2048.0BF16,   4096.0BF16,   8192.0BF16,
            16384.0BF16,  32768.0BF16, 65536.0BF16, 131072.0BF16, 262144.0BF16, 524288.0BF16,
            1048576.0BF16
        };

        static constexpr auto fp32_data = bf16_to_fp32(data);
        static constexpr auto bf16_data = fp32_to_bf16(fp32_data);

        for (auto&& [x, x_fp32] : std::ranges::views::zip(data, fp32_data))
        {
            const auto x_bf16 = fp32_to_bf16(x_fp32);
            if (x != x_bf16) { return false; }
        }

        for (auto&& [x, x_bf16] : std::ranges::views::zip(data, bf16_data))
        {
            if (x != x_bf16) { return false; }
        }
#endif
        return true;
    }
}

int main()
{
    static_assert(bf16_to_fp32(fp32_to_bf16(1.0F)) == 1.0F);
    static_assert(bf16_to_fp32(fp32_to_bf16(2.0F)) == 2.0F);
    static_assert(bf16_to_fp32(fp32_to_bf16(0.5F)) == 0.5F);
    static_assert(bf16_to_fp32(fp32_to_bf16(128.0F)) == 128.0F);
    static_assert(test_constexpr_conversion());
    return EXIT_SUCCESS;
}