#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <limits>
#include <print>

namespace {
    template <matrix_kind M>
    auto check_masking(const M& mat) noexcept -> bool
    {
        const auto [rows, cols] = mat.dims();

        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j)
            {
                const auto actual = mat[i, j];
                if (i >= j)
                {
                    const auto expected = (i * cols) + j + 1;
                    if (actual != static_cast<typename M::value_type>(expected)) { return false; }
                } else {
                    auto expected = -std::numeric_limits<typename M::value_type>::infinity();
                    if constexpr (std::is_same_v<typename M::value_type, __bf16>)
                    {
                        expected = _mm_cvtness_sbh(-std::numeric_limits<float>::infinity());
                    }
                    if (actual != expected) { return false; }
                }
            }
        }
        return true;
    }

    auto check_causal_on_basic_row_major_mat() noexcept -> bool
    {
        auto input = *basic::matrix<__bf16, row_major>::construct(4, 5);
        fill_mat(input);
        causal_masking(input, input.rows());
        return check_masking(input);
    }

    auto check_causal_on_basic_float_row_major_mat() noexcept -> bool
    {
        auto input = *basic::matrix<float, row_major>::construct(4, 5);
        fill_mat(input);
        causal_masking(input, input.rows());
        return check_masking(input);
    }

    auto check_causal_on_basic_int32_t_row_major_mat() noexcept -> bool
    {
        auto input = *basic::matrix<std::int32_t, row_major>::construct(4, 5);
        fill_mat(input);
        causal_masking(input, input.rows());
        return check_masking(input);
    }

    auto check_causal_on_basic_int8_t_row_major_mat() noexcept -> bool
    {
        auto input = *basic::matrix<std::int8_t, row_major>::construct(4, 5);
        fill_mat(input);
        causal_masking(input, input.rows());
        return check_masking(input);
    }

    auto check_causal_on_tiled_row_major_mat() noexcept -> bool
    {
        auto input = *tiled::matrix<__bf16, row_major, row_major>::construct(4, 4, 2, 2);
        fill_mat(input);
        causal_masking(input, input.rows());
        return check_masking(input);
    }

} // namespace
auto main() -> int
{
    if (!check_causal_on_basic_row_major_mat())
    {
        std::println("{} Failed", "check_causal_on_basic_row_major_mat");
        return EXIT_FAILURE;
    }
    if (!check_causal_on_basic_int32_t_row_major_mat())
    {
        std::println("{} Failed", "check_causal_on_basic_int32_t_row_major_mat");
        return EXIT_FAILURE;
    }
    if (!check_causal_on_basic_int8_t_row_major_mat())
    {
        std::println("{} Failed", "check_causal_on_basic_int8_t_row_major_mat");
        return EXIT_FAILURE;
    }
    if (!check_causal_on_basic_float_row_major_mat())
    {
        std::println("{} Failed", "check_causal_on_basic_float_row_major_mat");
        return EXIT_FAILURE;
    }
    if (!check_causal_on_tiled_row_major_mat())
    {
        std::println("{} Failed", "check_causal_on_tiled_row_major_mat");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}