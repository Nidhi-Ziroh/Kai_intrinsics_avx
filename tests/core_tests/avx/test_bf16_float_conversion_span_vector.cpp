#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/span_vector.hpp"

#include <bit>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <immintrin.h>
#include <numeric>
#include <print>
#include <ranges>
#include <span>
#include <vector>

namespace {
    void bf16_to_fp32(span_vector<__bf16>& bf16_arr, std::span<float> fp32_arr) noexcept
    {
        static constexpr std::size_t WIDTH = 16;
        for (std::size_t ci = 0; ci < bf16_arr.chunk_count(); ++ci)
        {
            const auto chunk      = bf16_arr.chunk(ci);
            const auto chunk_size = chunk.size();
            for (std::size_t i = 0; i < chunk_size; i += WIDTH)
            {
                // clang-format off
            // NOLINTNEXTLINE
            const __m256i bf16_chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&chunk[i]));
            const __m512  fp32_chunk = _mm512_cvtpbh_ps(std::bit_cast<__m256bh>(bf16_chunk));
                // clang-format on
                const auto index = (ci * chunk_size) + i;
                _mm512_storeu_ps(&fp32_arr[index], fp32_chunk);
            }
        }
    }

    void fp32_to_bf16(std::span<float> fp32_arr, span_vector<__bf16>& bf16_arr) noexcept
    {
        static constexpr std::size_t WIDTH = 16;
        for (std::size_t ci = 0; ci < bf16_arr.chunk_count(); ++ci)
        {
            const auto chunk      = bf16_arr.chunk(ci);
            const auto chunk_size = chunk.size();
            for (std::size_t i = 0; i < chunk_size; i += WIDTH)
            {
                const auto index          = (ci * chunk_size) + i;
                const __m512 fp32_chunk   = _mm512_loadu_ps(&fp32_arr[index]);
                const __m256bh bf16_chunk = _mm512_cvtneps_pbh(fp32_chunk);
                _mm256_storeu_epi16(&chunk[i], std::bit_cast<__m256i>(bf16_chunk));
            }
        }
    }

    [[maybe_unused]]
    void test_span_vector_conversion_bf16_to_fp32() noexcept
    {
        using value_type                   = __bf16;
        using result_type                  = float;
        static constexpr std::size_t inner = 16;
        static constexpr std::size_t outer = inner * 2;
        auto tm =
            *tiled::matrix<value_type, row_major, row_major>::construct(outer, outer, inner, inner);
        fill_mat(tm);
        print_matrix(tm);
        auto bf16_data = tm.ith_row(2);
        auto fp32_data = std::vector<result_type>(bf16_data.size());
        bf16_to_fp32(bf16_data, fp32_data);
        for (auto i : std::ranges::views::iota(std::size_t{}, bf16_data.size()))
        {
            std::print("{} ", _mm_cvtsbh_ss(bf16_data[i]));
        }
        std::println();
        print_array(fp32_data);
    }

    [[maybe_unused]]
    void test_span_vector_conversion_fp32_to_bf16() noexcept
    {
        using value_type                   = __bf16;
        using result_type                  = float;
        static constexpr std::size_t inner = 16;
        static constexpr std::size_t outer = inner * 2;
        auto tm =
            *tiled::matrix<value_type, row_major, row_major>::construct(outer, outer, inner, inner);
        print_matrix(tm);
        auto bf16_data = tm.ith_row(2);
        auto fp32_data = std::vector<result_type>(bf16_data.size());
        std::ranges::iota(fp32_data, 1);
        fp32_to_bf16(fp32_data, bf16_data);
        print_array(fp32_data);
        for (auto i : std::ranges::views::iota(std::size_t{}, bf16_data.size()))
        {
            std::print("{} ", _mm_cvtsbh_ss(bf16_data[i]));
        }
        std::println();
    }
} // namespace

int main() { return EXIT_SUCCESS; }