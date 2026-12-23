#include "conv1d.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/multiplication/avx/vec_vec.hpp"
#include "core/simd/dispatcher.hpp"

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

namespace component {

    auto component::whisper_conv1d::construct(
        tiled::matrix<__bf16, row_major, row_major> weight,
        std::vector<__bf16> bias) -> std::expected<whisper_conv1d, status::error>
    {
        return whisper_conv1d{ std::move(weight), std::move(bias) };
    }

    auto whisper_conv1d::apply(
        basic::matrix_view<__bf16, row_major> output,
        basic::matrix_view<__bf16, row_major> input,
        std::size_t stride,
        std::size_t padding) -> std::expected<void, status::error>
    {
        const std::size_t rows =
            ((input.rows() + (2 * padding) - (m_weight.tile_rows() - 1) - 1) / stride) + 1;
        const std::size_t cols = m_weight.horizontal_tiles();

        if (output.rows() != rows || output.cols() != m_weight.horizontal_tiles())
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "Invalid Dimensions");
        }

#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < m_weight.horizontal_tiles(); ++i)
        {
            p_apply(input, i, stride, padding, output);
        }
        return {};
    }

    auto whisper_conv1d::p_apply(
        basic::matrix_view<__bf16, row_major> input,
        std::size_t idx,
        std::size_t stride,
        std::size_t padding,
        basic::matrix_view<__bf16, row_major> output) -> std::expected<void, status::error>
    {
        auto kernel_mat              = m_weight.tile(idx, 0);
        const std::size_t input_rows = input.rows();
        std::size_t row              = 0;
        std::size_t out_row          = 0;

        auto zero_t            = avx::vec_dot(input.ith_row(row), kernel_mat.ith_row(1));
        auto zero_t_plus_one   = avx::vec_dot(input.ith_row(row + 1), kernel_mat.ith_row(2));
        output[out_row++, idx] = simd::dispatch::default_bf16_ops::scalar_to_bf16(
            zero_t + zero_t_plus_one + m_bias[idx]);

        row = stride - padding;
        for (; row + 2 < input_rows; row += stride)
        {
            auto t_minus_one       = avx::vec_dot(input.ith_row(row), kernel_mat.ith_row(0));
            auto t                 = avx::vec_dot(input.ith_row(row + 1), kernel_mat.ith_row(1));
            auto t_plus_one        = avx::vec_dot(input.ith_row(row + 2), kernel_mat.ith_row(2));
            output[out_row++, idx] = simd::dispatch::default_bf16_ops::scalar_to_bf16(
                t_minus_one + t + t_plus_one + m_bias[idx]);
        }
        if (row == input_rows - 2)
        {
            auto last_t_minus_one  = avx::vec_dot(input.ith_row(row), kernel_mat.ith_row(0));
            auto last_t            = avx::vec_dot(input.ith_row(row + 1), kernel_mat.ith_row(1));
            output[out_row++, idx] = simd::dispatch::default_bf16_ops::scalar_to_bf16(
                last_t_minus_one + last_t + m_bias[idx]);
        }
        return {};
    }

}
