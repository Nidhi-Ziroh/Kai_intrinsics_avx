#pragma once

#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include <cmath>
#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

namespace component {
    class whisper_conv1d
    {
    public:
        static auto
        construct(tiled::matrix<__bf16, row_major, row_major> weight, std::vector<__bf16> bias)
            -> std::expected<whisper_conv1d, status::error>;

        //! ONLY Works for kernel size : 3 , Stride = 1 or 2 and Padding = 1.
        //! For Rest Need to Implemented.
#pragma message("TODO: Need to optimize it")
        auto apply(
            basic::matrix_view<__bf16, row_major> output,
            basic::matrix_view<__bf16, row_major> input,
            std::size_t stride,
            std::size_t padding) -> std::expected<void, status::error>;

    private:
        auto p_apply(
            basic::matrix_view<__bf16, row_major> input,
            std::size_t idx,
            std::size_t stride,
            std::size_t padding,
            basic::matrix_view<__bf16, row_major> output) -> std::expected<void, status::error>;

        explicit whisper_conv1d(
            tiled::matrix<__bf16, row_major, row_major> weight,
            std::vector<__bf16> bias) noexcept
            : m_weight{ std::move(weight) }, m_bias{ std::move(bias) }
        {
        }

        tiled::matrix<__bf16, row_major, row_major> m_weight;
        std::vector<__bf16> m_bias;
    };
} // namespace component
