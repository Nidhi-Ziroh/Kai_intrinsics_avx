#pragma once

#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <omp.h>
#include <span>
#include <utility>
#include <vector>

enum class padding2d_kind : std::int8_t
{
    same,
    valid
};

template <typename E, basic_layout L>
class Conv2D
{
public:
    using value_type  = E;
    using layout_type = L;

    using matrix_type = tiled::matrix<value_type, layout_type, layout_type>;
    using view_type   = tiled::matrix_view<const value_type, layout_type, layout_type>;

    using error_type = status::error;

    Conv2D(Conv2D&&) noexcept            = default;
    Conv2D& operator=(Conv2D&&) noexcept = default;
    ~Conv2D()                            = default;

    static auto construct(
        matrix_type weights,
        std::size_t input_channels,
        std::size_t kernel_height,
        std::size_t kernel_width,
        std::size_t stride_height    = 1,
        std::size_t stride_width     = 1,
        padding2d_kind padding       = padding2d_kind::same,
        std::vector<value_type> bias = {}) noexcept -> std::expected<Conv2D, error_type>;

    [[nodiscard]] auto apply(
        view_type input_view,
        std::size_t input_height,
        std::size_t input_width,
        matrix_type& output) const noexcept -> std::expected<void, error_type>;

private:
    Conv2D(
        matrix_type weights,
        std::size_t input_channels,
        std::size_t kernel_height,
        std::size_t kernel_width,
        std::size_t stride_height,
        std::size_t stride_width,
        padding2d_kind padding,
        std::vector<value_type> bias) noexcept
        : m_weights(std::move(weights)),
          m_input_channels(input_channels),
          m_kernel_height(kernel_height),
          m_kernel_width(kernel_width),
          m_stride_height(stride_height),
          m_stride_width(stride_width),
          m_padding(padding),
          m_bias(std::move(bias)),
          m_has_bias(!m_bias.empty())
    {
    }

    struct OutputDims
    {
        std::size_t output_height;
        std::size_t output_width;
        std::int64_t pad_top;
        std::int64_t pad_left;
    };

    [[nodiscard]] auto compute_output_dims(std::size_t H, std::size_t W) const noexcept
        -> OutputDims;

    matrix_type m_weights;

    std::size_t m_input_channels{};
    std::size_t m_kernel_height{};
    std::size_t m_kernel_width{};
    std::size_t m_stride_height{};
    std::size_t m_stride_width{};

    padding2d_kind m_padding{};

    std::vector<value_type> m_bias;
    bool m_has_bias{};
};

template <typename E, basic_layout L>
auto Conv2D<E, L>::construct(
    matrix_type weights,
    const std::size_t input_channels,
    const std::size_t kernel_height,
    const std::size_t kernel_width,
    const std::size_t stride_height,
    const std::size_t stride_width,
    const padding2d_kind padding,
    std::vector<value_type> bias) noexcept -> std::expected<Conv2D, error_type>
{
    if (input_channels == 0)
    {
        return error_type::construct(status::error_code::invalid_arguments, "Cin==0");
    }

    if (kernel_height == 0 || kernel_width == 0)
    {
        return error_type::construct(status::error_code::invalid_arguments, "kernel==0");
    }

    if (stride_height == 0 || stride_width == 0)
    {
        return error_type::construct(status::error_code::invalid_arguments, "stride==0");
    }

    const std::size_t Cout  = weights.rows();
    const std::size_t Cin   = input_channels;
    const std::size_t Kflat = kernel_height * kernel_width;

    if (weights.cols() != Cin * Kflat)
    {
        return error_type::construct(
            status::error_code::invalid_dimensions,
            "Conv2D weights must be Cout × (Cin*Kh*Kw)");
    }

    if (!bias.empty() && bias.size() != Cout)
    {
        return error_type::construct(
            status::error_code::invalid_dimensions,
            "Conv2D bias.size() must equal Cout");
    }

    return Conv2D{ std::move(weights), Cin,          kernel_height, kernel_width,
                   stride_height,      stride_width, padding,       std::move(bias) };
}

template <typename E, basic_layout L>
auto Conv2D<E, L>::compute_output_dims(std::size_t H, std::size_t W) const noexcept -> OutputDims
{
    OutputDims dims{};

    if (m_padding == padding2d_kind::valid)
    {
        dims.output_height =
            (H >= m_kernel_height) ? (1 + ((H - m_kernel_height) / m_stride_height)) : 0;

        dims.output_width =
            (W >= m_kernel_width) ? (1 + ((W - m_kernel_width) / m_stride_width)) : 0;

        dims.pad_top  = 0;
        dims.pad_left = 0;
        return dims;
    }

    dims.output_height =
        static_cast<std::size_t>(std::ceil(static_cast<float>(H) / m_stride_height));

    dims.output_width = static_cast<std::size_t>(std::ceil(static_cast<float>(W) / m_stride_width));

    const auto pad_h = ((dims.output_height - 1) * m_stride_height) + m_kernel_height - H;
    const auto pad_w = ((dims.output_width - 1) * m_stride_width) + m_kernel_width - W;

    dims.pad_top  = pad_h / 2;
    dims.pad_left = pad_w / 2;

    return dims;
}

namespace {

    template <typename E, basic_layout L>
    inline auto compute_single_output(
        const typename Conv2D<E, L>::view_type input_view,
        const std::size_t input_height,
        const std::size_t input_width,
        const std::int64_t base_y,
        const std::int64_t base_x,
        const std::size_t input_channels,
        const std::span<const E> weight_row,
        const std::size_t kernel_height,
        const std::size_t kernel_width) noexcept -> E
    {
        const std::size_t kernel_size = kernel_height * kernel_width;

        E sum = static_cast<E>(0);

        const auto ih = static_cast<int64_t>(input_height);
        const auto iw = static_cast<int64_t>(input_width);

        const std::size_t total = input_channels * kernel_size;

        for (std::size_t linear_index = 0; linear_index < total; ++linear_index)
        {
            const std::size_t channel_index = linear_index / kernel_size;
            const std::size_t spatial_index = linear_index % kernel_size;

            const auto ky = static_cast<int64_t>(spatial_index / kernel_width);
            const auto kx = static_cast<int64_t>(spatial_index % kernel_width);

            const int64_t iy = base_y + ky;
            const int64_t ix = base_x + kx;

            if (iy >= 0 && ix >= 0 && iy < ih && ix < iw)
            {
                const std::size_t flat =
                    (static_cast<std::size_t>(iy) * input_width) + static_cast<std::size_t>(ix);

                sum += input_view[channel_index, flat] * weight_row[linear_index];
            }
        }

        return sum;
    }

}

template <typename E, basic_layout L>
auto Conv2D<E, L>::apply(
    view_type input_view,
    const std::size_t input_height,
    const std::size_t input_width,
    matrix_type& output) const noexcept -> std::expected<void, error_type>
{
    if (input_view.rows() != m_input_channels || input_view.cols() != input_height * input_width)
    {
        return error_type::construct(
            status::error_code::invalid_dimensions,
            "Conv2D input must be [Cin × H*W]");
    }

    const auto dims = compute_output_dims(input_height, input_width);

    const std::size_t H_out = dims.output_height;
    const std::size_t W_out = dims.output_width;
    const std::size_t Cout  = m_weights.rows();

    const auto sh = static_cast<int64_t>(m_stride_height);
    const auto sw = static_cast<int64_t>(m_stride_width);

#pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t oy = 0; oy < H_out; ++oy)
    {
        for (std::size_t ox = 0; ox < W_out; ++ox)
        {
            const int64_t base_y = (static_cast<int64_t>(oy) * sh) - dims.pad_top;

            const int64_t base_x = (static_cast<int64_t>(ox) * sw) - dims.pad_left;

            const std::size_t out_flat = (oy * W_out) + ox;

            for (std::size_t oc = 0; oc < Cout; ++oc)
            {
                const std::span<const E> weight_row{ &m_weights[oc, 0], m_weights.cols() };

                E val = compute_single_output<E, L>(
                    input_view,
                    input_height,
                    input_width,
                    base_y,
                    base_x,
                    m_input_channels,
                    weight_row,
                    m_kernel_height,
                    m_kernel_width);

                if (m_has_bias) { val += m_bias[oc]; }

                output[oc, out_flat] = val;
            }
        }
    }

    return {};
}