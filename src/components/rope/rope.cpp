#include "rope.hpp"

#include "../config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/kernel/rope.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/multiplication/avx/vec_vec.hpp"
#include "core/utils/conversions.hpp"
#include "rope_config.hpp"

#include <cmath>
#include <cstddef>
#include <expected>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace {
    void swap_negate(std::span<float> out, std::span<const float> in) noexcept
    {

        const auto half = in.size() / 2;
        for (std::size_t i = 0; i < half; ++i)
        {
            out[i]        = -in[i + half];
            out[i + half] = in[i];
        }
    }
}

namespace operations {
    auto rope::construct(
        const configs::model_config& model_config,
        configs::rope_config rope_config,
        const std::size_t N) noexcept -> std::expected<rope, status::error>
    {
        const auto dk                   = model_config.dk();
        const auto rotary_dim           = model_config.rotary_dim();
        constexpr std::size_t kPairSize = 2;

        if (rotary_dim == 0)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "rotary dimension cannot be zero");
        }

        if (rotary_dim % kPairSize != 0)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "rotary dimension must be divisible by 2 (RoPE rotates in pairs)");
        }

        auto sin_mat      = matrix_type::construct(N, rotary_dim);
        auto cos_mat      = matrix_type::construct(N, rotary_dim);
        auto head_sin_res = matrix_type::construct(model_config.num_heads(), rotary_dim);
        auto head_cos_res = matrix_type::construct(model_config.num_heads(), rotary_dim);

        if (auto err = status::check_error(sin_mat, cos_mat, head_sin_res, head_cos_res))
        {
            return err->transform_and_propagate("rope construction failed");
        }

        auto elm = rope{ std::move(rope_config),
                         N,
                         dk,
                         rotary_dim,
                         model_config.num_heads(),
                         std::move(*cos_mat),
                         std::move(*sin_mat),
                         std::move(*head_cos_res),
                         std::move(*head_sin_res) };

        switch (rope_config.rope_type)
        {
        case ropetype::longrope:
            elm.p_init_longrope();
            break;

        case ropetype::phi3_longrope:
            elm.p_init_phi3_longrope();
            break;

        case ropetype::p_init_phi4_longrope:
            elm.p_init_phi4_longrope();
            break;
        
        case ropetype::proportional:
            elm.p_init_proportional();
            break;

        default:
            elm.p_init();
            break;
        }
        return elm;
    }

    void rope::apply(
        basic::matrix_view<__bf16, row_major> mat,
        const std::size_t head,
        std::size_t sequence_number,
        std::size_t rows_to_process) noexcept
    {
        const auto fp32_cos_data = m_head_cos_res.ith_row(head);
        const auto fp32_sin_data = m_head_sin_res.ith_row(head);
        for (std::size_t i = 0; i < rows_to_process; ++i)
        {
            auto row = mat.ith_row(i).subspan(0, m_rotary_dim);

            kernel::apply_rope_half_split(
                row,
                m_cos_mat.ith_row(sequence_number),
                m_sin_mat.ith_row(sequence_number));
            ++sequence_number;
        }
    }

#pragma message("Buggy. To be tested")
    void rope::apply(
        basic::matrix_view<float, row_major> mat,
        const std::size_t head,
        std::size_t sequence_number,
        std::size_t rows_to_process) noexcept
    {
        const auto fp32_cos_data = m_head_cos_res.ith_row(head);
        const auto fp32_sin_data = m_head_sin_res.ith_row(head);
        for (std::size_t i = 0; i < rows_to_process; ++i)
        {
            auto row = mat.ith_row(i).subspan(0, m_rotary_dim);

            kernel::apply_rope_half_split(
                row,
                m_cos_mat.ith_row(sequence_number),
                m_sin_mat.ith_row(sequence_number));
            ++sequence_number;
        }
    }
    void
    rope::apply(std::span<__bf16> mat, const std::size_t head, std::size_t sequence_number) noexcept
    {
        const auto fp32_cos_data = m_head_cos_res.ith_row(head);
        const auto fp32_sin_data = m_head_sin_res.ith_row(head);

        auto row = mat.subspan(0, m_rotary_dim);

        kernel::apply_rope_half_split(
            row,
            m_cos_mat.ith_row(sequence_number),
            m_sin_mat.ith_row(sequence_number));
        ++sequence_number;
    }
    void
    rope::apply(std::span<float> mat, const std::size_t head, std::size_t sequence_number) noexcept
    {
        const auto fp32_cos_data = m_head_cos_res.ith_row(head);
        const auto fp32_sin_data = m_head_sin_res.ith_row(head);

        auto row = mat.subspan(0, m_rotary_dim);

        kernel::apply_rope_half_split(
            row,
            m_cos_mat.ith_row(sequence_number),
            m_sin_mat.ith_row(sequence_number));
        ++sequence_number;
    }

    void rope::p_init() noexcept
    {
        auto cos_mat = m_cos_mat.view();
        auto sin_mat = m_sin_mat.view();
        for (auto i : std::ranges::views::iota(std::size_t{}, m_total_seq_len))
        {
            const auto cos_slice = cos_mat.ith_row(i);
            const auto sin_slice = sin_mat.ith_row(i);
            const auto dk_by_2   = m_dk / 2;
            for (std::size_t j = 0; j < dk_by_2; ++j)
            {
                const auto a       = (-2.0F * static_cast<float>(j)) / static_cast<float>(m_dk);
                const auto theta   = std::pow(m_rope_config.base, a);
                const auto cos_val = std::cos(static_cast<float>(i) * theta);
                const auto sin_val = std::sin(static_cast<float>(i) * theta);
                cos_slice[j] = cos_slice[j + dk_by_2] = cos_val;
                sin_slice[j] = sin_slice[j + dk_by_2] = sin_val;
            }
        }
    }

    void rope::p_init_longrope() noexcept
    {
        const auto orig_max_con =
            static_cast<float>(m_rope_config.original_max_position_embeddings);
        const auto scale = static_cast<float>(m_rope_config.max_position_embeddings) / orig_max_con;
        const float scaling_factor =
            (scale <= 1.0F) ? (1.0F) : std::sqrt(1.0F + (std::log(scale) / std::log(orig_max_con)));
        auto cos_mat = m_cos_mat.view();
        auto sin_mat = m_sin_mat.view();
        for (auto i : std::ranges::views::iota(std::size_t{}, m_total_seq_len))
        {
            const auto cos_slice  = cos_mat.ith_row(i);
            const auto sin_slice  = sin_mat.ith_row(i);
            const auto ext_factor = std::span{ (i > m_rope_config.original_max_position_embeddings)
                                                   ? m_rope_config.long_factor
                                                   : m_rope_config.short_factor };
            const auto dk_by_2    = m_dk / 2;
            for (auto j : std::ranges::views::iota(std::size_t{}, dk_by_2))
            {
                const auto a       = (2.0F * static_cast<float>(j)) / static_cast<float>(m_dk);
                auto theta         = std::pow(m_rope_config.base, a);
                theta              = (1.0F / ext_factor[j]) / static_cast<float>(m_dk);
                const auto cos_val = std::cos(static_cast<float>(i) * theta) * scaling_factor;
                const auto sin_val = std::sin(static_cast<float>(i) * theta) * scaling_factor;
                cos_slice[j] = cos_slice[j + dk_by_2] = cos_val;
                sin_slice[j] = sin_slice[j + dk_by_2] = sin_val;
            }
        }
    }

    void rope::p_init_phi3_longrope() noexcept
    {
        auto cos_mat = m_cos_mat.view();
        auto sin_mat = m_sin_mat.view();

        const auto ext_factor =
            std::span{ (m_total_seq_len > m_rope_config.original_max_position_embeddings)
                           ? m_rope_config.long_factor
                           : m_rope_config.short_factor };
        const auto dk_by_2 = m_dk / 2;
        std::vector<float> theta(dk_by_2);
        for (auto i : std::ranges::views::iota(std::size_t{}, dk_by_2))
        {
            auto inv_freq_shape = (2.0F * static_cast<float>(i)) / static_cast<float>(m_dk);
            theta[i] = 1.0F / (std::pow(m_rope_config.base, inv_freq_shape) * ext_factor[i]);
        }

        const auto orig_max_con =
            static_cast<float>(m_rope_config.original_max_position_embeddings);
        const auto scale = static_cast<float>(m_rope_config.max_position_embeddings) / orig_max_con;
        const float scaling_factor =
            (scale <= 1.0F) ? (1.0F) : std::sqrt(1.0F + (std::log(scale) / std::log(orig_max_con)));
        for (auto i : std::ranges::views::iota(std::size_t{}, m_total_seq_len))
        {
            const auto cos_slice = cos_mat.ith_row(i);
            const auto sin_slice = sin_mat.ith_row(i);
            for (auto j : std::ranges::views::iota(std::size_t{}, dk_by_2))
            {
                auto theta_val     = theta[j];
                const auto cos_val = std::cos(static_cast<float>(i) * theta_val) * scaling_factor;
                const auto sin_val = std::sin(static_cast<float>(i) * theta_val) * scaling_factor;
                cos_slice[j] = cos_slice[j + dk_by_2] = cos_val;
                sin_slice[j] = sin_slice[j + dk_by_2] = sin_val;
            }
        }
    }

    void rope::p_init_phi4_longrope() noexcept
    {
        auto cos_mat = m_cos_mat.view();
        auto sin_mat = m_sin_mat.view();

        const auto ext_factor =
            std::span{ (m_total_seq_len > m_rope_config.original_max_position_embeddings)
                           ? m_rope_config.long_factor
                           : m_rope_config.short_factor };
        const auto head_d         = m_rotary_dim;
        const std::size_t dk_by_2 = m_rotary_dim / 2;

        std::vector<float> theta(dk_by_2);
        for (auto i : std::ranges::views::iota(std::size_t{}, dk_by_2))
        {
            auto inv_freq_shape = (2.0F * static_cast<float>(i)) / static_cast<float>(head_d);
            theta[i] = 1.0F / (std::pow(m_rope_config.base, inv_freq_shape) * ext_factor[i]);
        }

        const auto orig_max_con =
            static_cast<float>(m_rope_config.original_max_position_embeddings);
        const auto scale = static_cast<float>(m_rope_config.max_position_embeddings) / orig_max_con;
        const float scaling_factor =
            (scale <= 1.0F) ? (1.0F) : std::sqrt(1.0F + (std::log(scale) / std::log(orig_max_con)));

        for (auto i : std::ranges::views::iota(std::size_t{}, m_total_seq_len))
        {

            const auto cos_slice = cos_mat.ith_row(i);
            const auto sin_slice = sin_mat.ith_row(i);

            for (auto j : std::ranges::views::iota(std::size_t{}, dk_by_2))
            {
                auto theta_val     = theta[j];
                const auto cos_val = std::cos(static_cast<float>(i) * theta_val) * scaling_factor;
                const auto sin_val = std::sin(static_cast<float>(i) * theta_val) * scaling_factor;
                cos_slice[j] = cos_slice[j + dk_by_2] = cos_val;
                sin_slice[j] = sin_slice[j + dk_by_2] = sin_val;
            }
        }
    }
    void rope::p_init_proportional() noexcept
    {
        auto cos_mat          = m_cos_mat.view();
        auto sin_mat          = m_sin_mat.view();
        const auto dk_by_2    = m_dk / 2;
        const auto rope_pairs = static_cast<std::size_t>(
            m_rope_config.proportional_rotary_factor * static_cast<float>(m_dk) / 2.0F);
 
        for (auto i : std::ranges::views::iota(std::size_t{}, m_total_seq_len))
        {
            const auto cos_slice = cos_mat.ith_row(i);
            const auto sin_slice = sin_mat.ith_row(i);
            for (std::size_t j = 0; j < dk_by_2; ++j)
            {
                float cos_val = 1.0F; // zero frequency: pair passes through unchanged
                float sin_val = 0.0F;
                if (j < rope_pairs)
                {
                    const auto a     = (-2.0F * static_cast<float>(j)) / static_cast<float>(m_dk);
                    const auto theta = std::pow(m_rope_config.base, a);
                    cos_val          = std::cos(static_cast<float>(i) * theta);
                    sin_val          = std::sin(static_cast<float>(i) * theta);
                }
                cos_slice[j] = cos_slice[j + dk_by_2] = cos_val;
                sin_slice[j] = sin_slice[j + dk_by_2] = sin_val;
            }
        }
    }

} // namespace operations