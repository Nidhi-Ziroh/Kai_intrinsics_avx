#include "relative_position_encoding.hpp"
#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ranges>
#include <utility>
#include <vector>

namespace component {

    relative_position_bias::relative_position_bias(
        relative_position_config config,
        std::size_t heads) noexcept
        : m_config(config), m_heads(heads)
    {
    }

    auto relative_position_bias::construct(
        const configs::model_config& model_config,
        const relative_position_config& config)
        -> std::expected<relative_position_bias, status::error>
    {
        const auto heads = model_config.num_heads();

        if (heads == 0)
        {
            return status::error::construct(
                status::error_code::invalid_arguments,
                "num_heads cannot be zero");
        }

        if (config.num_buckets <= 0 || config.seq_len == 0)
        {
            return status::error::construct(
                status::error_code::invalid_arguments,
                "invalid relative position config");
        }

        return relative_position_bias{ config, heads };
    }

    auto relative_position_bias::compute(const matrix_float_type& weight_matrix)
        -> std::expected<std::vector<matrix_float_type>, status::error>
    {
        if (weight_matrix.rows() != m_config.num_buckets || weight_matrix.cols() != m_heads)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "weight matrix shape mismatch");
        }

        auto index = build_index_matrix();
        if (!index)
        {
            return status::error::construct(
                status::error_code::invalid_operation,
                "Invalid index matrix.");
        }

        auto bucket = build_bucket_matrix(*index);
        if (!bucket)
        {
            return status::error::construct(
                status::error_code::invalid_operation,
                "Invalid bucket matrix.");
        }

        return build_head_matrices(*bucket, weight_matrix);
    }

    auto component::relative_position_bias::build_index_matrix()
        -> std::expected<matrix_type, status::error>
    {
        auto mat_exp = matrix_type::construct(m_config.seq_len, m_config.seq_len);

        if (!mat_exp)
        {
            return status::error::construct(
                status::error_code::invalid_arguments,
                "index alloc failed");
        }

        auto mat = std::move(*mat_exp);

        for (auto i : std::ranges::views::iota(std::size_t{}, m_config.seq_len))
        {
            for (auto j : std::ranges::views::iota(std::size_t{}, m_config.seq_len))
            {
                mat[i, j] = static_cast<int>(j) - static_cast<int>(i);
            }
        }

        return mat;
    }

    auto component::relative_position_bias::compute_bucket(std::int32_t relative_position) const
        -> std::int32_t
    {
        std::int32_t num_buckets = m_config.num_buckets;
        std::int32_t result      = 0;

        if (m_config.bidirectional)
        {
            num_buckets /= 2;
            if (relative_position > 0) { result += num_buckets; }
            relative_position = std::abs(relative_position);
        }
        else
        {
            relative_position = -std::min(relative_position, 0);
        }

        const std::int32_t max_exact = num_buckets / 2;

        if (relative_position < max_exact) { result += relative_position; }
        else
        {
            auto rel_pos = static_cast<double>(relative_position);
            auto m_exact = static_cast<double>(max_exact);

            double const scale = std::log(rel_pos / m_exact) /
                                 std::log(static_cast<float>(m_config.max_distance) / m_exact);

            std::int32_t large = max_exact + static_cast<std::int32_t>(
                                                 std::floor(scale * (num_buckets - max_exact)));

            large = std::clamp(large, max_exact, num_buckets - 1);

            result += large;
        }

        return result;
    }

    auto component::relative_position_bias::build_bucket_matrix(const matrix_type& index)
        -> std::expected<matrix_type, status::error>
    {
        auto mat_exp = matrix_type::construct(m_config.seq_len, m_config.seq_len);

        if (!mat_exp)
        {
            return status::error::construct(
                status::error_code::invalid_arguments,
                "bucket alloc failed");
        }

        auto mat = std::move(*mat_exp);

        for (std::size_t i = 0; i < m_config.seq_len; ++i)
        {
            for (std::size_t j = 0; j < m_config.seq_len; ++j)
            {
                mat[i, j] = compute_bucket(index[i, j]);
            }
        }

        return mat;
    }

    auto component::relative_position_bias::build_head_matrices(
        const matrix_type& bucket,
        const matrix_float_type& weight_matrix)
        -> std::expected<std::vector<matrix_float_type>, status::error>
    {
        std::vector<basic::matrix<__bf16, row_major>> head_matrices;
        head_matrices.reserve(m_heads);

        for (std::size_t h = 0; h < m_heads; ++h)
        {
            auto mat_exp = matrix_float_type::construct(m_config.seq_len, m_config.seq_len);

            if (!mat_exp)
            {
                return status::error::construct(
                    status::error_code::invalid_arguments,
                    "head alloc failed");
            }

            auto mat = std::move(*mat_exp);

            for (std::size_t i = 0; i < m_config.seq_len; ++i)
            {
                for (std::size_t j = 0; j < m_config.seq_len; ++j)
                {
                    auto bucket_id = bucket[i, j];
                    mat[i, j]      = weight_matrix[bucket_id, h];
                }
            }

            head_matrices.push_back(std::move(mat));
        }

        return head_matrices;
    }

} // namespace component