#pragma once

#include "../config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

namespace component {

    struct relative_position_config
    {
        std::size_t seq_len{};
        std::int32_t num_buckets{};
        std::int32_t max_distance{};
        bool bidirectional{ true };
    };

    class relative_position_bias
    {
    public:
        using value_type        = std::int32_t;
        using matrix_type       = basic::matrix<value_type, row_major>;
        using matrix_float_type = basic::matrix<__bf16, row_major>;

        static auto
        construct(const configs::model_config& model_config, const relative_position_config& config)
            -> std::expected<relative_position_bias, status::error>;

        auto compute(const matrix_float_type& weight_matrix)
            -> std::expected<std::vector<matrix_float_type>, status::error>;

    private:
        explicit relative_position_bias(
            relative_position_config config,
            std::size_t heads) noexcept;

        auto compute_bucket(std::int32_t relative_position) const -> std::int32_t;

        auto build_index_matrix() -> std::expected<matrix_type, status::error>;

        auto build_bucket_matrix(const matrix_type& index_matrix)
            -> std::expected<matrix_type, status::error>;

        auto build_head_matrices(const matrix_type& bucket, const matrix_float_type& weight)
            -> std::expected<std::vector<matrix_float_type>, status::error>;

        relative_position_config m_config;
        std::size_t m_heads;
    };

} // namespace component