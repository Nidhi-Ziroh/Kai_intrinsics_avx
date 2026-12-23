#pragma once

#include "../config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "rope_config.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <utility>

namespace operations {
    class rope
    {
    public:
        using value_type  = float;
        using matrix_type = basic::matrix<float, row_major>;

        static auto construct(
            const configs::model_config& model_config,
            configs::rope_config rope_config,
            std::size_t batch_size) noexcept -> std::expected<rope, status::error>;

        void apply(
            basic::matrix_view<__bf16, row_major> mat,
            std::size_t head,
            std::size_t sequence_number,
            std::size_t rows_to_process) noexcept;
        void apply(
            basic::matrix_view<float, row_major> mat,
            std::size_t head,
            std::size_t sequence_number,
            std::size_t rows_to_process) noexcept;
        void apply(std::span<__bf16> mat, std::size_t head, std::size_t sequence_number) noexcept;
        void apply(std::span<float> mat, std::size_t head, std::size_t sequence_number) noexcept;

    private:
        explicit rope(
            configs::rope_config rope_config,
            std::size_t total_seq_len,
            std::size_t dk,
            std::size_t rotary_dim,
            std::size_t heads_cnt,
            matrix_type cos_mat,
            matrix_type sin_mat,
            matrix_type head_cos_res,
            matrix_type head_sin_res) noexcept
            : m_rope_config(std::move(rope_config)),
              m_total_seq_len(total_seq_len),
              m_dk(dk),
              m_rotary_dim(rotary_dim),
              m_heads_cnt(heads_cnt),
              m_cos_mat(std::move(cos_mat)),
              m_sin_mat(std::move(sin_mat)),
              m_head_cos_res(std::move(head_cos_res)),
              m_head_sin_res(std::move(head_sin_res))
        {
        }

        void p_init() noexcept;
        void p_init_longrope() noexcept;
        void p_init_phi3_longrope() noexcept;
        void p_init_phi4_longrope() noexcept;
        void p_init_proportional() noexcept;

        configs::rope_config m_rope_config;

        std::size_t m_total_seq_len;
        std::size_t m_dk;
        std::size_t m_rotary_dim;

        std::size_t m_heads_cnt;

        matrix_type m_cos_mat;
        matrix_type m_sin_mat;

        matrix_type m_head_cos_res;
        matrix_type m_head_sin_res;
    };
} // namespace operations