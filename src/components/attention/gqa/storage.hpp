#pragma once

#include "../../config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "qkv.hpp"

#include <cstddef>
#include <expected>
#include <utility>

namespace support {
    struct gqa_storage
    {
        using value_type         = __bf16;
        using matrix_type        = basic::matrix<value_type, row_major>;
        using output_matrix_type = tiled::matrix<value_type, row_major, row_major>;

        output_matrix_type q;
        output_matrix_type k;
        output_matrix_type kt;
        output_matrix_type v;

        matrix_type wo;
        output_matrix_type attn_output;
        matrix_type output;

        support::qkv_container qkv_wts;

        gqa_storage(
            output_matrix_type q,
            output_matrix_type k,
            output_matrix_type kt,
            output_matrix_type v,
            matrix_type wo,
            output_matrix_type attn_output,
            matrix_type output,
            support::qkv_container qkv_wts) noexcept
            : q(std::move(q)),
              k(std::move(k)),
              kt(std::move(kt)),
              v(std::move(v)),
              wo(std::move(wo)),
              attn_output(std::move(attn_output)),
              output(std::move(output)),
              qkv_wts(std::move(qkv_wts))
        {
        }

        static auto construct(
            const configs::model_config& model_config,
            basic::matrix<value_type, row_major> q,
            basic::matrix<value_type, row_major> k,
            basic::matrix<value_type, row_major> v,
            basic::matrix<value_type, row_major> o,
            const std::size_t seq_len) noexcept -> std::expected<gqa_storage, status::error>
        {
            auto qkv_wts_ = support::qkv_container::construct(
                model_config,
                std::move(q),
                std::move(k),
                std::move(v),
                std::move(o));
            return construct(model_config, seq_len, std::move(qkv_wts_));
        }

        static auto construct(
            const configs::model_config& model_config,
            const std::size_t seq_len,
            support::qkv_container qkv_wts) noexcept -> std::expected<gqa_storage, status::error>
        {
            auto q_ = output_matrix_type::construct(
                model_config.seq_len(),
                model_config.vector_dim(),
                model_config.seq_len(),
                model_config.dk()); // dk is the full vocabulary
            auto k_ = output_matrix_type::construct(
                model_config.seq_len(),
                model_config.dk() * model_config.num_kv_heads(),
                seq_len,
                model_config.dk());
            auto kt_ = output_matrix_type::construct(
                model_config.dk() * model_config.num_kv_heads(),
                model_config.seq_len(),
                model_config.dk(),
                seq_len);
            auto v_ = output_matrix_type::construct(
                model_config.seq_len(),
                model_config.dk() * model_config.num_kv_heads(),
                seq_len,
                model_config.dk());
            auto wo_ = matrix_type::construct(model_config.vector_dim(), model_config.vector_dim());
            auto attn_out_ = output_matrix_type::construct(
                seq_len,
                model_config.num_heads() * model_config.dk(),
                seq_len,
                model_config.dk() * model_config.num_heads(),
                seq_len,
                model_config.dk());
            auto out_ = matrix_type::construct(seq_len, model_config.vector_dim());

            if (auto err = status::check_error(q_, k_, v_, wo_, out_)) { return err->propagate(); }
            // clang-format off
            return gqa_storage{ std::move(*q_),
                                std::move(*k_),  
                                std::move(*kt_),
                                std::move(*v_),
                                std::move(*wo_),
                                std::move(*attn_out_),
                                std::move(*out_),
                                std::move(qkv_wts) };
            // clang-format on
        }
    };
}