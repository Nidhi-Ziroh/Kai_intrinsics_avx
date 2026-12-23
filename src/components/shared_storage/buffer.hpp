#pragma once

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/logger.hpp"
#include "core/utils/utils.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/partitions.hpp"

#include "core/simd/dispatcher.hpp"
#include <algorithm>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace buffer {
    struct io_buffer
    {
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;

        std::vector<matrix_type> buffer1;
        std::vector<matrix_type> buffer2;

        static auto construct() noexcept -> std::expected<io_buffer, status::error>;

        explicit io_buffer(std::vector<matrix_type> matrix_ix, std::vector<matrix_type> matrix_iy)
            : buffer1(std::move(matrix_ix)), buffer2(std::move(matrix_iy))
        {
        }

        auto resize_for_next_token_generation(std::size_t rows = 1)
            -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

        auto validate() const noexcept -> bool;
    };

    struct rms_buffer
    {
        using value_type  = __bf16;
        using matrix_type = tiled::row_row_major_numa_bf16;

        matrix_type rms_result;

        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<rms_buffer, status::error>
        {
            auto rms_res_ = matrix_type::construct(
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::node_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N,
                model_planner::partition::core_tiling::sz_x_row_M,
                model_planner::partition::node_tiling::sz_x_col_N);
            if (auto err = status::check_error(rms_res_)) { return err->propagate(); }

            auto buf = rms_buffer(std::move(*rms_res_));
#ifndef NDEBUG
            buf.validate();
#endif
            return buf;
        }

        explicit rms_buffer(matrix_type rms_out)
            : rms_result(std::move(rms_out))
        {
        }

        auto resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(rms_result.update_row_size(1, 1)))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto reset(configs::model_config& config) -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(rms_result.update_row_size(
                    model_planner::partition::node_tiling::sz_x_row_M,
                    model_planner::partition::core_tiling::sz_x_row_M)))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto validate() const noexcept -> bool
        {
            const bool ok = rms_result.rows() > 0 && rms_result.cols() > 0;
#ifndef NDEBUG
            std::println(
                "[rms_buffer] rms_result {}x{} (tile {}x{})",
                rms_result.rows(),
                rms_result.cols(),
                rms_result.tile_rows(),
                rms_result.tile_cols());
            std::println("[rms_buffer] validation {}", ok ? "PASSED" : "FAILED");
#endif
            return ok;
        }
    };

    struct gqa_buffer
    {
        using value_type               = __bf16;
        using result_type_matmul       = float;
        using matrix_type              = tiled::row_row_major_numa_bf16;
        using matrix_type_result       = tiled::row_row_major_numa_fp32;
        using basic_matrix_type        = basic::row_major_numa_bf16;
        using basic_matrix_type_result = basic::row_major_numa_fp32;

        std::vector<matrix_type> Q_out;
        std::vector<matrix_type_result> Q_out_intermediate;

        std::vector<matrix_type> QkTV_out;

        std::vector<matrix_type> K_out;
        std::vector<matrix_type_result> K_out_intermediate;

        std::vector<matrix_type> QkT_out;
        std::vector<matrix_type_result> QkT_out_intermediate;
        std::vector<basic_matrix_type> QKT_out_vec;
        std::vector<basic_matrix_type_result> QKT_out_intermediate_vec;

        std::vector<matrix_type> V_out;
        std::vector<matrix_type_result> V_out_intermediate;

        std::vector<matrix_type_result> wo_out_intermediate;

        // Per thread private fp32 partial buffers for split-k cache_V GEMM.
        std::vector<basic::row_major_numa_fp32> QkTV_partial_buffers;

        gqa_buffer(
            std::vector<matrix_type> Q_out,
            std::vector<matrix_type_result> Q_out_intermediate,
            std::vector<matrix_type> QkTV_out,
            std::vector<matrix_type> K_out,
            std::vector<matrix_type_result> K_out_intermediate,
            std::vector<matrix_type> QkT_out,
            std::vector<matrix_type_result> QkT_out_intermediate,
            std::vector<basic_matrix_type> QkT_out_vector,
            std::vector<basic_matrix_type_result> QkT_out_intermediate_vector,
            std::vector<matrix_type> V_out,
            std::vector<matrix_type_result> V_out_intermediate,
            std::vector<matrix_type_result> wo_out_intermediate,
            std::vector<basic::row_major_numa_fp32> QkTV_partial_buffers)
            : Q_out(std::move(Q_out)),
              Q_out_intermediate(std::move(Q_out_intermediate)),
              QkTV_out(std::move(QkTV_out)),
              K_out(std::move(K_out)),
              K_out_intermediate(std::move(K_out_intermediate)),
              QkT_out(std::move(QkT_out)),
              QkT_out_intermediate(std::move(QkT_out_intermediate)),
              QKT_out_vec(std::move(QkT_out_vector)),
              QKT_out_intermediate_vec(std::move(QkT_out_intermediate_vector)),

              V_out(std::move(V_out)),
              V_out_intermediate(std::move(V_out_intermediate)),
              wo_out_intermediate(std::move(wo_out_intermediate)),
              QkTV_partial_buffers(std::move(QkTV_partial_buffers))
        {
        }

        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<gqa_buffer, status::error>;

        auto resize_for_next_token_generation(std::size_t rows = 1)
            -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

        auto validate() const noexcept -> bool;
    };

    // int8 scratch for the quantized FFN path: the abs-max quantized inputs,
    // the int32 GEMM accumulators, and the padded, decode-shaped copies of
    // both.
    //
    // Only allocated when that path can actually run (KAI_OPT_L1) -- see
    // ffn_buffer::construct.
    struct ffn_int8_buffer
    {
        // bf16 swiglu output feeding the padded down-projection. It exists
        // only for the quantized decode path, so it is allocated with it.
        std::vector<tiled::row_row_major_numa_bf16> o1_out_padded;

        std::vector<tiled::row_row_major_numa_int8> input_x_Q;
        std::vector<tiled::row_row_major_numa_int8> o1_output_Q;
        std::vector<tiled::row_row_major_numa_int8> o1_output_Q_padded;
        std::vector<tiled::row_row_major_numa_int32> xw1_out_intermediate_32;
        std::vector<tiled::row_row_major_numa_int32> xw2_out_intermediate_32;
        std::vector<tiled::row_row_major_numa_int32> xw3_out_intermediate_32;
        std::vector<tiled::row_row_major_numa_int32> xw1_out_intermediate_32_padded;
        std::vector<tiled::row_row_major_numa_int32> xw2_out_intermediate_32_padded;
        std::vector<tiled::row_row_major_numa_int32> xw3_out_intermediate_32_padded;
        std::vector<tiled::row_row_major_numa_int32> w3_partial_buffer;

        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<ffn_int8_buffer, status::error>;

        auto resize_for_next_token_generation(std::size_t rows, std::size_t tile_rows)
            -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;
    };

    struct ffn_buffer
    {
        using value_type         = __bf16;
        using result_type_matmul = float;
        using matrix_type        = tiled::row_row_major_numa_bf16;
        using matrix_type_result = tiled::row_row_major_numa_fp32;

        std::vector<matrix_type> xw1_out;
        std::vector<matrix_type_result> xw1_out_intermediate;

        std::vector<matrix_type> xw2_out;
        std::vector<matrix_type_result> xw2_out_intermediate;

        std::vector<matrix_type> o1_out;

        std::vector<matrix_type_result> xw3_out_intermediate;

        // Null unless the int8 path is active.
        std::unique_ptr<ffn_int8_buffer> int8;

        ffn_buffer(
            std::vector<matrix_type> xw1_out,
            std::vector<matrix_type_result> xw1_out_intermediate,
            std::vector<matrix_type> xw2_out,
            std::vector<matrix_type_result> xw2_out_intermediate,
            std::vector<matrix_type> o1_out,
            std::vector<matrix_type_result> xw3_out_intermediate,
            std::unique_ptr<ffn_int8_buffer> int8 = nullptr)
            : xw1_out(std::move(xw1_out)),
              xw1_out_intermediate(std::move(xw1_out_intermediate)),
              xw2_out(std::move(xw2_out)),
              xw2_out_intermediate(std::move(xw2_out_intermediate)),
              o1_out(std::move(o1_out)),
              xw3_out_intermediate(std::move(xw3_out_intermediate)),
              int8(std::move(int8))
        {
        }

        // The int8 scratch is only allocated when KAI_OPT_L1 is on.
        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<ffn_buffer, status::error>;

        // @p rows is 1 for single-prompt decode; batched decode passes the
        // number of prompts so each request keeps its own row.
        auto resize_for_next_token_generation(std::size_t rows = 1)
            -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

        auto validate() const noexcept -> bool;
    };

    struct lm_head_buffer
    {
        using value_type = __bf16;

        static auto construct(const configs::model_config& model_config)
            -> std::expected<lm_head_buffer, status::error>;

        auto clear_buffer() noexcept -> void;

        explicit lm_head_buffer(
            std::vector<tiled::matrix<__bf16, row_major, row_major>> output_bf16,
            std::vector<tiled::matrix<float, row_major, row_major>> output_fp32,
            std::vector<tiled::row_row_major_numa_fp32> m_output_fp32_padded)
            : m_output_bf16(std::move(output_bf16)),
              m_output_fp32(std::move(output_fp32)),
              m_output_fp32_padded(std::move(m_output_fp32_padded))
        {
        }

        std::vector<tiled::matrix<__bf16, row_major, row_major>> m_output_bf16;
        std::vector<tiled::matrix<float, row_major, row_major>> m_output_fp32;
        std::vector<tiled::row_row_major_numa_fp32> m_output_fp32_padded;

        auto validate() const noexcept -> bool;
    };

    struct layernorm_buffer
    {
        using value_type  = __bf16;
        using matrix_type = tiled::matrix<value_type, row_major, row_major>;

        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<layernorm_buffer, status::error>
        {

            return layernorm_buffer();
        }

        explicit layernorm_buffer() {}

        auto resize_for_next_token_generation() -> std::expected<void, status::error> { return {}; }
    };

    struct linear_buffer
    {
        using value_type         = __bf16;
        using result_type_matmul = float;
        using matrix_type        = tiled::row_row_major_numa_bf16;
        using matrix_type_result = tiled::row_row_major_numa_fp32;

        std::vector<matrix_type> linear_out;
        std::vector<matrix_type_result> linear_out_intermediate;

        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<linear_buffer, status::error>;

        explicit linear_buffer(
            std::vector<matrix_type> linear_out,
            std::vector<matrix_type_result> linear_out_intermediate)
            : linear_out(std::move(linear_out)),
              linear_out_intermediate(std::move(linear_out_intermediate))
        {
        }

        auto resize_for_next_token_generation() -> std::expected<void, status::error>;

        auto reset() -> std::expected<void, status::error>;

        auto validate() const noexcept -> bool;
    };
    struct relative_bias_encoding_buffer
    {
        using vec_basic_mat = std::vector<basic::matrix<__bf16, row_major>>;
        std::optional<vec_basic_mat> relative_bias_encoding;

        explicit relative_bias_encoding_buffer(std::optional<vec_basic_mat> relative_bias_encoding)
            : relative_bias_encoding(std::move(relative_bias_encoding)) {};

        static auto construct(std::optional<vec_basic_mat> relative_bias_encoding) noexcept
            -> std::expected<relative_bias_encoding_buffer, status::error>
        {
            return relative_bias_encoding_buffer{ std::move(relative_bias_encoding) };
        };
    };

    struct conv_buffer
    {
        basic::matrix<__bf16, row_major> input;
        basic::matrix<__bf16, row_major> buffer_stride_1;
        basic::matrix<__bf16, row_major> buffer_stride_2;

        static auto construct(const configs::model_config& model_config) noexcept
            -> std::expected<conv_buffer, status::error>;

        explicit conv_buffer(
            basic::matrix<__bf16, row_major> input_buffer,
            basic::matrix<__bf16, row_major> res_buffer,
            basic::matrix<__bf16, row_major> res_buffer_2)
            : input(std::move(input_buffer)),
              buffer_stride_1(std::move(res_buffer)),
              buffer_stride_2(std::move(res_buffer_2))
        {
        }

        auto validate() const noexcept -> bool;
    };

} // namespace buffer
