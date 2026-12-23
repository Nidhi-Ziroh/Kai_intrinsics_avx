#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/amx/lhs/matrix_view.hpp"
#include "core/matrices/amx/res/matrix_view.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/multiplication/amx/mat_mul.hpp"
#include "core/utils/random.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <utility>

namespace {
    constexpr std::size_t A_ROWS      = 128;
    constexpr std::size_t A_COLS      = 128;
    constexpr std::size_t B_COLS      = 128;
    constexpr std::size_t TILE_A_ROWS = 64;
    constexpr std::size_t TILE_A_COLS = 64;
    constexpr std::size_t TILE_B_COLS = 64;

    using value_type  = __bf16;
    using result_type = float;

    auto basic_mat_mul(
        basic::matrix_view<value_type, row_major> a,
        basic::matrix_view<value_type, row_major> b)
        -> std::expected<basic::matrix<result_type, row_major>, status::error>
    {
        auto c_ = basic::matrix<result_type, row_major>::construct_for_matmul_res(a, b);
        if (!c_) { return c_.error().propagate(); }
        auto c = std::move(*c_);
#pragma omp parallel for collapse(2)
        for (auto i : std::ranges::views::iota(std::size_t{}, a.rows()))
        {
            for (auto j : std::ranges::views::iota(std::size_t{}, b.cols()))
            {
                auto& sum = c[i, j];
                for (auto k : std::ranges::views::iota(std::size_t{}, a.cols()))
                {
                    sum += a[i, k] * b[k, j];
                }
            }
        }
        return c;
    }

    [[maybe_unused]]
    void check_mat_mul() noexcept
    {
        auto a = *basic::matrix<value_type, row_major>::construct(A_ROWS, A_COLS);
        auto b = *basic::matrix<value_type, row_major>::construct(A_COLS, A_ROWS);

        fill_mat(a);
        fill_mat(b);

        auto bas_res = basic_mat_mul(a, b);
        if (status::check_and_parse_error(bas_res)) { return; }

        auto& c = *bas_res;

        // clang-format off
        auto ta_ = tiled::matrix<value_type, row_major, row_major>::construct_from(a, TILE_A_ROWS, TILE_A_COLS);
        auto tb_ = tiled::matrix<value_type, row_major, row_major>::construct_from(b, TILE_A_COLS, TILE_A_ROWS);

        if (status::check_and_parse_error(ta_, tb_)) { return; }

        auto& ta = *ta_;
        auto& tb = *tb_;

        auto tc_bf16_ = tiled::matrix<value_type, row_major, row_major>::construct_for_matmul_res(ta, tb);
        auto tc_fp32_ = tiled::matrix<result_type, row_major, row_major>::construct_for_matmul_res(ta, tb);

        auto& tc_bf16 = *tc_bf16_;
        auto& tc_fp32 = *tc_fp32_;
        // clang-format on

        if (status::check_and_parse_error(tc_bf16_, tc_fp32_)) { return; }

        auto amx_lhs      = amx::lhs::matrix_view{ ta.view() };
        auto amx_rhs      = amx::rhs::matrix_view{ tb.view() };
        auto amx_res_bf16 = amx::res::matrix_view{ tc_bf16.view() };
        auto amx_res_fp32 = amx::res::matrix_view{ tc_fp32.view() };

        amx_lhs.align();
        amx_rhs.align();

        auto amx_res = amx::mat_mul(amx_res_bf16, amx_res_fp32, amx_lhs, amx_rhs);
        if (status::check_and_parse_error(amx_res)) { return; }

        print_array(c.data(), 10, "Basic multiplication");
        print_array(tc_fp32.data(), 10, "AMX multiplication");
        logging::print_matrix(c, "Basic multiplication");
        logging::print_matrix(tc_fp32, "AMX multiplication");

        if (are_same(c, tc_bf16)) { std::println("Same!"); }
        else
        {
            std::println(
                "Not same..Ignore if AMX and normal multiplcation has precision difference");
        }

        std::println("Success!");
    }

    [[maybe_unused]]
    void check_mat_mul_row_major_result() noexcept
    {
        auto a = *basic::matrix<value_type, row_major>::construct(A_ROWS, A_COLS);
        auto b = *basic::matrix<value_type, row_major>::construct(A_COLS, B_COLS);

        fill_random(std::span{ a.data() });
        fill_random(std::span{ b.data() });

        auto bas_res = basic_mat_mul(a, b);
        if (status::check_and_parse_error(bas_res)) { return; }

        auto& c = *bas_res;

        auto ta_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            a,
            TILE_A_ROWS,
            TILE_A_COLS);
        auto tb_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            b,
            TILE_A_COLS,
            TILE_B_COLS);

        if (status::check_and_parse_error(ta_, tb_)) { return; }

        auto& ta = *ta_;
        auto& tb = *tb_;

        auto tc_bf16_ =
            tiled::matrix<value_type, row_major, row_major>::construct_for_matmul_row_major_res(
                ta,
                tb);
        auto tc_fp32_ =
            tiled::matrix<result_type, row_major, row_major>::construct_for_matmul_row_major_res(
                ta,
                tb);

        auto& tc_bf16 = *tc_bf16_;
        auto& tc_fp32 = *tc_fp32_;

        if (status::check_and_parse_error(tc_bf16_, tc_fp32_)) { return; }

        auto amx_lhs      = amx::lhs::matrix_view{ ta.view() };
        auto amx_rhs      = amx::rhs::matrix_view{ tb.view() };
        auto amx_res_bf16 = amx::res::matrix_view{ tc_bf16.view() };
        auto amx_res_fp32 = amx::res::matrix_view{ tc_fp32.view() };

        amx_lhs.align();
        amx_rhs.align();

        auto amx_res = amx::mat_mul_row_major_result(amx_res_bf16, amx_res_fp32, amx_lhs, amx_rhs);
        if (status::check_and_parse_error(amx_res)) { return; }

        auto result_row_major = tc_bf16.view().as_basic<row_major>();

        logging::print_matrix(c, "Basic multiplication");
        logging::print_matrix(result_row_major, "AMX Rowmajor multiplication");

        if (are_same(c, tc_bf16)) { std::println("Same!"); }
        else
        {
            std::println(
                "Not same..Ignore if AMX and normal multiplcation has precision difference");
        }

        std::println("Success!");
    }

    [[maybe_unused]]
    void check_mat_mul_row_major_input_output() noexcept
    {
        auto a = *basic::matrix<value_type, row_major>::construct(A_ROWS, A_COLS);
        auto b = *basic::matrix<value_type, row_major>::construct(A_COLS, B_COLS);

        fill_random(std::span{ a.data() });
        fill_random(std::span{ b.data() });

        auto bas_res = basic_mat_mul(a, b);
        if (status::check_and_parse_error(bas_res)) { return; }

        auto& c = *bas_res;

        auto ta_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            a,
            TILE_A_ROWS,
            TILE_A_COLS);
        auto tb_ = tiled::matrix<value_type, row_major, row_major>::construct_from(
            b,
            TILE_A_COLS,
            TILE_B_COLS);

        if (status::check_and_parse_error(ta_, tb_)) { return; }

        auto& ta = *ta_;
        auto& tb = *tb_;

        auto tc_bf16_ =
            tiled::matrix<value_type, row_major, row_major>::construct_for_matmul_row_major_res(
                ta,
                tb);
        auto tc_fp32_ =
            tiled::matrix<result_type, row_major, row_major>::construct_for_matmul_row_major_res(
                ta,
                tb);

        auto& tc_bf16 = *tc_bf16_;
        auto& tc_fp32 = *tc_fp32_;

        if (status::check_and_parse_error(tc_bf16_, tc_fp32_)) { return; }

        auto amx_lhs      = amx::lhs::matrix_view{ ta.view() };
        auto amx_rhs      = amx::rhs::matrix_view{ tb.view() };
        auto amx_res_bf16 = amx::res::matrix_view{ tc_bf16.view() };
        auto amx_res_fp32 = amx::res::matrix_view{ tc_fp32.view() };

        // amx_lhs is not aligned
        amx_rhs.align();

        auto amx_res =
            amx::mat_mul_row_major_input_output(amx_res_bf16, amx_res_fp32, amx_lhs, amx_rhs);
        if (status::check_and_parse_error(amx_res)) { return; }

        auto result_row_major = tc_bf16.view().as_basic<row_major>();

        logging::print_matrix(c, "Basic multiplication");
        logging::print_matrix(result_row_major, "AMX Rowmajor multiplication");

        if (are_same(c, tc_bf16)) { std::println("Same!"); }
        else
        {
            std::println(
                "Not same..Ignore if AMX and normal multiplcation has precision difference");
        }

        std::println("Success!");
    }
} // namespace

int main()
{
    check_mat_mul();
    check_mat_mul_row_major_input_output();

    return 0;
}