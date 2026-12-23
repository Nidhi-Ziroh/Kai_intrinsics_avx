#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/amx/lhs/matrix_view.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/multiplication/amx/tile_mul.hpp"
#include "core/utils/conversions.hpp"

#include <cstddef>
#include <cstdlib>
#include <expected>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

namespace {
    constexpr auto get_test_dims(const std::size_t f1, const std::size_t f2) noexcept
        -> std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>
    {
        static constexpr std::size_t subtile_rows = 16;
        static constexpr std::size_t subtile_cols = 32;
        const std::size_t tile_rows               = subtile_rows * f1;
        const std::size_t tile_cols               = subtile_cols * f1;
        const std::size_t rows                    = subtile_rows * f2;
        const std::size_t cols                    = subtile_cols * f2;
        return { rows, cols, tile_rows, tile_cols };
    }

    void basic_mat_mul(
        basic::matrix_view<float, row_major> c,
        basic::matrix_view<__bf16, row_major> a,
        basic::matrix_view<__bf16, row_major> b)
    {
        namespace stdrv = std::ranges::views;
        for (auto i : stdrv::iota(std::size_t{}, a.rows()))
        {
            for (auto j : stdrv::iota(std::size_t{}, b.cols()))
            {
                float sum{};
                for (auto k : stdrv::iota(std::size_t{}, a.cols()))
                {
                    sum += _mm_cvtsbh_ss(a[i, k]) * _mm_cvtsbh_ss(b[k, j]);
                }
                c[i, j] += sum;
            }
        }
    }

    auto test_bas_matmul() noexcept -> std::expected<std::vector<__bf16>, status::error>
    {
        using value_type  = __bf16;
        using result_type = float;

        static constexpr std::size_t f1 = 1;
        static constexpr std::size_t f2 = 16;

        const auto&& [rows, cols, _, _] = get_test_dims(f1, f2);

        auto m1 = basic::matrix<value_type, row_major>::construct(rows, cols).value();
        auto m2 = basic::matrix<value_type, row_major>::construct(cols, rows).value();

        auto m1_view = m1.view();
        auto m2_view = m2.view();

        fill_mat(m1_view);
        fill_mat(m2_view);

        auto mr_fp32_ =
            basic::matrix<result_type, row_major>::construct_for_matmul_res(m1_view, m2_view);
        if (auto err = status::check_error(mr_fp32_)) { return err->propagate(); }
        auto mr_fp32 = std::move(*mr_fp32_);

        auto mr_bf16 = basic::matrix<value_type, row_major>::construct_like(mr_fp32.view());

        basic_mat_mul(mr_fp32, m1, m2);

        fp32_to_bf16(mr_fp32.data(), mr_bf16.data());

        // print_matrix(mr_bf16.view());

        return mr_bf16.data();
    }

    auto test_amx_matmul() noexcept -> std::expected<std::vector<__bf16>, status::error>
    {
        using value_type  = __bf16;
        using result_type = float;

        static constexpr std::size_t f1 = 1;
        static constexpr std::size_t f2 = 16;

        const auto&& [rows, cols, tile_rows, tile_cols] = get_test_dims(f1, f2);

        auto m1 = tiled::matrix<value_type, row_major, row_major>::construct(
                      rows,
                      cols,
                      tile_rows,
                      tile_cols)
                      .value();
        auto m2 = tiled::matrix<value_type, row_major, row_major>::construct(
                      cols,
                      rows,
                      tile_cols,
                      tile_rows)
                      .value();

        auto m1_view = m1.view();
        auto m2_view = m2.view();

        auto mr_fp32_ = tiled::matrix<result_type, row_major, row_major>::construct(
            m1.rows(),
            m2.cols(),
            m1.tile_rows(),
            m2.tile_cols());
        if (auto err = status::check_error(mr_fp32_)) { return err->propagate(); }
        auto mr_fp32 = std::move(*mr_fp32_);
        auto mr_view = mr_fp32.view();

        auto mr_bf16 = tiled::matrix<value_type, row_major, row_major>::construct_like(mr_view);

        fill_mat(m1_view);
        fill_mat(m2_view);

        auto lhs_mat = amx::lhs::matrix_view{ m1_view };
        auto rhs_mat = amx::rhs::matrix_view{ m2_view };

        lhs_mat.align();
        rhs_mat.align();

        amx::tile_mat_mul(mr_view, m1_view, m2_view);

        fp32_to_bf16(mr_fp32.data(), mr_bf16.data());

        // print_matrix(mr_bf16.view());

        auto bas_res = basic::matrix<value_type, row_major>::construct_from(mr_bf16.view());

        return bas_res.data();
    }

    auto passed() noexcept -> bool
    {
        auto bas_res_ = test_bas_matmul();
        auto amx_res_ = test_amx_matmul();
        if (auto err = status::check_error(bas_res_, amx_res_)) { return {}; }
        auto& bas_res = *bas_res_;
        auto& amx_res = *amx_res_;
        return bas_res == amx_res;
    }
} // namespace

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}