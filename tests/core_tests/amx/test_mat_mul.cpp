#include "core/error/error_utils.hpp"
#include "core/matrices/amx/conversion.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/utils.hpp"

#include <cstddef>
#include <cstdlib>
#include <utility>

using value_type  = __bf16;
using result_type = float;
using layout_type = row_major;

static constexpr std::size_t RA = 512;
static constexpr std::size_t CA = 512;
static constexpr std::size_t RB = 512;
static constexpr std::size_t CB = 512;
static constexpr std::size_t TR = 16;
static constexpr std::size_t TC = 64 / sizeof(value_type);
static constexpr int MAX_VAL    = 5;

namespace {
    [[maybe_unused]]
    void basic_mat_mul(
        basic::matrix_view<result_type, layout_type> c,
        basic::matrix_view<value_type, layout_type> a,
        basic::matrix_view<value_type, layout_type> b) noexcept
    {
        for (auto i : in_range({}, a.rows()))
        {
            for (auto j : in_range({}, b.cols()))
            {
                result_type val{};
                for (auto k : in_range({}, a.cols())) { val += a[i, j] * b[k, j]; }
                c[i, j] = val;
            }
        }
    }

    auto passed() noexcept -> bool
    {
        auto a_ = tiled::matrix<value_type, layout_type, layout_type>::construct(RA, CA, TR, TC);
        auto b_ = tiled::matrix<value_type, layout_type, layout_type>::construct(RB, CB, TC, TR);

        if (auto err = status::check_error(a_, b_)) { return {}; }

        auto a = std::move(*a_);
        auto b = std::move(*b_);

        for (int i{}; auto& x : a.data()) { x = static_cast<__bf16>((++i) % MAX_VAL); }
        for (int i{}; auto& x : b.data()) { x = static_cast<__bf16>((++i) % MAX_VAL); }

        auto ta = conversion::tiled_to_amx_lhs_mat(a.view());
        auto tb = conversion::tiled_to_amx_rhs_mat(b.view());

        auto r_fp32_ =
            tiled::matrix<result_type, layout_type, layout_type>::construct_for_matmul_res(ta, tb);
        if (auto err = status::check_error(r_fp32_)) { return {}; }

        auto& r_fp32 = *r_fp32_;
        auto r_bf16 =
            tiled::matrix<value_type, row_major, row_major>::construct_like(r_fp32.view());

        return true;
    }
}

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}