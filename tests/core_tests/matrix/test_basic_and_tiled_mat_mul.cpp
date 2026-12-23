#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/multiplication/mat_mat.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <numeric>
#include <utility>

namespace {
    namespace bas {
        using value_type  = std::int16_t;
        using result_type = std::int32_t;

        constexpr std::size_t R = 512;
        constexpr std::size_t C = 128;
        // constexpr std::size_t TR = 16;
        // constexpr std::size_t TC = 32;

        // constexpr std::size_t LEN = 20;

        [[nodiscard]]
        auto mat_mul(
            basic::matrix_view<const value_type, row_major> a,
            basic::matrix_view<const value_type, row_major> b) noexcept
            -> std::expected<basic::matrix<result_type, row_major>, status::error>
        {
            if (!multiplible_basic_matrices(a, b))
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "matrix does not satisfiy multiply conditions");
            }
            auto maybe_c = basic::matrix<result_type, row_major>::construct_for_matmul_res(a, b);
            if (!maybe_c) { return maybe_c.error().propagate(); }
            auto c = std::move(*maybe_c);
            mat_mat_mul(c.view(), a, b);
            return c;
        }

        void test_mat_mul() noexcept
        {
            using basic_mat = basic::matrix<value_type, row_major>;

            auto a = basic_mat::construct(R, C).value();
            auto b = basic_mat::construct(C, R).value();

            std::ranges::iota(a.data(), 1);
            std::ranges::iota(b.data(), 1);

            auto maybe_c = bas::mat_mul(a, b);
            if (status::check_and_parse_error(maybe_c)) { return; }
            auto& c = *maybe_c;

            print_matrix(c.view());
        }
    }

    namespace til {
        using value_type  = std::int16_t;
        using result_type = std::int32_t;

        constexpr std::size_t R  = 512;
        constexpr std::size_t C  = 128;
        constexpr std::size_t TR = 16;
        constexpr std::size_t TC = 32;

        // constexpr std::size_t LEN = 20;
        [[nodiscard]]
        auto mat_mul(
            tiled::matrix_view<const value_type, row_major, row_major> ta,
            tiled::matrix_view<const value_type, row_major, row_major> tb)
            -> std::expected<tiled::matrix<result_type, row_major, row_major>, status::error>
        {
            auto maybe_tc =
                tiled::matrix<result_type, row_major, row_major>::construct_for_matmul_res(ta, tb);
            if (!maybe_tc) { return maybe_tc.error().propagate(); }
            auto tc = std::move(*maybe_tc);
            mat_mat_mul(tc.view(), ta, tb);
            return tc;
        }

        void test_mat_mul()
        {
            using tiled_mat = tiled::matrix<value_type, row_major, row_major>;

            auto maybe_ta = tiled_mat::construct(R, C, TR, TC);
            auto maybe_tb = tiled_mat::construct(C, R, TC, TR);

            if (status::check_and_parse_error(maybe_ta, maybe_tb)) { return; }

            auto ta = maybe_ta->view();
            auto tb = maybe_tb->view();

            std::ranges::iota(ta.data(), 1);
            std::ranges::iota(tb.data(), 1);

            print_tile_matrix_info(ta);
            print_tile_matrix_info(tb);

            auto maybe_tc = mat_mul(ta, tb);
            if (status::check_and_parse_error(maybe_tc)) { return; }
            auto tc = maybe_tc->view();

            print_tile_matrix_info(tc, "result info");
            print_matrix(tc);
        }
    } // namespace til

    [[maybe_unused]]
    void test_mat_mul()
    {
        bas::test_mat_mul();
        til::test_mat_mul();
    }

    auto passed() noexcept -> bool
    {
        using value_type = std::int16_t;
        // using result_type = std::int32_t;

        constexpr std::size_t R  = 512;
        constexpr std::size_t C  = 128;
        constexpr std::size_t TR = 16;
        constexpr std::size_t TC = 32;

        // constexpr std::size_t LEN = 20;

        using basic_mat = basic::matrix<value_type, row_major>;
        using tiled_mat = tiled::matrix<value_type, row_major, row_major>;

        auto a = basic_mat::construct(R, C).value();
        auto b = basic_mat::construct(C, R).value();

        std::ranges::iota(a.data(), 1);
        std::ranges::iota(b.data(), 1);

        auto maybe_ta = tiled_mat::construct_from(a.view(), TR, TC);
        auto maybe_tb = tiled_mat::construct_from(b.view(), TC, TR);

        if (status::check_error(maybe_ta, maybe_tb)) { return {}; }

        auto ta = maybe_ta->view();
        auto tb = maybe_tb->view();

        auto maybe_c  = bas::mat_mul(a, b);
        auto maybe_tc = til::mat_mul(ta, tb);

        if (status::check_and_parse_error(maybe_c, maybe_tc)) { return {}; }
        auto c  = maybe_c->view();
        auto tc = maybe_tc->view();

        // for (auto x : c.data() | std::ranges::views::take(LEN)) { std::print("{} ", x); }
        // std::println();

        // for (auto x : tc.data() | std::ranges::views::take(LEN)) { std::print("{} ", x); }
        // std::println();

        // print_matrix(c, "bas res");
        // print_matrix(tc, "til res");

        return are_same(c, tc);
    }
} // namespace

int main()
{
    if (!passed()) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}