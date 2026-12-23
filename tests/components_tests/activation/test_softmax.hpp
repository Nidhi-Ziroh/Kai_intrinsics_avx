#pragma once

#include "../../../components/activation/softmax.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"
#include "core/utils/exp_approx.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>

namespace test_softmax_detail {

    inline constexpr std::size_t TR_F      = 16U;
    inline constexpr std::size_t TC_F      = 16U;
    inline constexpr std::size_t TR_TAIL_F = 4U;
    inline constexpr std::size_t TC_TAIL_F = 8U;

    template <typename T>
    auto to_type(const std::vector<float>& src) -> std::vector<T>
    {
        if constexpr (std::is_same_v<T, float>)
        {
            return src;
        } else {
            std::vector<T> dst(src.size());
            fp32_to_bf16({ src.data(), src.size() }, { dst.data(), dst.size() });
            return dst;
        }
    }

    template <typename T>
    auto make_mixed_pattern(std::size_t rows, std::size_t cols) -> std::vector<T>
    {
        const std::vector<float> seq = { -4.0F, -2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 4.0F };
        std::vector<float> tmp(rows * cols);

        for (std::size_t i = 0U; i < tmp.size(); ++i) { tmp[i] = seq[i % seq.size()]; }

        return to_type<T>(tmp);
    }

    template <typename T>
    auto make_const(std::size_t rows, std::size_t cols, float v) -> std::vector<T>
    {
        std::vector<float> tmp(rows * cols, v);
        return to_type<T>(tmp);
    }

    inline auto softmax_ref_row(std::span<float> row) -> void
    {
        float max_value = -std::numeric_limits<float>::infinity();
        for (float x : row) { max_value = std::max(max_value, x); }

        float sum = 0.0F;
        for (float& x : row)
        {
            x = exp_avx_float(x - max_value);
            sum += x;
        }

        const float inv_sum = 1.0F / sum;
        for (float& x : row) { x *= inv_sum; }
    }

    template <typename T>
    auto make_reference_softmax(const std::vector<T>& input, std::size_t rows, std::size_t cols)
        -> std::vector<T>
    {
        std::vector<T> out(input.size());

        if constexpr (std::is_same_v<T, float>)
        {
            out = input;
            for (std::size_t r = 0U; r < rows; ++r)
            {
                auto row = std::span<float>(out.data() + r * cols, cols);
                softmax_ref_row(row);
            }
        } else {
            std::vector<float> f32(input.size());
            bf16_to_fp32({ input.data(), input.size() }, { f32.data(), f32.size() });

            for (std::size_t r = 0U; r < rows; ++r)
            {
                auto row = std::span<float>(f32.data() + r * cols, cols);
                softmax_ref_row(row);
            }

            fp32_to_bf16({ f32.data(), f32.size() }, { out.data(), out.size() });
        }

        return out;
    }

    template <typename T>
    auto expect_allclose(const std::vector<T>& got, const std::vector<T>& ref) -> void
    {
        assert(got.size() == ref.size());

        const float abs_eps = std::is_same_v<T, __bf16> ? 1e-3F : 1e-6F;
        const float rel_eps = std::is_same_v<T, __bf16> ? 1e-3F : 1e-6F;

        for (std::size_t i = 0U; i < got.size(); ++i)
        {
            float a = 0.0F;
            float b = 0.0F;

            if constexpr (std::is_same_v<T, __bf16>)
            {
                bf16_to_fp32({ got.data() + i, 1U }, { &a, 1U });
                bf16_to_fp32({ ref.data() + i, 1U }, { &b, 1U });
            } else {
                a = got[i];
                b = ref[i];
            }

            const float diff  = std::fabs(a - b);
            const float scale = std::max(std::fabs(a), std::fabs(b));

            if (!(diff <= (abs_eps + rel_eps * scale)))
            {
                std::cerr << "Mismatch at index " << i << ": got=" << a << " expected=" << b
                          << "\n";
                assert(false);
            }
        }
    }

    template <typename T>
    auto run_apply_view_case(
        std::size_t rows,
        std::size_t cols,
        const char* name,
        const std::vector<T>& src) -> void
    {
        std::cout << "apply(view): Softmax<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << rows << "x" << cols << " [" << name << "]\n";

        auto data = src;
        auto ref  = make_reference_softmax<T>(src, rows, cols);

        const basic::matrix_view<T, row_major> view(data.data(), rows, cols);
        auto rc = Softmax::apply(view);
        assert(rc);

        expect_allclose<T>(data, ref);
        std::cout << "   OK\n\n";
    }

    template <typename T>
    auto run_apply_tiled_case(
        std::size_t rows,
        std::size_t cols,
        std::size_t tr,
        std::size_t tc,
        const char* name,
        const std::vector<T>& src) -> void
    {
        using TM = tiled::matrix<T, row_major, row_major>;

        std::cout << "apply(tiled): Softmax<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << rows << "x" << cols << " tiles " << tr << "x" << tc << " [" << name << "]\n";

        auto host = src;
        const basic::matrix_view<T, row_major> bview(host.data(), rows, cols);

        auto tmat_expected = TM::construct_from(bview, tr, tc);
        assert(tmat_expected);

        auto& tmat = *tmat_expected;
        auto rc    = Softmax::apply(tmat);
        assert(rc);

        std::vector<T> got(rows * cols);
        auto v = tmat.view();

        for (std::size_t r = 0U; r < rows; ++r)
        {
            auto row_tiles = v.ith_row(r);
            for (std::size_t c = 0U; c < cols; ++c)
            {
                got[(r * cols) + c] = row_tiles.chunk(c / tc)[c % tc];
            }
        }

        auto ref = make_reference_softmax<T>(src, rows, cols);
        expect_allclose<T>(got, ref);
        std::cout << "   OK\n\n";
    }

    inline auto run_all_softmax_tests() -> void
    {
        {
            const std::size_t r = 4U;
            const std::size_t c = 7U;

            run_apply_view_case<float>(r, c, "view/mixed small", make_mixed_pattern<float>(r, c));
            run_apply_view_case<__bf16>(r, c, "view/mixed small", make_mixed_pattern<__bf16>(r, c));
        }

        {
            const std::size_t r = 5U;
            const std::size_t c = 20U;

            run_apply_view_case<float>(r, c, "view/mixed tail", make_mixed_pattern<float>(r, c));
            run_apply_view_case<__bf16>(r, c, "view/mixed tail", make_mixed_pattern<__bf16>(r, c));
        }

        {
            const std::size_t r = 32U;
            const std::size_t c = 48U;

            run_apply_tiled_case<float>(
                r,
                c,
                TR_F,
                TC_F,
                "tiled/mixed",
                make_mixed_pattern<float>(r, c));
            run_apply_tiled_case<__bf16>(
                r,
                c,
                TR_F,
                TC_F,
                "tiled/mixed",
                make_mixed_pattern<__bf16>(r, c));
        }

        {
            const std::size_t r = 7U;
            const std::size_t c = 19U;

            run_apply_tiled_case<float>(
                r,
                c,
                TR_TAIL_F,
                TC_TAIL_F,
                "tiled/mixed tail",
                make_mixed_pattern<float>(r, c));
            run_apply_tiled_case<__bf16>(
                r,
                c,
                TR_TAIL_F,
                TC_TAIL_F,
                "tiled/mixed tail",
                make_mixed_pattern<__bf16>(r, c));
        }

        std::cout << "All Softmax tests completed.\n";
    }

} // namespace test_softmax_detail

inline auto test_softmax() -> void { test_softmax_detail::run_all_softmax_tests(); }
