#pragma once

#include "../../../components/activation/sigmoid.hpp"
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
#include <type_traits>
#include <vector>

namespace test_sigmoid_detail {

    inline constexpr std::size_t TR_F      = 16U;
    inline constexpr std::size_t TC_F      = 16U;
    inline constexpr std::size_t TR_TAIL_F = 4U;
    inline constexpr std::size_t TC_TAIL_F = 8U;

    template <typename T>
    auto make_const(std::size_t rows, std::size_t cols, float v) -> std::vector<T>
    {
        std::vector<float> tmp(rows * cols, v);

        if constexpr (std::is_same_v<T, float>)
        {
            return tmp;
        } else {
            std::vector<T> out(tmp.size());
            fp32_to_bf16({ tmp.data(), tmp.size() }, { out.data(), out.size() });
            return out;
        }
    }

    template <typename T>
    auto make_mixed_pattern(std::size_t rows, std::size_t cols) -> std::vector<T>
    {
        const std::vector<float> seq = { -6.0F, -3.0F, -1.0F, 0.0F, 1.0F, 3.0F, 6.0F };
        std::vector<float> tmp(rows * cols);

        for (std::size_t i = 0U; i < tmp.size(); ++i) { tmp[i] = seq[i % seq.size()]; }

        if constexpr (std::is_same_v<T, float>)
        {
            return tmp;
        } else {
            std::vector<T> out(tmp.size());
            fp32_to_bf16({ tmp.data(), tmp.size() }, { out.data(), out.size() });
            return out;
        }
    }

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

    inline auto sigmoid_ref_scalar(float x) -> float
    {
        const float e = exp_avx_float(-x);
        return 1.0F / (1.0F + e);
    }

    template <typename T>
    auto make_reference_sigmoid(const std::vector<T>& input) -> std::vector<T>
    {
        std::vector<T> out(input.size());

        if constexpr (std::is_same_v<T, float>)
        {
            for (std::size_t i = 0U; i < input.size(); ++i)
            {
                out[i] = sigmoid_ref_scalar(input[i]);
            }
        } else {
            std::vector<float> f_in(input.size());
            std::vector<float> f_out(input.size());

            bf16_to_fp32({ input.data(), input.size() }, { f_in.data(), f_in.size() });

            for (std::size_t i = 0U; i < f_in.size(); ++i)
            {
                f_out[i] = sigmoid_ref_scalar(f_in[i]);
            }

            fp32_to_bf16({ f_out.data(), f_out.size() }, { out.data(), out.size() });
        }

        return out;
    }

    template <typename T>
    auto expect_allclose(const std::vector<T>& got, const std::vector<T>& ref, std::size_t cols)
        -> void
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

            if (!(diff <= (abs_eps + (rel_eps * scale))))
            {
                const std::size_t r = i / cols;
                const std::size_t c = i % cols;
                std::cerr << "Mismatch at (" << r << "," << c << "): got=" << a << " expected=" << b
                          << "\n";
                assert(false);
            }
        }
    }

    template <typename T>
    auto run_apply_view_case(
        std::size_t rows,
        std::size_t cols,
        const char* case_name,
        const std::vector<float>& fsrc) -> void
    {
        std::cout << "apply(view): Sigmoid<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << rows << "x" << cols << " [" << case_name << "]\n";

        auto data = to_type<T>(fsrc);
        auto ref  = make_reference_sigmoid<T>(data);

        const basic::matrix_view<T, row_major> view(data.data(), rows, cols);
        auto rc = Sigmoid::apply(view);
        assert(rc);

        expect_allclose<T>(data, ref, cols);
        std::cout << "   OK\n\n";
    }

    template <typename T>
    auto run_apply_tiled_case(
        std::size_t rows,
        std::size_t cols,
        std::size_t tile_rows,
        std::size_t tile_cols,
        const char* case_name,
        const std::vector<float>& fsrc) -> void
    {
        using TM = tiled::matrix<T, row_major, row_major>;

        std::cout << "apply(tiled): Sigmoid<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << rows << "x" << cols << " tiles " << tile_rows << "x" << tile_cols << " ["
                  << case_name << "]\n";

        auto host = to_type<T>(fsrc);
        const basic::matrix_view<T, row_major> bview(host.data(), rows, cols);

        auto tmat_expected = TM::construct_from(bview, tile_rows, tile_cols);
        assert(tmat_expected);

        auto& tmat = *tmat_expected;
        auto rc    = Sigmoid::apply(tmat);
        assert(rc);

        std::vector<T> got(rows * cols);
        auto v = tmat.view();

        for (std::size_t r = 0U; r < rows; ++r)
        {
            auto row_tiles = v.ith_row(r);
            for (std::size_t c = 0U; c < cols; ++c)
            {
                const std::size_t tj = c / tile_cols;
                const std::size_t ti = c % tile_cols;
                got[(r * cols) + c]  = row_tiles.chunk(tj)[ti];
            }
        }

        auto ref = make_reference_sigmoid<T>(host);
        expect_allclose<T>(got, ref, cols);
        std::cout << "   OK\n\n";
    }

    inline auto run_all_sigmoid_tests() -> void
    {
        {
            const std::size_t rows = 4U;
            const std::size_t cols = 7U;
            auto mixed             = make_mixed_pattern<float>(rows, cols);

            run_apply_view_case<float>(rows, cols, "view/mixed small", mixed);
            run_apply_view_case<__bf16>(rows, cols, "view/mixed small", mixed);

            auto neg = make_const<float>(rows, cols, -4.0F);
            run_apply_view_case<float>(rows, cols, "view/const negative", neg);
            run_apply_view_case<__bf16>(rows, cols, "view/const negative", neg);

            auto pos = make_const<float>(rows, cols, 4.0F);
            run_apply_view_case<float>(rows, cols, "view/const positive", pos);
            run_apply_view_case<__bf16>(rows, cols, "view/const positive", pos);
        }

        {
            const std::size_t rows = 5U;
            const std::size_t cols = 20U;
            auto mixed             = make_mixed_pattern<float>(rows, cols);

            run_apply_view_case<float>(rows, cols, "view/mixed tail", mixed);
            run_apply_view_case<__bf16>(rows, cols, "view/mixed tail", mixed);
        }

        {
            const std::size_t rows = 32U;
            const std::size_t cols = 48U;
            auto mixed             = make_mixed_pattern<float>(rows, cols);

            run_apply_tiled_case<float>(rows, cols, TR_F, TC_F, "tiled/mixed", mixed);
            run_apply_tiled_case<__bf16>(rows, cols, TR_F, TC_F, "tiled/mixed", mixed);
        }

        {
            const std::size_t rows = 7U;
            const std::size_t cols = 19U;
            auto mixed             = make_mixed_pattern<float>(rows, cols);

            run_apply_tiled_case<float>(
                rows,
                cols,
                TR_TAIL_F,
                TC_TAIL_F,
                "tiled/mixed tail",
                mixed);
            run_apply_tiled_case<__bf16>(
                rows,
                cols,
                TR_TAIL_F,
                TC_TAIL_F,
                "tiled/mixed tail",
                mixed);
        }

        std::cout << "All Sigmoid tests completed.\n";
    }

} // namespace test_sigmoid_detail

inline auto test_sigmoid() -> void { test_sigmoid_detail::run_all_sigmoid_tests(); }
