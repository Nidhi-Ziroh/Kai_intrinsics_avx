#pragma once

#include "../../../components/activation/gelu.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <iostream>
#include <type_traits>
#include <vector>

namespace test_gelu_detail {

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
            return std::vector<float>(tmp.begin(), tmp.end());
        } else {
            std::vector<T> out(tmp.size());
            fp32_to_bf16({ tmp.data(), tmp.size() }, { out.data(), out.size() });
            return out;
        }
    }

    template <typename T>
    auto make_mixed_pattern(std::size_t rows, std::size_t cols) -> std::vector<T>
    {
        const std::vector<float> seq = { -3.0F, -2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 3.0F };
        std::vector<float> tmp(rows * cols);

        for (std::size_t i = 0; i < tmp.size(); ++i) { tmp[i] = seq[i % seq.size()]; }

        if constexpr (std::is_same_v<T, float>)
        {
            return std::vector<float>(tmp.begin(), tmp.end());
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
            return std::vector<float>(src.begin(), src.end());
        } else {
            std::vector<T> dst(src.size());
            fp32_to_bf16({ src.data(), src.size() }, { dst.data(), dst.size() });
            return dst;
        }
    }

    inline auto gelu_ref_scalar(float x) -> float
    {
        static constexpr float k = 0.7978845608028654F;
        static constexpr float c = 0.044715F;
        const float u            = k * (x + (c * x * x * x));
        return 0.5F * x * (1.0F + std::tanh(u));
    }

    template <typename T>
    auto make_reference_gelu(const std::vector<T>& input) -> std::vector<T>
    {
        std::vector<T> out(input.size());

        if constexpr (std::is_same_v<T, float>)
        {
            for (std::size_t i = 0; i < input.size(); ++i) { out[i] = gelu_ref_scalar(input[i]); }
        } else {
            std::vector<float> f_in(input.size());
            std::vector<float> f_out(input.size());

            bf16_to_fp32({ input.data(), input.size() }, { f_in.data(), f_in.size() });
            for (std::size_t i = 0; i < f_in.size(); ++i) { f_out[i] = gelu_ref_scalar(f_in[i]); }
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

        for (std::size_t i = 0; i < got.size(); ++i)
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
        std::cout << "apply(view): GELU<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << rows << "x" << cols << " [" << case_name << "]\n";

        auto data = to_type<T>(fsrc);
        auto ref  = make_reference_gelu<T>(data);

        const basic::matrix_view<T, row_major> view(data.data(), rows, cols);
        auto rc = GELU::apply(view);
        if (!rc)
        {
            std::cerr << "Error: " << rc.error().message() << "\n";
            return;
        }

        expect_allclose<T>(std::vector<T>(data.begin(), data.end()), ref, cols);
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

        std::cout << "apply(tiled): GELU<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << rows << "x" << cols << " tiles " << tile_rows << "x" << tile_cols << " ["
                  << case_name << "]\n";

        auto host = to_type<T>(fsrc);
        const basic::matrix_view<T, row_major> bview(host.data(), rows, cols);

        auto tmat_expected = TM::construct_from(bview, tile_rows, tile_cols);
        if (!tmat_expected)
        {
            std::cerr << "Error: " << tmat_expected.error().message() << "\n";
            return;
        }

        auto& tmat = *tmat_expected;

        auto rc = GELU::apply(tmat);
        if (!rc)
        {
            std::cerr << "Error: " << rc.error().message() << "\n";
            return;
        }

        std::vector<T> got(rows * cols);
        auto v = tmat.view();

        for (std::size_t r = 0; r < rows; ++r)
        {
            auto row_tiles = v.ith_row(r);
            for (std::size_t c_idx = 0; c_idx < cols; ++c_idx)
            {
                const std::size_t tile_j = c_idx / tile_cols;
                const std::size_t inner  = c_idx % tile_cols;
                auto tile_span           = row_tiles.chunk(tile_j);
                got[(r * cols) + c_idx]  = tile_span[inner];
            }
        }

        auto ref = make_reference_gelu<T>(host);
        expect_allclose<T>(got, ref, cols);
        std::cout << "   OK\n\n";
    }

    inline constexpr std::size_t ROWS_PT = 16U;
    inline constexpr std::size_t COLS_PT = 24U;

    inline auto make_pytorch_input_16x24() -> std::vector<float>
    {
        const std::vector<float> seq = { -3.0F, -2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 3.0F };
        std::vector<float> tmp(ROWS_PT * COLS_PT);

        for (std::size_t i = 0; i < tmp.size(); ++i) { tmp[i] = seq[i % seq.size()]; }

        return tmp;
    }

    inline auto make_pytorch_gelu_expected_16x24() -> std::vector<float>
    {
        const std::array<float, 7U> lut = { -0.004049867391586304F, -0.045500099658966064F,
                                            -0.15865528583526611F,  0.0F,
                                            0.84134471416473389F,   1.95449995994567871F,
                                            2.99595022201538086F };

        std::vector<float> ref(ROWS_PT * COLS_PT);
        for (std::size_t i = 0; i < ref.size(); ++i) { ref[i] = lut[i % lut.size()]; }

        return ref;
    }

    template <typename T>
    auto expect_allclose_to_ref(
        const std::vector<T>& got,
        const std::vector<float>& ref_f,
        std::size_t cols) -> void
    {
        assert(got.size() == ref_f.size());

        const float abs_eps = 5e-3F;
        const float rel_eps = 5e-3F;

        for (std::size_t i = 0; i < got.size(); ++i)
        {
            float a = 0.0F;
            float b = ref_f[i];

            if constexpr (std::is_same_v<T, __bf16>)
            {
                bf16_to_fp32({ got.data() + i, 1U }, { &a, 1U });
            } else {
                a = got[i];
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
    auto run_apply_view_case_pytorch_pattern(
        const std::vector<float>& fsrc,
        const std::vector<float>& fref) -> void
    {
        std::cout << "apply(view): GELU<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << ROWS_PT << "x" << COLS_PT << " [view/pytorch_pattern_16x24]\n";

        auto data = to_type<T>(fsrc);

        const basic::matrix_view<T, row_major> view(data.data(), ROWS_PT, COLS_PT);
        auto rc = GELU::apply(view);
        if (!rc)
        {
            std::cerr << "Error: " << rc.error().message() << "\n";
            return;
        }

        expect_allclose_to_ref<T>(std::vector<T>(data.begin(), data.end()), fref, COLS_PT);

        std::cout << "   OK\n\n";
    }

    template <typename T>
    auto run_apply_tiled_case_pytorch_pattern(
        const std::vector<float>& fsrc,
        const std::vector<float>& fref,
        std::size_t tile_rows,
        std::size_t tile_cols) -> void
    {
        using TM = tiled::matrix<T, row_major, row_major>;

        std::cout << "apply(tiled): GELU<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> "
                  << ROWS_PT << "x" << COLS_PT << " tiles " << tile_rows << "x" << tile_cols
                  << " [tiled/pytorch_pattern_16x24]\n";

        auto host = to_type<T>(fsrc);
        const basic::matrix_view<T, row_major> bview(host.data(), ROWS_PT, COLS_PT);

        auto tmat_expected = TM::construct_from(bview, tile_rows, tile_cols);
        if (!tmat_expected)
        {
            std::cerr << "Error: " << tmat_expected.error().message() << "\n";
            return;
        }

        auto& tmat = *tmat_expected;

        auto rc = GELU::apply(tmat);
        if (!rc)
        {
            std::cerr << "Error: " << rc.error().message() << "\n";
            return;
        }

        std::vector<T> got(ROWS_PT * COLS_PT);
        auto v = tmat.view();

        for (std::size_t r = 0; r < ROWS_PT; ++r)
        {
            auto row_tiles = v.ith_row(r);
            for (std::size_t c_idx = 0; c_idx < COLS_PT; ++c_idx)
            {
                const std::size_t tile_j   = c_idx / tile_cols;
                const std::size_t inner    = c_idx % tile_cols;
                auto tile_span             = row_tiles.chunk(tile_j);
                got[(r * COLS_PT) + c_idx] = tile_span[inner];
            }
        }

        expect_allclose_to_ref<T>(got, fref, COLS_PT);
        std::cout << "   OK\n\n";
    }

    inline auto run_all_gelu_tests() -> void
    {
        {
            const std::size_t rows = 4U;
            const std::size_t cols = 7U;
            auto mixed             = make_mixed_pattern<float>(rows, cols);

            run_apply_view_case<float>(rows, cols, "view/mixed small", mixed);
            run_apply_view_case<__bf16>(rows, cols, "view/mixed small", mixed);

            auto neg = make_const<float>(rows, cols, -1.5F);
            run_apply_view_case<float>(rows, cols, "view/const negative", neg);
            run_apply_view_case<__bf16>(rows, cols, "view/const negative", neg);

            auto pos = make_const<float>(rows, cols, 2.5F);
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

        {
            auto fsrc = make_pytorch_input_16x24();
            auto fref = make_pytorch_gelu_expected_16x24();

            run_apply_view_case_pytorch_pattern<float>(fsrc, fref);
            run_apply_tiled_case_pytorch_pattern<float>(fsrc, fref, TR_F, TC_F);
            run_apply_view_case_pytorch_pattern<__bf16>(fsrc, fref);
            run_apply_tiled_case_pytorch_pattern<__bf16>(fsrc, fref, TR_F, TC_F);
        }

        std::cout << "All GELU tests completed.\n";
    }

} // namespace test_gelu_detail

inline auto test_gelu() -> void { test_gelu_detail::run_all_gelu_tests(); }
