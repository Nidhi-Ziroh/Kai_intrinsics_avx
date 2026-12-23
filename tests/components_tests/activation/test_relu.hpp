#pragma once

#include "../../../components/activation/relu.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"

#include <cassert>
#include <cstddef>
#include <iostream>
#include <type_traits>
#include <vector>

namespace test_relu_detail {

    inline constexpr std::size_t TR_F      = 16U;
    inline constexpr std::size_t TC_F      = 16U;
    inline constexpr std::size_t TR_TAIL_F = 4U;
    inline constexpr std::size_t TC_TAIL_F = 8U;

    template <typename T>
    auto make_mixed_pattern(std::size_t rows, std::size_t cols) -> std::vector<T>
    {
        const std::vector<float> seq = { -3.0F, -1.0F, 0.0F, 1.0F, 3.0F };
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

    inline auto relu_ref(float x) -> float { return x > 0.0F ? x : 0.0F; }

    template <typename T>
    auto make_reference(const std::vector<T>& in) -> std::vector<T>
    {
        std::vector<T> out(in.size());

        if constexpr (std::is_same_v<T, float>)
        {
            for (std::size_t i = 0U; i < in.size(); ++i) { out[i] = relu_ref(in[i]); }
        } else {
            std::vector<float> f(in.size());
            std::vector<float> g(in.size());
            bf16_to_fp32({ in.data(), in.size() }, { f.data(), f.size() });
            for (std::size_t i = 0U; i < f.size(); ++i) { g[i] = relu_ref(f[i]); }
            fp32_to_bf16({ g.data(), g.size() }, { out.data(), out.size() });
        }

        return out;
    }

    template <typename T>
    auto expect_equal(const std::vector<T>& a, const std::vector<T>& b) -> void
    {
        assert(a.size() == b.size());

        for (std::size_t i = 0U; i < a.size(); ++i)
        {
            float x = 0.0F;
            float y = 0.0F;

            if constexpr (std::is_same_v<T, __bf16>)
            {
                bf16_to_fp32({ a.data() + i, 1U }, { &x, 1U });
                bf16_to_fp32({ b.data() + i, 1U }, { &y, 1U });
            } else {
                x = a[i];
                y = b[i];
            }

            assert(x == y);
        }
    }

    template <typename T>
    auto run_view(std::size_t r, std::size_t c) -> void
    {
        std::cout << "apply(view): ReLU<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> " << r
                  << "x" << c << "\n";

        auto data = make_mixed_pattern<T>(r, c);
        auto ref  = make_reference<T>(data);

        basic::matrix_view<T, row_major> view(data.data(), r, c);
        auto rc = ReLU::apply(view);
        assert(rc);

        expect_equal(data, ref);
        std::cout << "   OK\n\n";
    }

    template <typename T>
    auto run_tiled(std::size_t r, std::size_t c, std::size_t tr, std::size_t tc) -> void
    {
        using TM = tiled::matrix<T, row_major, row_major>;

        std::cout << "apply(tiled): ReLU<" << (std::is_same_v<T, float> ? "f" : "bf16") << "> " << r
                  << "x" << c << " tiles " << tr << "x" << tc << "\n";

        auto host = make_mixed_pattern<T>(r, c);
        basic::matrix_view<T, row_major> bview(host.data(), r, c);

        auto tmat_e = TM::construct_from(bview, tr, tc);
        assert(tmat_e);

        auto& tmat = *tmat_e;
        auto rc    = ReLU::apply(tmat);
        assert(rc);

        std::vector<T> got(r * c);
        auto v = tmat.view();

        for (std::size_t i = 0U; i < r; ++i)
        {
            auto row = v.ith_row(i);
            for (std::size_t j = 0U; j < c; ++j) { got[(i * c) + j] = row.chunk(j / tc)[j % tc]; }
        }

        auto ref = make_reference<T>(host);
        expect_equal(got, ref);
        std::cout << "   OK\n\n";
    }

    inline auto run_all() -> void
    {
        run_view<float>(4U, 7U);
        run_view<__bf16>(4U, 7U);

        run_view<float>(5U, 20U);
        run_view<__bf16>(5U, 20U);

        run_tiled<float>(32U, 48U, TR_F, TC_F);
        run_tiled<__bf16>(32U, 48U, TR_F, TC_F);

        run_tiled<float>(7U, 19U, TR_TAIL_F, TC_TAIL_F);
        run_tiled<__bf16>(7U, 19U, TR_TAIL_F, TC_TAIL_F);

        std::cout << "All ReLU tests completed.\n";
    }

} // namespace test_relu_detail

inline auto test_relu() -> void { test_relu_detail::run_all(); }
