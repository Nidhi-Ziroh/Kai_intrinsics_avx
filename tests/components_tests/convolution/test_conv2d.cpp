#include "components/convolution/conv2d/conv2d.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/random.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

namespace {
    inline auto close_f32(float a, float b) -> bool { return std::fabs(a - b) <= 0.01F; }

    inline void print_mis(std::size_t idx, float got, float exp)
    {
        const auto rg = std::round(got * 100.0F) / 100.0F;
        const auto re = std::round(exp * 100.0F) / 100.0F;

        std::cout << "FAILED idx=" << idx << " got=" << rg << " expected=" << re << "\n";
    }

    void run_vit_patch_test()
    {
        std::cout << "ViT Patch Embedding Test → ";

        using mat = tiled::matrix<float, row_major, row_major>;

        constexpr std::size_t H    = 224;
        constexpr std::size_t W    = 224;
        constexpr std::size_t Cin  = 3;
        constexpr std::size_t Cout = 768;

        constexpr std::size_t Kh = 16;
        constexpr std::size_t Kw = 16;

        constexpr std::size_t Sh = 16;
        constexpr std::size_t Sw = 16;

        constexpr std::size_t H_out = 14;
        constexpr std::size_t W_out = 14;

        constexpr std::size_t HW    = H * W;
        constexpr std::size_t Kflat = Cin * Kh * Kw;

        /* ---------------- Input ---------------- */

        mat in = *mat::construct(Cin, HW, Cin, HW);

        fill_random(std::span{ in.data() });

        /* ---------------- Weights ---------------- */

        mat Wmat = *mat::construct(Cout, Kflat, Cout, Kflat);

        fill_random(std::span{ Wmat.data() });

        /* keep copy for reference computation */
        mat Wcopy = *mat::construct(Cout, Kflat, Cout, Kflat);

        for (std::size_t oc = 0; oc < Cout; oc++)
        {
            for (std::size_t k = 0; k < Kflat; k++) { Wcopy[oc, k] = Wmat[oc, k]; }
        }
        const std::vector<float> bias(Cout, 0.0F);

        auto conv_opt = Conv2D<float, row_major>::construct(
            std::move(Wmat),
            Cin,
            Kh,
            Kw,
            Sh,
            Sw,
            padding2d_kind::valid,
            bias);

        if (!conv_opt)
        {
            std::cout << "FAIL (construct)\n";
            return;
        }

        auto conv = std::move(*conv_opt);

        /* ---------------- Output ---------------- */

        mat out = *mat::construct(Cout, H_out * W_out, Cout, H_out * W_out);

        auto state = conv.apply(in.view(), H, W, out);

        if (!state)
        {
            std::cout << "FAIL (apply)\n";
            return;
        }

        /* ---------------- Reference Output ---------------- */

        mat ref = *mat::construct(Cout, H_out * W_out, Cout, H_out * W_out);

        for (size_t py = 0; py < H_out; py++)
        {
            for (size_t px = 0; px < W_out; px++)
            {
                const size_t patch_index = (py * W_out) + px;

                for (size_t oc = 0; oc < Cout; oc++)
                {
                    float sum = 0.0F;

                    for (size_t ky = 0; ky < Kh; ky++)
                    {
                        for (size_t kx = 0; kx < Kw; kx++)
                        {
                            const size_t iy = (py * Sh) + ky;
                            const size_t ix = (px * Sw) + kx;

                            const size_t hw = (iy * W) + ix;

                            for (size_t c = 0; c < Cin; c++)
                            {
                                const float x = in[c, hw];

                                const size_t widx = (c * Kh * Kw) + (ky * Kw) + kx;

                                const float w = Wcopy[oc, widx];

                                sum += x * w;
                            }
                        }
                    }

                    ref[oc, patch_index] = sum;
                }
            }
        }

        /* ---------------- Verify ---------------- */

        bool ok         = true;
        std::size_t idx = 0;

        for (std::size_t oc = 0; oc < Cout; oc++)
        {
            for (std::size_t hw = 0; hw < ref.cols(); hw++)
            {
                const auto got = out[oc, hw];
                const auto exp = ref[oc, hw];

                if (!close_f32(got, exp))
                {
                    print_mis(idx, got, exp);
                    ok = false;
                }

                idx++;
            }
        }

        if (ok)
        {
            std::cout << "PASS\n";

            std::cout << "\n===== INPUT MATRIX =====\n";
            logging::print_matrix(in, "input");

            std::cout << "\n===== CPP OUTPUT =====\n";
            logging::print_matrix(out, "cpp output");

            std::cout << "\n===== REFERENCE OUTPUT =====\n";
            logging::print_matrix(ref, "reference");
        }
        else
        {
            std::cout << "FAIL\n";
        }
    }
} // namespace

int main()
{
    run_vit_patch_test();
    return 0;
}