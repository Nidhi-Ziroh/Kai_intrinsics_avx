#include "components/embedding/patch_embedding.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/utils/random.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <memory>
#include <print>
#include <type_traits>
#include <utility>
#include <vector>

inline void assert_eq(float a, float b, const char* msg)
{
    if (std::fabs(a - b) > 1e-5F)
    {
        std::println("ASSERT FAIL [{}]: {} != {}", msg, a, b);
        std::abort();
    }
}

inline auto copy_mat(const basic::matrix<float, row_major>& src) -> basic::matrix<float, row_major>
{
    auto m_exp = basic::matrix<float, row_major>::construct(src.rows(), src.cols());
    auto m     = std::move(*m_exp);
    for (size_t i = 0; i < src.rows(); ++i)
    {
        for (size_t j = 0; j < src.cols(); ++j) { m[i, j] = src[i, j]; }
    }
    return m;
}

inline void test_patch_embed_for_vit()
{
    using mat = tiled::matrix<float, row_major, row_major>;

    std::println("===== ViT Patch Embedding Test =====");

    constexpr size_t H = 224;
    constexpr size_t W = 224;

    constexpr size_t Cin  = 3;
    constexpr size_t Cout = 768;

    constexpr size_t Kh = 16;
    constexpr size_t Kw = 16;

    constexpr size_t Sh = 16;
    constexpr size_t Sw = 16;

    constexpr size_t H_out  = H / Sh;
    constexpr size_t W_out  = W / Sw;
    constexpr size_t HW_out = H_out * W_out;

    /* ---------------- Input ---------------- */

    auto in_exp = mat::construct(Cin, H * W, 1, 256);
    auto input  = std::move(*in_exp);

    fill_random<float>(input.data());

    auto iv = input.view();

    /* ---------------- Kernel ---------------- */

    auto k_exp  = mat::construct(Cout, Cin * Kh * Kw, 64, 64);
    auto kernel = std::move(*k_exp);

    fill_random<float>(kernel.data());

    /* keep a reference copy (since patch_embed moves it) */

    auto kernel_ref_exp = mat::construct(Cout, Cin * Kh * Kw, 64, 64);
    auto kernel_ref     = std::move(*kernel_ref_exp);

    for (size_t i = 0; i < Cout; ++i)
        for (size_t j = 0; j < Cin * Kh * Kw; ++j)
            kernel_ref[i, j] = kernel[i, j];

    /* ---------------- Patch Embed ---------------- */

    auto patch_exp = component::patch_embed<float, row_major>::construct(
        std::move(kernel),
        H,
        W,
        Kh,
        Kw,
        Sh,
        Sw);

    if (!patch_exp)
    {
        std::println("patch_embed construct failed!");
        std::abort();
    }

    auto patch = std::move(*patch_exp);

    /* ---------------- Output ---------------- */

    auto out_exp = mat::construct(Cout, HW_out, 64, 64);
    auto out     = std::move(*out_exp);

    auto state = patch.apply(input, out);

    if (!state)
    {
        std::println("patch apply failed!");
        std::abort();
    }

    /* ---------------- Reference computation ---------------- */

    auto ref_exp = mat::construct(Cout, HW_out, 64, 64);
    auto ref     = std::move(*ref_exp);

    for (size_t oy = 0; oy < H_out; ++oy)
    {
        for (size_t ox = 0; ox < W_out; ++ox)
        {
            const size_t patch_idx = oy * W_out + ox;

            const int64_t base_y = oy * Sh;
            const int64_t base_x = ox * Sw;

            for (size_t oc = 0; oc < Cout; ++oc)
            {
                const std::span<const float> weight_row{
                    &kernel_ref[oc,0],
                    kernel_ref.cols()
                };

                float sum = 0.0f;

                for (size_t linear_index = 0;
                     linear_index < Cin * Kh * Kw;
                     ++linear_index)
                {
                    const size_t channel_index = linear_index / (Kh * Kw);
                    const size_t spatial_index = linear_index % (Kh * Kw);

                    const size_t ky = spatial_index / Kw;
                    const size_t kx = spatial_index % Kw;

                    const size_t iy = base_y + ky;
                    const size_t ix = base_x + kx;

                    const size_t hw = iy * W + ix;

                    float x = iv[channel_index, hw];
                    float w = weight_row[linear_index];

                    sum += x * w;
                }

                ref[oc, patch_idx] = sum;
            }
        }
    }

    /* ---------------- Verification ---------------- */

    logging::print_matrix(out, "cpp output");
    logging::print_matrix(ref, "reference output");

    for (size_t oc = 0; oc < Cout; ++oc)
    {
        for (size_t p = 0; p < HW_out; ++p)
        {
            float got = out[oc, p];
            float exp = ref[oc, p];

            if (std::fabs(got - exp) > 1e-3F)
            {
                std::println(
                    "Mismatch oc={} patch={} got={} expected={}",
                    oc, p, got, exp);
                std::abort();
            }
        }
    }

    std::println("ViT patch embedding PASS");
}

int main()
{
    test_patch_embed_for_vit();
    return 0;
}

// tested:
// single-channel correctness
// multi-channel isolation
// mixed-channel linearity
// signed kernels
// masking interaction
// stride correctness