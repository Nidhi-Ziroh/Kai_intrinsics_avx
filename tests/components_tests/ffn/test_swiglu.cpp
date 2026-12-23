#include "bin_loader.hpp"
#include "components/config/config.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/swiglu/swiglu.hpp"
#include "components/shared_storage/shared_storage.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

    inline auto
    fp32_to_tiled_bf16(const std::vector<float>& src, std::size_t rows, std::size_t cols)
        -> tiled::matrix<__bf16, row_major, row_major>
    {
        const std::size_t tile_r = std::min(rows, configs::dims::BLOCK_X_ROWS);
        const std::size_t tile_c = std::min(cols, configs::dims::BLOCK_X_COLS);

        auto mat =
            *tiled::matrix<__bf16, row_major, row_major>::construct(rows, cols, tile_r, tile_c);

        auto v = mat.view();
        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j)
            {
                v[i, j] = _mm_cvtness_sbh(src[(i * cols) + j]);
            }
        }

        return mat;
    }

    inline auto run_test_swiglu() -> int

    {
        constexpr std::size_t S = 32;
        constexpr std::size_t D = 2048;
        constexpr std::size_t H = 8192;

        const std::string base = std::string(TEST_DATA_DIR) + "/swiglu_S32_D2048_H8192/";

        // 1. Load reference data
        auto x_f   = load_bin_f32(base + "x.bin", S * D);
        auto w1_f  = load_bin_f32(base + "w1.bin", D * H);
        auto w2_f  = load_bin_f32(base + "w2.bin", D * H);
        auto w3_f  = load_bin_f32(base + "w3.bin", H * D);
        auto y_ref = load_bin_f32(base + "y.bin", S * D);

        // 2. Convert to tiled BF16
        auto x  = fp32_to_tiled_bf16(x_f, S, D);
        auto w1 = fp32_to_tiled_bf16(w1_f, D, H);
        auto w2 = fp32_to_tiled_bf16(w2_f, D, H);
        auto w3 = fp32_to_tiled_bf16(w3_f, H, D);

        // 3. Shared storage (size by MAX seq)
        constexpr std::size_t MAX_S = configs::dims::BLOCK_FFN_W1_OUT_ROWS;

        auto storage = std::make_shared<storage::ffn_shared_storage>(
            *storage::ffn_shared_storage::construct(H, D, MAX_S));

        // 4. Build SwiGLU
        auto model_cfg = configs::model_config::construct(
            S,     // seq_len (input length)
            MAX_S, // context_len (buffer capacity)
            D,     // vector_dim
            1,     // num_heads
            1,     // num_kv_heads
            1,     // num_blocks
            1000000.0F,
            1e-06F,
            H,    // inner_dim
            1000, // vocab_len
            "swiglu_test",
            32,
            {} // eos_ids
        );

        auto layer = *swiglu::construct(model_cfg, std::move(w1), std::move(w2), std::move(w3));

        // 5. Run forward
        auto out_bf16 = layer.forward(x.view());

        // 6. Compare with reference
        float max_diff = 0.0F;
        auto out       = out_bf16;

        for (std::size_t i = 0; i < S; ++i)
        {
            for (std::size_t j = 0; j < D; ++j)
            {
                const auto got = _mm_cvtsbh_ss(out[i, j]);
                const auto ref = y_ref[(i * D) + j];
                max_diff       = std::max(max_diff, std::fabs(got - ref));
            }
        }

        std::cout << "Max abs diff = " << max_diff << "\n";

        if (max_diff < 1e-2F) { std::cout << "SWIGLU TEST PASSED\n"; }
        else
        {
            std::cout << "SWIGLU TEST FAILED\n";
        }

        return 0;
    }
} // namespace

auto main() -> int
{
    std::cout << "[TEST] SwiGLU\n";
    return run_test_swiglu();
}