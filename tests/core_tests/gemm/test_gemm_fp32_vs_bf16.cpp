#ifndef __AVX512F__
#include <cstdio>
int main() { std::puts("skipped: this test needs AVX-512"); return 0; }
#else
#include "core/simd/avx512_fma.hpp"
#include "core/simd/dispatcher.hpp"

#include <cmath>
#include <cstring>
#include <print>
#include <vector>

static float bf16_to_f32_scalar(const __bf16* p) {
    uint16_t b; memcpy(&b, p, 2);
    uint32_t e = (uint32_t)b << 16;
    float f; memcpy(&f, &e, 4); return f;
}

// Interleave B rows pairwise for dpbf16 kernel
static void interleave_row_pairs(const __bf16* src, __bf16* dst, int K, int N) {
    for (int k = 0; k < K; k += 2)
        for (int n = 0; n < N; n++) {
            dst[(k * N) + 2*n + 0] = src[(k)*N + n];
            dst[(k * N) + 2*n + 1] = src[(k+1)*N + n];
        }
}

static bool run_test(int M, int K, int N, int a_col_cap_extra, const char* label)
{
    // a_col_cap = K + extra simulates padding in the tiled A matrix
    const int a_col_cap = K + a_col_cap_extra;

    std::vector<__bf16> A(M * a_col_cap, __bf16{0}); // stride = a_col_cap
    std::vector<__bf16> B(K * N), B_interleaved(K * N);
    std::vector<float>  bias(N), C_ref(M * N, 0.f), C_dpbf16(M * N, 0.f), C_fp32(M * N, 0.f);

    // Fill A (only K columns per row; padding stays zero)
    for (int m = 0; m < M; m++)
        for (int k = 0; k < K; k++)
            A[m * a_col_cap + k] = static_cast<__bf16>(0.1f * ((((m*K+k)) % 20) - 10));
    for (int i = 0; i < K * N; i++) B[i] = static_cast<__bf16>(0.05f * ((i % 13) - 6));
    for (int i = 0; i < N; i++)     bias[i] = 0.01f * i;

    // Reference (double, row stride = a_col_cap)
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = bias[n];
            for (int k = 0; k < K; k++)
                acc += (double)bf16_to_f32_scalar(&A[m*a_col_cap+k])
                     * (double)bf16_to_f32_scalar(&B[k*N+n]);
            C_ref[m*N+n] = (float)acc;
        }

    // FP32 path: convert whole A buffer (stride=a_col_cap) then call kernel
    {
        std::vector<float> Af(M * a_col_cap), Bf(K * N);
        simd::dispatch::convert_bf16_to_fp32(A.data(), Af.data(), M * a_col_cap);
        simd::dispatch::convert_bf16_to_fp32(B.data(), Bf.data(), K * N);
        simd::avx512::gemm_rm_rm_tm_fp32_bias(
            C_fp32.data(), Af.data(), Bf.data(), bias.data(),
            M, K, N, a_col_cap, N, false);
    }

    // DPBF16 path with properly interleaved B
    interleave_row_pairs(B.data(), B_interleaved.data(), K, N);
    {
        // DPBF16 A stride is a_col_cap (half-pairs)
        simd::avx512::gemm_rm_rm_pack_bias(
            C_dpbf16.data(), A.data(), B_interleaved.data(), bias.data(),
            M, a_col_cap, K, N, false);
    }

    std::println("--- {} (M={} K={} N={} a_col_cap={}) ---", label, M, K, N, a_col_cap);
    bool fp32_bad = false, dpbf16_bad = false;
    for (int m = 0; m < M; m++) {
        float ref = C_ref[m*N], fp = C_fp32[m*N], dp = C_dpbf16[m*N];
        float fp_diff = std::abs(ref - fp), dp_diff = std::abs(ref - dp);
        if (fp_diff > 0.3f) fp32_bad = true;
        if (dp_diff > 0.3f) dpbf16_bad = true;
        std::println("  row{}: ref={:.4f}  fp32={:.4f}(d={:.4f}){}  dpbf16={:.4f}(d={:.4f}){}",
            m, ref, fp, fp_diff, fp_diff > 0.3f ? "***" : "   ",
            dp, dp_diff, dp_diff > 0.3f ? "***" : "   ");
    }
    std::println("  FP32: {}  DPBF16: {}", fp32_bad ? "WRONG" : "OK", dpbf16_bad ? "WRONG" : "OK");
    return !fp32_bad && !dpbf16_bad;
}

int main()
{
    bool ok = true;
    ok &= run_test(4, 32, 32, 0,  "no padding");
    ok &= run_test(4, 32, 32, 32, "a_col_cap=64 (padded)");
    ok &= run_test(4, 32, 32, 16, "a_col_cap=48 (padded)");
    std::println("\nOverall: {}", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

#endif // __AVX512F__
