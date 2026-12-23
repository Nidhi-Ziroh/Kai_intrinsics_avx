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

static float bf16_to_f32_s(const __bf16* p) {
    uint16_t b; memcpy(&b, p, 2);
    uint32_t e = (uint32_t)b << 16;
    float f; memcpy(&f, &e, 4); return f;
}

// Interleave B rows pairwise for dpbf16 gemv
static void interleave_row_pairs(const __bf16* src, __bf16* dst, int K, int N) {
    for (int k = 0; k < K; k += 2)
        for (int n = 0; n < N; n++) {
            dst[(k * N) + 2*n + 0] = src[(k)*N + n];
            dst[(k * N) + 2*n + 1] = src[(k+1)*N + n];
        }
}

static bool run_test(int K, int N, int a_col_cap_extra, const char* label)
{
    const int a_col_cap = K + a_col_cap_extra;  // simulates tile column padding

    std::vector<__bf16> A(a_col_cap, __bf16{0}); // stride = a_col_cap
    std::vector<__bf16> B(K * N), B_interleaved(K * N);
    std::vector<float>  bias(N), C_ref(N, 0.f), C_pack(N, 0.f), C_fp32(N, 0.f);

    for (int k = 0; k < K; k++)
        A[k] = static_cast<__bf16>(0.1f * ((k % 20) - 10));
    for (int i = 0; i < K * N; i++) B[i] = static_cast<__bf16>(0.05f * ((i % 13) - 6));
    for (int i = 0; i < N; i++)     bias[i] = 0.01f * i;

    // Reference (double precision, reads K elements with stride a_col_cap)
    for (int n = 0; n < N; n++) {
        double acc = bias[n];
        for (int k = 0; k < K; k++)
            acc += (double)bf16_to_f32_s(&A[k]) * (double)bf16_to_f32_s(&B[k*N+n]);
        C_ref[n] = (float)acc;
    }

    // FP32 path: convert A (a_col_cap elements) and B
    {
        std::vector<float> Af(a_col_cap), Bf(K * N);
        simd::dispatch::convert_bf16_to_fp32(A.data(), Af.data(), a_col_cap);
        simd::dispatch::convert_bf16_to_fp32(B.data(), Bf.data(), K * N);
        simd::avx512::gemv_rm_rm_fp32_bias(
            C_fp32.data(), Af.data(), Bf.data(), bias.data(),
            K, N, false);
    }

    // DPBF16 pack path with properly interleaved B
    interleave_row_pairs(B.data(), B_interleaved.data(), K, N);
    simd::avx512::gemv_rm_rm_pack_bias(
        C_pack.data(), A.data(), B_interleaved.data(), bias.data(),
        K, N, false);

    std::println("--- {} (K={} N={} a_col_cap={}) ---", label, K, N, a_col_cap);
    bool fp32_bad = false, pack_bad = false;
    for (int n = 0; n < std::min(N, 4); n++) {
        float ref = C_ref[n], fp = C_fp32[n], pk = C_pack[n];
        float fp_diff = std::abs(ref - fp), pk_diff = std::abs(ref - pk);
        if (fp_diff > 0.3f) fp32_bad = true;
        if (pk_diff > 0.3f) pack_bad = true;
        std::println("  [{}]: ref={:.4f}  fp32={:.4f}(d={:.4f}){}  pack={:.4f}(d={:.4f}){}",
            n, ref, fp, fp_diff, fp_diff > 0.3f ? "***" : "   ",
            pk, pk_diff, pk_diff > 0.3f ? "***" : "   ");
    }
    std::println("  FP32: {}  PACK: {}", fp32_bad ? "WRONG" : "OK", pack_bad ? "WRONG" : "OK");
    return !fp32_bad && !pack_bad;
}

int main()
{
    bool ok = true;
    ok &= run_test(32, 32, 0,  "no padding (K=N=32)");
    ok &= run_test(32, 32, 16, "a_col_cap=48");
    ok &= run_test(32, 32, 32, "a_col_cap=64");
    ok &= run_test(128, 128, 0, "K=N=128 no pad");
    ok &= run_test(128, 128, 64, "K=128 N=128 a_col_cap=192");
    std::println("\nOverall: {}", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

#endif // __AVX512F__
