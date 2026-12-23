// amx_bf16_gemm.cpp
// C++23 implementation of BF16 matrix multiplication using Intel AMX (TDPBF16PS)
// Handles arbitrary matrix sizes including edge cases: M<16, K<32, N<16
//
// Compile:
//   g++ -std=c++23 -O2 -mamx-tile -mamx-bf16 -march=sapphirerapids amx_bf16_gemm.cpp -o
//   amx_bf16_gemm
//
// Requires: Intel Xeon (Sapphire Rapids or later) with AMX support, Linux 5.16+

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <print>
#include <span>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

// ════════════════════════════════════════════════════════════════
// Constants — AMX tile dimension limits
// ════════════════════════════════════════════════════════════════
inline constexpr int TILE_M = 16; // max rows    (A and C)
inline constexpr int TILE_K = 32; // max columns (A) / rows×2 (B VNNI)
inline constexpr int TILE_N = 16; // max columns (C, in FP32 elements)

// ════════════════════════════════════════════════════════════════
// BF16 type and conversion helpers
// ════════════════════════════════════════════════════════════════
using bf16_t = std::uint16_t;

[[nodiscard]] constexpr bf16_t float_to_bf16(float f) noexcept
{
    std::uint32_t bits{};
    std::memcpy(&bits, &f, sizeof(float));
    // Round to nearest even
    std::uint32_t rounding_bias = ((bits >> 16) & 1) + 0x7FFFu;
    return static_cast<bf16_t>((bits + rounding_bias) >> 16);
}

[[nodiscard]] constexpr float bf16_to_float(bf16_t bf) noexcept
{
    std::uint32_t bits = static_cast<std::uint32_t>(bf) << 16;
    float f{};
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// ════════════════════════════════════════════════════════════════
// AMX permission request (Linux arch_prctl)
// ════════════════════════════════════════════════════════════════
inline constexpr unsigned long ARCH_REQ_XCOMP_PERM = 0x1023;
inline constexpr unsigned long XFEATURE_XTILEDATA  = 18;

[[nodiscard]] bool request_amx_permission() noexcept
{
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

// ════════════════════════════════════════════════════════════════
// Tile configuration
// ════════════════════════════════════════════════════════════════
//
// AMX uses a 64-byte TILECFG structure to define tile dimensions.
// For TDPBF16PS (C += A·B where A,B are BF16, C is FP32):
//
//   Tile 0 — C accumulator : rows = m,          colsb = n × 4
//   Tile 1 — A source      : rows = m,          colsb = k_padded × 2
//   Tile 2 — B source VNNI : rows = k_padded/2, colsb = n × 4
//
// Constraint: tile1.colsb == tile2.rows × 4
//
struct alignas(64) TileConfig
{
    std::uint8_t palette   = 1;
    std::uint8_t start_row = 0;
    std::uint8_t reserved[14]{};
    std::uint16_t colsb[16]{};
    std::uint8_t rows[16]{};
};

void configure_tiles(int m, int k, int n)
{
    // K must be even for VNNI pairing; pad up if odd
    int k_padded = (k + 1) & ~1;

    TileConfig cfg{};

    // Tile 0: C (FP32 accumulator)
    cfg.rows[0]  = static_cast<std::uint8_t>(m);
    cfg.colsb[0] = static_cast<std::uint16_t>(n * sizeof(float));

    // Tile 1: A (BF16, row-major, k_padded elements per row)
    cfg.rows[1]  = static_cast<std::uint8_t>(m);
    cfg.colsb[1] = static_cast<std::uint16_t>(k_padded * sizeof(bf16_t));

    // Tile 2: B (BF16, VNNI layout, k_padded/2 rows, n dwords per row)
    cfg.rows[2]  = static_cast<std::uint8_t>(k_padded / 2);
    cfg.colsb[2] = static_cast<std::uint16_t>(n * sizeof(float));

    _tile_loadconfig(&cfg);
}

// ════════════════════════════════════════════════════════════════
// VNNI repacking for B matrix
// ════════════════════════════════════════════════════════════════
//
// AMX TDPBF16PS expects B in VNNI format where consecutive K-pairs
// are interleaved per output column:
//
//   VNNI row r, column position n contains:
//     { B_original[2r][n],  B_original[2r+1][n] }  as a BF16 pair (dword)
//
// Memory layout (bf16 elements, row stride = 2 × n_cur):
//   vnni[r * 2*N + n*2 + 0] = B[2r  ][n]
//   vnni[r * 2*N + n*2 + 1] = B[2r+1][n]
//
void pack_b_to_vnni(
    const bf16_t* __restrict__ B_src,
    bf16_t* __restrict__ B_vnni,
    int K,
    int N,
    int ldb)
{
    int K_padded    = (K + 1) & ~1;
    int vnni_stride = 2 * N; // bf16 elements per VNNI row

    std::memset(B_vnni, 0, static_cast<std::size_t>(K_padded / 2) * vnni_stride * sizeof(bf16_t));

    for (int k = 0; k < K; ++k)
    {
        int vnni_row  = k / 2;
        int vnni_pair = k & 1; // 0 or 1 within the pair
        for (int n = 0; n < N; ++n)
        {
            B_vnni[vnni_row * vnni_stride + n * 2 + vnni_pair] = B_src[k * ldb + n];
        }
    }
}

// ════════════════════════════════════════════════════════════════
// Core AMX BF16 GEMM
// ════════════════════════════════════════════════════════════════
//
// Computes: C(M×N) += A(M×K) · B(K×N)
//
//   A:   row-major BF16, stride lda (bf16 elements)
//   B:   row-major BF16, stride ldb (bf16 elements)
//   C:   row-major FP32, stride ldc (fp32 elements)
//
// The computation is tiled into blocks of at most (TILE_M × TILE_K × TILE_N).
// Edge tiles where m < 16, k < 32, or n < 16 are handled by:
//   1. Configuring AMX tiles with the actual sub-tile dimensions
//   2. Zero-padding A to even K and repacking B into VNNI format
//
void amx_bf16_gemm(
    const bf16_t* __restrict__ A,
    const bf16_t* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc)
{
    // Scratch buffers for tile loads (aligned to 64 bytes for AMX)
    alignas(64) bf16_t a_buf[TILE_M * TILE_K]{};
    alignas(64) bf16_t b_buf[(TILE_K / 2) * (TILE_N * 2)]{};
    alignas(64) float c_buf[TILE_M * TILE_N]{};

    for (int m0 = 0; m0 < M; m0 += TILE_M)
    {
        int m_cur = std::min(TILE_M, M - m0);

        for (int n0 = 0; n0 < N; n0 += TILE_N)
        {
            int n_cur = std::min(TILE_N, N - n0);

            // Load the current C block into the scratch buffer
            std::memset(c_buf, 0, sizeof(c_buf));
            for (int i = 0; i < m_cur; ++i)
            {
                for (int j = 0; j < n_cur; ++j)
                {
                    c_buf[i * TILE_N + j] = C[(m0 + i) * ldc + (n0 + j)];
                }
            }

            // Accumulate over K dimension in TILE_K-sized chunks
            for (int k0 = 0; k0 < K; k0 += TILE_K)
            {
                int k_cur    = std::min(TILE_K, K - k0);
                int k_padded = (k_cur + 1) & ~1;

                // ── Configure tiles for this block's dimensions ──
                configure_tiles(m_cur, k_cur, n_cur);

                // ── Pack A sub-block: m_cur × k_padded (zero-padded) ──
                std::memset(a_buf, 0, sizeof(a_buf));
                for (int i = 0; i < m_cur; ++i)
                {
                    std::memcpy(
                        &a_buf[i * k_padded],
                        &A[(m0 + i) * lda + k0],
                        static_cast<std::size_t>(k_cur) * sizeof(bf16_t));
                }

                // ── Pack B sub-block into VNNI format ──
                pack_b_to_vnni(&B[k0 * ldb + n0], b_buf, k_cur, n_cur, ldb);

                // ── Load tiles ──
                _tile_loadd(0, c_buf, TILE_N * static_cast<int>(sizeof(float)));
                _tile_loadd(1, a_buf, k_padded * static_cast<int>(sizeof(bf16_t)));
                _tile_loadd(2, b_buf, n_cur * static_cast<int>(sizeof(float)));

                // ── Tile dot-product: C += A · B ──
                _tile_dpbf16ps(0, 1, 2);

                // ── Store C tile back to scratch ──
                _tile_stored(0, c_buf, TILE_N * static_cast<int>(sizeof(float)));
            }

            // Write the accumulated C block back to the output matrix
            for (int i = 0; i < m_cur; ++i)
            {
                for (int j = 0; j < n_cur; ++j)
                {
                    C[(m0 + i) * ldc + (n0 + j)] = c_buf[i * TILE_N + j];
                }
            }
        }
    }

    _tile_release();
}

// ════════════════════════════════════════════════════════════════
// Convenience wrapper:  C = A × B  (allocates output)
// ════════════════════════════════════════════════════════════════
[[nodiscard]]
std::vector<float>
amx_bf16_matmul(std::span<const bf16_t> A, std::span<const bf16_t> B, int M, int K, int N)
{
    if (std::ssize(A) < static_cast<std::ptrdiff_t>(M) * K)
        throw std::invalid_argument("A span too small for M×K");
    if (std::ssize(B) < static_cast<std::ptrdiff_t>(K) * N)
        throw std::invalid_argument("B span too small for K×N");

    std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
    amx_bf16_gemm(
        A.data(),
        B.data(),
        C.data(),
        M,
        N,
        K,
        /*lda=*/K,
        /*ldb=*/N,
        /*ldc=*/N);
    return C;
}

// ════════════════════════════════════════════════════════════════
// Scalar reference implementation (for verification)
// ════════════════════════════════════════════════════════════════
[[nodiscard]]
std::vector<float>
reference_bf16_matmul(std::span<const bf16_t> A, std::span<const bf16_t> B, int M, int K, int N)
{
    std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                acc += bf16_to_float(A[i * K + k]) * bf16_to_float(B[k * N + j]);
            }
            C[i * N + j] = acc;
        }
    }
    return C;
}

// ════════════════════════════════════════════════════════════════
// Test harness
// ════════════════════════════════════════════════════════════════
int main()
{
    if (!request_amx_permission())
    {
        std::println(
            stderr,
            "ERROR: Failed to obtain AMX permission.\n"
            "  Ensure you are running on Intel Xeon (Sapphire Rapids+) "
            "with Linux 5.16+ and AMX support enabled.");
        return 1;
    }
    std::println("AMX permission granted.\n");

    struct TestCase
    {
        int M, K, N;
        const char* description;
    };

    constexpr TestCase tests[] = {
        { 16, 32, 16,              "exact tile (16×32×16)" },
        {  7, 15,  9,    "all sub-tile (M<16, K<32, N<16)" },
        {  1,  1,  1,                      "minimal 1×1×1" },
        {  5,  3,  5, "very small (K odd → needs padding)" },
        { 16,  1, 16,                      "K=1 edge case" },
        { 48, 96, 32,                "multiple full tiles" },
        { 33, 50, 17,    "mixed full + partial edge tiles" },
        {  1, 64,  1,      "single-row/col, multi-K-block" },
        { 15, 31, 15,  "all dimensions one less than tile" },
    };

    int pass_count = 0;
    int fail_count = 0;

    for (auto const& [M, K, N, desc] : tests)
    {
        std::println("Test: {:40s}  (M={:3d}, K={:3d}, N={:3d})", desc, M, K, N);

        // Fill A and B with small deterministic BF16 values
        std::vector<bf16_t> A(static_cast<std::size_t>(M) * K);
        std::vector<bf16_t> B(static_cast<std::size_t>(K) * N);

        for (std::size_t i = 0; i < A.size(); ++i)
            A[i] = float_to_bf16(static_cast<float>(i % 7) * 0.1f);
        for (std::size_t i = 0; i < B.size(); ++i)
            B[i] = float_to_bf16(static_cast<float>(i % 5) * 0.1f);

        auto C_amx = amx_bf16_matmul(A, B, M, K, N);
        auto C_ref = reference_bf16_matmul(A, B, M, K, N);

        // Compare results — BF16 has ~7-bit mantissa so expect moderate error
        float max_abs_err = 0.0f;
        float max_rel_err = 0.0f;
        for (std::size_t i = 0; i < C_amx.size(); ++i)
        {
            float abs_err = std::abs(C_amx[i] - C_ref[i]);
            float rel_err = (C_ref[i] != 0.0f) ? abs_err / std::abs(C_ref[i]) : abs_err;
            max_abs_err   = std::max(max_abs_err, abs_err);
            max_rel_err   = std::max(max_rel_err, rel_err);
        }

        // BF16 accumulation can have noticeable error; 0.1 absolute is generous
        constexpr float tolerance = 0.1f;
        bool ok                   = (max_abs_err <= tolerance);

        if (ok)
        {
            std::println(
                "  PASS  (max_abs_err={:.6f}, max_rel_err={:.4f})",
                max_abs_err,
                max_rel_err);
            ++pass_count;
        }
        else
        {
            std::println(
                "  FAIL  (max_abs_err={:.6f}, max_rel_err={:.4f})",
                max_abs_err,
                max_rel_err);
            ++fail_count;
        }
    }

    std::println(
        "\n{} passed, {} failed out of {} tests.",
        pass_count,
        fail_count,
        pass_count + fail_count);
    return fail_count > 0 ? 1 : 0;
}
