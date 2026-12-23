#ifndef __AVX512F__
#include <cstdio>
int main() { std::puts("skipped: this test needs AVX-512"); return 0; }
#else
#include "core/kernel/pack_b.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/conversions.hpp"

#include <cstdlib>
#include <print>
#include <vector>

// Compute a simple dot product in fp32 to use as reference
static float dot(const std::vector<float>& a, const std::vector<float>& b, std::size_t n)
{
    float acc = 0.f;
    for (std::size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

// Read a column from a bf16 tile in plain row-major (what the fp32 GEMV sees)
static std::vector<float> read_column_row_major(
    const __bf16* tile_data,
    std::size_t tile_rows,
    std::size_t tile_cols,
    std::size_t col)
{
    std::vector<float> out(tile_rows);
    // fp32 GEMV does: convert bf16→fp32 linearly, then reads as row-major (row*cols+col)
    for (std::size_t r = 0; r < tile_rows; ++r)
        out[r] = static_cast<float>(tile_data[r * tile_cols + col]);
    return out;
}

// Test: does kernel::update_column write data the fp32 GEMV can read correctly?
// Strategy: write a known column, compute Q·K^T via fp32 GEMV (linearize tile),
// compare against reference dot product.
static bool test_kernel_update_column()
{
    constexpr std::size_t tile_rows = 32;
    constexpr std::size_t tile_cols = 32;
    constexpr std::size_t seq_num   = 3; // write at sequence position 3

    auto mat = *tiled::matrix<__bf16, row_major, row_major>::construct(
        tile_rows, tile_cols, tile_rows, tile_cols);

    // Fill entire storage with zeros
    std::fill(mat.data_handle(), mat.data_handle() + mat.data().size(), __bf16{0});

    // Build a known "key" vector of length tile_rows
    std::vector<__bf16> key(tile_rows);
    std::vector<float>  key_fp32(tile_rows);
    for (std::size_t i = 0; i < tile_rows; ++i)
    {
        key_fp32[i] = 0.1f * static_cast<float>(i + 1);
        key[i]      = static_cast<__bf16>(key_fp32[i]);
    }

    // Build a query vector
    std::vector<__bf16> query(tile_rows);
    std::vector<float>  query_fp32(tile_rows);
    for (std::size_t i = 0; i < tile_rows; ++i)
    {
        query_fp32[i] = 0.05f * static_cast<float>((i % 7) + 1);
        query[i]      = static_cast<__bf16>(query_fp32[i]);
    }

    // Write column using kernel::update_column (hardware-dispatched)
    tiled::matrix_view<__bf16, row_major, row_major> view{ mat };
    kernel::update_column(view, std::span<__bf16>{key}, seq_num, 0 /*horizontal_tile_index*/);

    // Read back via fp32 GEMV: linearize tile bf16→fp32, treat as row-major
    const auto* tile_ptr = mat.tile(0, 0).data_handle();
    std::vector<float> tile_fp32(tile_rows * tile_cols);
    simd::dispatch::convert_bf16_to_fp32(tile_ptr, tile_fp32.data(), tile_rows * tile_cols);

    // fp32 GEMV: out[col] = sum_r(query[r] * B[r, col])
    // B[r, col] = tile_fp32[r * tile_cols + col]
    float gemv_result = 0.f;
    for (std::size_t r = 0; r < tile_rows; ++r)
        gemv_result += query_fp32[r] * tile_fp32[r * tile_cols + seq_num];

    // Reference: plain dot product of query and key
    float ref = dot(query_fp32, key_fp32, tile_rows);

    bool ok = (std::abs(gemv_result - ref) < 0.05f);
    std::println("test_kernel_update_column (seq={}): gemv={:.5f} ref={:.5f} {}",
        seq_num, gemv_result, ref, ok ? "PASS" : "FAIL");
    return ok;
}

// Test: does amx::rhs::matrix_view::update_column write compatible data for fp32 GEMV?
static bool test_amx_update_column()
{
    constexpr std::size_t tile_rows = 32;
    constexpr std::size_t tile_cols = 32;
    constexpr std::size_t seq_num   = 3;

    auto mat = *tiled::matrix<__bf16, row_major, row_major>::construct(
        tile_rows, tile_cols, tile_rows, tile_cols);
    std::fill(mat.data_handle(), mat.data_handle() + mat.data().size(), __bf16{0});

    std::vector<__bf16> key(tile_rows);
    std::vector<float>  key_fp32(tile_rows);
    for (std::size_t i = 0; i < tile_rows; ++i)
    {
        key_fp32[i] = 0.1f * static_cast<float>(i + 1);
        key[i]      = static_cast<__bf16>(key_fp32[i]);
    }

    std::vector<float> query_fp32(tile_rows);
    for (std::size_t i = 0; i < tile_rows; ++i)
        query_fp32[i] = 0.05f * static_cast<float>((i % 7) + 1);

    // Write column using amx::rhs::matrix_view directly (what the buggy code does)
    tiled::matrix_view<__bf16, row_major, row_major> tview{ mat };
    amx::rhs::matrix_view<__bf16, row_major, row_major> amx_view{ tview };
    amx_view.update_column(std::span<__bf16>{key}, seq_num, 0);

    // Read back via fp32 GEMV (same as test above)
    const auto* tile_ptr = mat.tile(0, 0).data_handle();
    std::vector<float> tile_fp32(tile_rows * tile_cols);
    simd::dispatch::convert_bf16_to_fp32(tile_ptr, tile_fp32.data(), tile_rows * tile_cols);

    float gemv_result = 0.f;
    for (std::size_t r = 0; r < tile_rows; ++r)
        gemv_result += query_fp32[r] * tile_fp32[r * tile_cols + seq_num];

    float ref = dot(query_fp32, key_fp32, tile_rows);

    bool ok = (std::abs(gemv_result - ref) < 0.05f);
    std::println("test_amx_update_column (seq={}):    gemv={:.5f} ref={:.5f} {}",
        seq_num, gemv_result, ref, ok ? "PASS" : "FAIL (format mismatch for fp32 path)");
    return ok;
}

// Test: does kernel::update_row write data the fp32 GEMV can read (for V cache)?
static bool test_kernel_update_row()
{
    constexpr std::size_t tile_rows = 32;
    constexpr std::size_t tile_cols = 32;
    constexpr std::size_t seq_num   = 5; // write at row (sequence) position 5

    auto mat = *tiled::matrix<__bf16, row_major, row_major>::construct(
        tile_rows, tile_cols, tile_rows, tile_cols);
    std::fill(mat.data_handle(), mat.data_handle() + mat.data().size(), __bf16{0});

    std::vector<__bf16> val_row(tile_cols);
    std::vector<float>  val_fp32(tile_cols);
    for (std::size_t j = 0; j < tile_cols; ++j)
    {
        val_fp32[j] = 0.07f * static_cast<float>(j + 1);
        val_row[j]  = static_cast<__bf16>(val_fp32[j]);
    }

    // score vector (1 × tile_rows attention scores; score at seq_num is 1.0, rest 0)
    std::vector<float> score_fp32(tile_rows, 0.f);
    score_fp32[seq_num] = 1.0f;

    tiled::matrix_view<__bf16, row_major, row_major> view{ mat };
    kernel::update_row(view, std::span<__bf16>{val_row}, seq_num, 0 /*vertical_tile_index*/);

    // fp32 GEMV: out[col] = sum_r(score[r] * V[r, col])
    // V is stored in tile; with score[5]=1.0, out[col] should == V[5, col]
    const auto* tile_ptr = mat.tile(0, 0).data_handle();
    std::vector<float> tile_fp32(tile_rows * tile_cols);
    simd::dispatch::convert_bf16_to_fp32(tile_ptr, tile_fp32.data(), tile_rows * tile_cols);

    bool ok = true;
    for (std::size_t j = 0; j < tile_cols; ++j)
    {
        float gemv_out = 0.f;
        for (std::size_t r = 0; r < tile_rows; ++r)
            gemv_out += score_fp32[r] * tile_fp32[r * tile_cols + j];

        float expected = val_fp32[j];
        if (std::abs(gemv_out - expected) > 0.01f)
        {
            std::println("  FAIL col={}: gemv={:.5f} expected={:.5f}", j, gemv_out, expected);
            ok = false;
        }
    }
    std::println("test_kernel_update_row (seq_row={}): {}", seq_num, ok ? "PASS" : "FAIL");
    return ok;
}

// Test: does amx::rhs::matrix_view::update_row produce compatible V cache?
static bool test_amx_update_row()
{
    constexpr std::size_t tile_rows = 32;
    constexpr std::size_t tile_cols = 32;
    constexpr std::size_t seq_num   = 5;

    auto mat = *tiled::matrix<__bf16, row_major, row_major>::construct(
        tile_rows, tile_cols, tile_rows, tile_cols);
    std::fill(mat.data_handle(), mat.data_handle() + mat.data().size(), __bf16{0});

    std::vector<__bf16> val_row(tile_cols);
    std::vector<float>  val_fp32(tile_cols);
    for (std::size_t j = 0; j < tile_cols; ++j)
    {
        val_fp32[j] = 0.07f * static_cast<float>(j + 1);
        val_row[j]  = static_cast<__bf16>(val_fp32[j]);
    }

    std::vector<float> score_fp32(tile_rows, 0.f);
    score_fp32[seq_num] = 1.0f;

    tiled::matrix_view<__bf16, row_major, row_major> tview{ mat };
    amx::rhs::matrix_view<__bf16, row_major, row_major> amx_view{ tview };
    amx_view.update_row(std::span<__bf16>{val_row}, seq_num, 0);

    const auto* tile_ptr = mat.tile(0, 0).data_handle();
    std::vector<float> tile_fp32(tile_rows * tile_cols);
    simd::dispatch::convert_bf16_to_fp32(tile_ptr, tile_fp32.data(), tile_rows * tile_cols);

    bool ok = true;
    for (std::size_t j = 0; j < tile_cols; ++j)
    {
        float gemv_out = 0.f;
        for (std::size_t r = 0; r < tile_rows; ++r)
            gemv_out += score_fp32[r] * tile_fp32[r * tile_cols + j];

        float expected = val_fp32[j];
        if (std::abs(gemv_out - expected) > 0.01f)
        {
            ok = false;
            break;
        }
    }
    std::println("test_amx_update_row (seq_row={}):    {} (format mismatch expected for fp32 path if AMX is unavail)",
        seq_num, ok ? "PASS" : "FAIL");
    return ok;
}

int main()
{
#ifdef __AMX_TILE__
    std::println("kHasAmxBf16={}  kHasAvx512Bf16={}",
        simd::dispatch::kHasAmxBf16, simd::dispatch::kHasAvx512Bf16);
#else
    std::println("kHasAmxBf16=false(no AMX_TILE)  kHasAvx512Bf16={}",
        simd::dispatch::kHasAvx512Bf16);
#endif
    std::println("");

    bool k_dispatch = test_kernel_update_column();
    bool k_amx      = test_amx_update_column();
    std::println("");
    bool v_dispatch  = test_kernel_update_row();
    bool v_amx       = test_amx_update_row();

    std::println("");
    std::println("kernel::update_column compatible with fp32 GEMV: {}", k_dispatch ? "YES" : "NO");
    std::println("amx::update_column   compatible with fp32 GEMV: {}", k_amx      ? "YES" : "NO");
    std::println("kernel::update_row   compatible with fp32 GEMV: {}", v_dispatch ? "YES" : "NO");
    std::println("amx::update_row      compatible with fp32 GEMV: {}", v_amx      ? "YES" : "NO");

    // The test passes if kernel:: versions are correct (AMX version may legitimately
    // differ when kHasAmxBf16=false)
    return (k_dispatch && v_dispatch) ? EXIT_SUCCESS : EXIT_FAILURE;
}

#endif // __AVX512F__
