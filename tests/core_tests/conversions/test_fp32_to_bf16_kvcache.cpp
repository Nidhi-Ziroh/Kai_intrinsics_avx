#include "core/utils/conversions.hpp"
#include "core/simd/dispatcher.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <print>
#include <vector>

// Reference scalar fp32→bf16: truncate lower 16 bits
static __bf16 scalar_fp32_to_bf16(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);
    __bf16 result;
    std::memcpy(&result, &bf16_bits, 2);
    return result;
}

static float bf16_to_float(__bf16 b)
{
    uint16_t bits;
    std::memcpy(&bits, &b, 2);
    uint32_t f32 = static_cast<uint32_t>(bits) << 16;
    float result;
    std::memcpy(&result, &f32, 4);
    return result;
}

// Test that fp32_to_bf16 converts all elements, including tail (size % 16 != 0)
static bool test_aligned_size()
{
    constexpr std::size_t N = 32; // multiple of 16
    std::vector<float> fp32(N);
    std::vector<__bf16> bf16_out(N);

    for (std::size_t i = 0; i < N; ++i)
        fp32[i] = 0.1f * static_cast<float>(i) - 1.5f;

    fp32_to_bf16(fp32, bf16_out);

    for (std::size_t i = 0; i < N; ++i)
    {
        __bf16 expected = scalar_fp32_to_bf16(fp32[i]);
        if (bf16_out[i] != expected)
        {
            std::println("FAIL test_aligned_size: i={} fp32={} got={} expected={}",
                i, fp32[i], bf16_to_float(bf16_out[i]), bf16_to_float(expected));
            return false;
        }
    }
    std::println("PASS test_aligned_size (N={})", N);
    return true;
}

// Critical: tail elements (the non-16-aligned remainder) must also be converted
static bool test_tail_elements()
{
    constexpr std::size_t N = 17; // 16 aligned + 1 tail
    std::vector<float> fp32(N);
    std::vector<__bf16> bf16_out(N, __bf16{0});

    for (std::size_t i = 0; i < N; ++i)
        fp32[i] = 1.0f * static_cast<float>(i + 1);

    fp32_to_bf16(fp32, bf16_out);

    for (std::size_t i = 0; i < N; ++i)
    {
        __bf16 expected = scalar_fp32_to_bf16(fp32[i]);
        if (bf16_out[i] != expected)
        {
            std::println("FAIL test_tail_elements: i={} fp32={} got={} expected={}",
                i, fp32[i], bf16_to_float(bf16_out[i]), bf16_to_float(expected));
            return false;
        }
    }
    std::println("PASS test_tail_elements (N={}, tail={})", N, N % 16);
    return true;
}

// Sizes that are NOT multiples of 16: 1, 3, 15, 16, 31, 33
static bool test_various_sizes()
{
    bool ok = true;
    for (std::size_t N : {1u, 3u, 15u, 16u, 31u, 33u, 64u})
    {
        std::vector<float>  fp32(N);
        std::vector<__bf16> bf16_out(N, __bf16{0});

        for (std::size_t i = 0; i < N; ++i)
            fp32[i] = static_cast<float>(i) * 0.01f - 0.3f;

        fp32_to_bf16(fp32, bf16_out);

        bool pass = true;
        for (std::size_t i = 0; i < N; ++i)
        {
            __bf16 expected = scalar_fp32_to_bf16(fp32[i]);
            if (bf16_out[i] != expected)
            {
                std::println("FAIL size={}: i={} fp32={:.6f} got={:.6f} expected={:.6f}",
                    N, i, fp32[i], bf16_to_float(bf16_out[i]), bf16_to_float(expected));
                pass = false;
            }
        }
        if (pass) std::println("PASS size={}", N);
        ok &= pass;
    }
    return ok;
}

// Simulate what kv_cache_gemm.hpp does: convert c_buff_tile (fp32) → c_tile (bf16)
// Specifically tests that span-based fp32_to_bf16 handles a typical tile shape (32x32)
static bool test_kvcache_tile_conversion()
{
    constexpr std::size_t tile_rows = 32;
    constexpr std::size_t tile_cols = 32;
    constexpr std::size_t N        = tile_rows * tile_cols;

    std::vector<float>  fp32_tile(N);
    std::vector<__bf16> bf16_tile(N, __bf16{0});

    for (std::size_t i = 0; i < N; ++i)
        fp32_tile[i] = static_cast<float>(i % 100) * 0.03f - 1.5f;

    // Mimic exactly what kv_cache_gemm.hpp calls:
    // fp32_to_bf16(c_buff_tile.data(), c_tile.data())
    // c_buff_tile.data() returns std::span<const float>
    // c_tile.data() returns std::span<__bf16>
    std::span<const float> fp32_span{fp32_tile};
    std::span<__bf16>      bf16_span{bf16_tile};
    fp32_to_bf16(fp32_span, bf16_span);

    bool ok = true;
    for (std::size_t i = 0; i < N; ++i)
    {
        __bf16 expected = scalar_fp32_to_bf16(fp32_tile[i]);
        if (bf16_tile[i] != expected)
        {
            std::println("FAIL tile[{}]: fp32={} got={} expected={}",
                i, fp32_tile[i], bf16_to_float(bf16_tile[i]), bf16_to_float(expected));
            ok = false;
            if (i > 5) break; // cap output
        }
    }
    if (ok) std::println("PASS kvcache tile conversion ({}x{}={})", tile_rows, tile_cols, N);
    return ok;
}

int main()
{
    std::println("kHasAvx512Bf16={}", simd::dispatch::kHasAvx512Bf16);

    bool all_pass = true;
    all_pass &= test_aligned_size();
    all_pass &= test_tail_elements();
    all_pass &= test_various_sizes();
    all_pass &= test_kvcache_tile_conversion();

    std::println("\nOverall: {}", all_pass ? "PASS" : "FAIL");
    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
