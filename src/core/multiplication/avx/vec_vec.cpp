#include "vec_vec.hpp"
#include "core/simd/dispatcher.hpp"
#include <cstddef>
#include <memory>
#include <ranges>
#include <span>
#include <vector>

namespace avx {

    using FpOps   = simd::dispatch::default_fp32_ops;
    using Bf16Ops = simd::dispatch::default_bf16_ops;

    static const std::size_t WIDTH = FpOps::FP32_LANE_WIDTH;

    [[nodiscard]]
    auto vec_dot(std::span<const float> vec1, std::span<const float> vec2) noexcept -> float
    {
        namespace stdrv      = std::ranges::views;
        const auto size      = vec1.size();
        const auto chunkable = size - (size % WIDTH);
        auto sum             = FpOps::zero();
        for (auto&& [x1, x2] :
             stdrv::zip(vec1, vec2) | stdrv::take(chunkable) | stdrv::stride(WIDTH))
        {
            sum = FpOps::fma(FpOps::load(std::addressof(x1)), FpOps::load(std::addressof(x2)), sum);
        }
        float total_sum = FpOps::reduce_add(sum);
        for (auto&& [x1, x2] : stdrv::zip(vec1, vec2) | stdrv::drop(chunkable))
        {
            total_sum += x1 * x2;
        }
        return total_sum;
    }

    [[nodiscard]]
    auto vec_dot(std::span<const __bf16> vec1, std::span<const __bf16> vec2) noexcept -> float
    {
        const std::size_t size = vec1.size();
        std::size_t i          = 0;

#ifdef __AVX512F__
        const std::size_t BW = Bf16Ops::BF16_LANE_WIDTH;
        auto ans             = Bf16Ops::set1(0.0F);

        for (; i + (2 * BW) <= size; i += 2 * BW)
        {
            const auto x1_float   = Bf16Ops::load_bf16(vec1.data() + i);
            const auto x1_u_float = Bf16Ops::load_bf16(vec1.data() + i + BW);
            const auto x2_float   = Bf16Ops::load_bf16(vec2.data() + i);
            const auto x2_u_float = Bf16Ops::load_bf16(vec2.data() + i + BW);

            ans = Bf16Ops::dpbf16(ans, x1_float, x2_float);
            ans = Bf16Ops::dpbf16(ans, x1_u_float, x2_u_float);
        }

        for (; i + BW <= size; i += BW)
        {
            const auto x1_float = Bf16Ops::load_bf16(vec1.data() + i);
            const auto x2_float = Bf16Ops::load_bf16(vec2.data() + i);

            ans = Bf16Ops::dpbf16(ans, x1_float, x2_float);
        }

        float ans_float = Bf16Ops::reduce_add(ans);

#elif defined(__AVX2__)
        // AVX2: 16-element loads, convert to fp32, multiply-accumulate
        auto acc                         = Bf16Ops::zero();
        constexpr std::size_t BF16_WIDTH = Bf16Ops::BF16_LANE_WIDTH; // 16

        for (; i + BF16_WIDTH <= size; i += BF16_WIDTH)
        {
            const auto raw1       = Bf16Ops::load_bf16_raw(vec1.data() + i);
            const auto raw2       = Bf16Ops::load_bf16_raw(vec2.data() + i);
            const auto [lo1, hi1] = Bf16Ops::split_bf16(raw1);
            const auto [lo2, hi2] = Bf16Ops::split_bf16(raw2);
            acc = Bf16Ops::add(acc, Bf16Ops::mul(Bf16Ops::bf16_to_f32(lo1), Bf16Ops::bf16_to_f32(lo2)));
            acc = Bf16Ops::add(acc, Bf16Ops::mul(Bf16Ops::bf16_to_f32(hi1), Bf16Ops::bf16_to_f32(hi2)));
        }

        float ans_float = Bf16Ops::reduce_add(acc);
#else
        float ans_float = 0.0F;
#endif

        for (; i < size; ++i)
        {
            ans_float += Bf16Ops::scalar_to_float(vec1[i]) * Bf16Ops::scalar_to_float(vec2[i]);
        }
        return ans_float;
    }

} // namespace avx
