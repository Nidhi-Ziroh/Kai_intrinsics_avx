#include "exp_approx.hpp"
#include "core/kernel/approximation.hpp"
#include "core/simd/dispatcher.hpp"
#include <cstddef>
#include <span>

using dp       = simd::dispatch::default_fp32_ops;
using vec_type = dp::vec_type;

static constexpr float ONEUPON16 = 0.0625F;

auto taylor_upto5(float r) -> float { return kernel::_taylor_upto5(r); }

auto taylor_upto5_intel(vec_type r_data) -> vec_type { return kernel::_taylor_upto5_intel(r_data); }

auto exp_avx_float(const float x) -> float { return kernel::calculate_exp(x); }

void exp_store_vec(std::span<const float> vec, std::span<float> result_vec)
{
    const std::size_t stride = dp::FP32_LANE_WIDTH;
    const auto size          = static_cast<std::size_t>(static_cast<float>(vec.size()) * ONEUPON16);

    for (std::size_t pos = 0; pos < size; ++pos)
    {
        dp::store(
            result_vec.data() + (pos * stride),
            kernel::calculate_exp_m512(dp::load(&vec[pos * stride])));
    }

    for (std::size_t i = size * stride; i < vec.size(); ++i)
    {
        result_vec[i] = kernel::calculate_exp(vec[i]);
    }
}

auto exp_m512(const vec_type input) -> vec_type { return kernel::calculate_exp_m512(input); }
