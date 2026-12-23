#pragma once

#include "core/simd/dispatcher.hpp"
#include <span>

auto taylor_upto5(float r) -> float;

auto taylor_upto5_intel(simd::dispatch::default_fp32_ops::vec_type r_data)
    -> simd::dispatch::default_fp32_ops::vec_type;

auto exp_avx_float(float x) -> float;

void exp_store_vec(std::span<const float> vec, std::span<float> result_vec);

auto exp_m512(simd::dispatch::default_fp32_ops::vec_type input)
    -> simd::dispatch::default_fp32_ops::vec_type;
