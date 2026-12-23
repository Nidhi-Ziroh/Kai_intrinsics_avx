#pragma once

#include <cstdint>

using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// clang-format off
#ifndef __clang__
    #include <stdfloat>

    using bf16 = std::bfloat16_t;
    using fp32 = std::float32_t;
    using f16  = std::float16_t;
    using f32  = std::float32_t;
    using f64  = std::float64_t;

#else
    using bf16 = __bf16;
    using fp32 = float;
    using f32  = float;
    using f64  = double;
#endif
// clang-format on