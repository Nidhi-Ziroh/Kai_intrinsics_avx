#pragma once

#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/simd/dispatcher.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <type_traits>

namespace activation::softcap {

    inline auto get_softcap(const float x, const float softcap) noexcept -> float
    {
        return softcap * std::tanh(x * (1.0F / softcap));
    }

    inline void apply_softcap(std::span<float> data, const float softcap) noexcept
    {
        for (auto& x : data) { x = get_softcap(x, softcap); }
    }

    inline void apply_softcap(std::span<__bf16> data, const float softcap) noexcept
    {
        using Ops = simd::dispatch::default_bf16_ops;
        for (auto& elem : data)
        {
            const float f = Ops::scalar_to_float(elem);
            elem          = Ops::scalar_to_bf16(get_softcap(f, softcap));
        }
    }

    inline void
    apply_softcap(basic::matrix_view<float, row_major> mat, const float softcap) noexcept
    {
        for (std::size_t row = 0; row < mat.rows(); ++row)
        {
            apply_softcap(mat.ith_row(row), softcap);
        }
    }

    inline void
    apply_softcap(basic::matrix_view<__bf16, row_major> mat, const float softcap) noexcept
    {
        for (std::size_t row = 0; row < mat.rows(); ++row)
        {
            apply_softcap(mat.ith_row(row), softcap);
        }
    }

    template <matrix_kind M>
    inline void apply_softcap(M& mat, const float softcap) noexcept
    {
        using Ops = simd::dispatch::default_bf16_ops;
        for (auto& x : mat.data())
        {
            if constexpr (std::is_same_v<typename M::value_type, __bf16>)
            {
                const float f = Ops::scalar_to_float(x);
                x             = Ops::scalar_to_bf16(get_softcap(f, softcap));
            }
            else
            {
                x = static_cast<typename M::value_type>(
                    get_softcap(static_cast<float>(x), softcap));
            }
        }
    }

} // namespace activation::softcap
