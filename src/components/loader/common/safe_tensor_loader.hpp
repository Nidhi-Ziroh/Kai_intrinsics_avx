#pragma once

#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/utils/conversions.hpp"
#include "json.hpp"
#include "safetensor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include "core/simd/dispatcher.hpp"
#include <ios>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class safe_tensor_loader
{
public:
    static auto load(const std::filesystem::path& path)
        -> std::expected<safe_tensor_loader, status::error>;

    template <typename T>
    static auto tensor_to_vector(const safe_tensor::tensor& tensor)
        -> std::expected<std::vector<T>, status::error>
    {
        static_assert(
            std::is_same_v<T, float> || std::is_same_v<T, __bf16>,
            "tensor_to_vector supports only float or bf16 output");

        if (tensor.shape.size() != 1)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "tensor_to_vector expects rank-1 tensor");
        }

        const auto n = static_cast<std::size_t>(tensor.shape[0]);
        std::vector<T> out(n);

        if (tensor.dtype == "F32")
        {
            if (tensor.data.size() != n * sizeof(float))
            {
                return status::error::construct(
                    status::error_code::mismatched_length,
                    "F32 tensor byte size mismatch");
            }

            const auto* src = reinterpret_cast<const float*>(tensor.data.data());

            if constexpr (std::is_same_v<T, float>)
            {
                std::memmove(out.data(), src, tensor.data.size());
            }
            else
            {
                for (std::size_t i = 0; i < n; ++i) { out[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]); }
            }
            return out;
        }

        if (tensor.dtype == "BF16")
        {
            if (tensor.data.size() != n * sizeof(__bf16))
            {
                return status::error::construct(
                    status::error_code::mismatched_length,
                    "BF16 tensor byte size mismatch");
            }

            const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

            if constexpr (std::is_same_v<T, __bf16>)
            {
                std::memmove(out.data(), src, tensor.data.size());
            }
            else
            {
                for (std::size_t i = 0; i < n; ++i) { out[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
            }
            return out;
        }

        return status::error::construct(
            status::error_code::unexpected_type,
            "unsupported safetensor dtype: " + tensor.dtype);
    }

    template <typename T, basic_layout L>
    static auto tensor_to_matrix(const safe_tensor::tensor& tensor)
        -> std::expected<basic::matrix<T, L>, status::error>
    {
        static_assert(
            std::is_same_v<T, float> || std::is_same_v<T, __bf16>,
            "tensor_to_matrix supports only float or bf16 output");

        if (tensor.shape.size() > 4)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "tensor_to_matrix expects rank-2 tensor");
        }
        if (tensor.shape.size() == 2)
        {
            const auto rows  = static_cast<std::size_t>(tensor.shape[0]);
            const auto cols  = static_cast<std::size_t>(tensor.shape[1]);
            const auto count = rows * cols;

            auto maybe_mat = basic::matrix<T, L>::construct(rows, cols);
            if (!maybe_mat)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "matrix allocation failed");
            }

            auto mat = std::move(*maybe_mat);
            T* dst   = mat.data().data();

            if (tensor.dtype == "F32")
            {
                if (tensor.data.size() != count * sizeof(float))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "F32 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                if constexpr (std::is_same_v<T, float>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]); }
                }
                return mat;
            }

            if (tensor.dtype == "BF16")
            {
                if (tensor.data.size() != count * sizeof(__bf16))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "BF16 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                if constexpr (std::is_same_v<T, __bf16>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                }
                return mat;
            }
        }
        if (tensor.shape.size() == 1)
        {
            const auto rows = static_cast<std::size_t>(tensor.shape[0]);

            auto maybe_mat = basic::matrix<T, L>::construct(1, rows);
            if (!maybe_mat)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "matrix allocation failed");
            }

            auto mat = std::move(*maybe_mat);
            T* dst   = mat.data().data();

            if (tensor.dtype == "F32")
            {
                if (tensor.data.size() != rows * sizeof(float))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "F32 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                if constexpr (std::is_same_v<T, float>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < rows; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]); }
                }
                return mat;
            }

            if (tensor.dtype == "BF16")
            {
                if (tensor.data.size() != rows * sizeof(__bf16))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "BF16 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                if constexpr (std::is_same_v<T, __bf16>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < rows; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                }
                return mat;
            }
        }
        if (tensor.shape.size() == 4)
        {
            if (tensor.shape[0] == 1 && tensor.shape[1] == 1)
            {
                const auto rows  = static_cast<std::size_t>(tensor.shape[2]);
                const auto cols  = static_cast<std::size_t>(tensor.shape[3]);
                const auto count = rows * cols;

                auto maybe_mat = basic::matrix<T, L>::construct(rows, cols);
                if (!maybe_mat)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        "matrix allocation failed");
                }

                auto mat = std::move(*maybe_mat);
                T* dst   = mat.data().data();

                if (tensor.dtype == "F32")
                {
                    if (tensor.data.size() != count * sizeof(float))
                    {
                        return status::error::construct(
                            status::error_code::mismatched_length,
                            "F32 tensor byte size mismatch");
                    }

                    const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                    if constexpr (std::is_same_v<T, float>)
                    {
                        std::memmove(dst, src, tensor.data.size());
                    }
                    else
                    {
                        for (std::size_t i = 0; i < count; ++i)
                        {
                            dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]);
                        }
                    }
                    return mat;
                }

                if (tensor.dtype == "BF16")
                {
                    if (tensor.data.size() != count * sizeof(__bf16))
                    {
                        return status::error::construct(
                            status::error_code::mismatched_length,
                            "BF16 tensor byte size mismatch");
                    }

                    const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                    if constexpr (std::is_same_v<T, __bf16>)
                    {
                        std::memmove(dst, src, tensor.data.size());
                    }
                    else
                    {
                        for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                    }
                    return mat;
                }
            }
            if (tensor.shape[0] == 1 && tensor.shape[1] != 1)
            {
                const auto rows  = static_cast<std::size_t>(tensor.shape[1]);
                const auto cols  = static_cast<std::size_t>(tensor.shape[3] * tensor.shape[2]);
                const auto count = rows * cols;

                auto maybe_mat = basic::matrix<T, L>::construct(rows, cols);
                if (!maybe_mat)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        "matrix allocation failed");
                }

                auto mat = std::move(*maybe_mat);
                T* dst   = mat.data().data();

                if (tensor.dtype == "F32")
                {
                    if (tensor.data.size() != count * sizeof(float))
                    {
                        return status::error::construct(
                            status::error_code::mismatched_length,
                            "F32 tensor byte size mismatch");
                    }

                    const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                    if constexpr (std::is_same_v<T, float>)
                    {
                        std::memmove(dst, src, tensor.data.size());
                    }
                    else
                    {
                        for (std::size_t i = 0; i < count; ++i)
                        {
                            dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]);
                        }
                    }
                    return mat;
                }

                if (tensor.dtype == "BF16")
                {
                    if (tensor.data.size() != count * sizeof(__bf16))
                    {
                        return status::error::construct(
                            status::error_code::mismatched_length,
                            "BF16 tensor byte size mismatch");
                    }

                    const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                    if constexpr (std::is_same_v<T, __bf16>)
                    {
                        std::memmove(dst, src, tensor.data.size());
                    }
                    else
                    {
                        for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                    }
                    return mat;
                }
            }
            if (tensor.shape[0] != 1)
            {
                const auto rows = static_cast<std::size_t>(tensor.shape[1]);
                const auto cols =
                    static_cast<std::size_t>(tensor.shape[1] * tensor.shape[3] * tensor.shape[2]);
                const auto count = rows * cols;

                auto maybe_mat = basic::matrix<T, L>::construct(rows, cols);
                if (!maybe_mat)
                {
                    return status::error::construct(
                        status::error_code::invalid_operation,
                        "matrix allocation failed");
                }

                auto mat = std::move(*maybe_mat);
                T* dst   = mat.data().data();

                if (tensor.dtype == "F32")
                {
                    if (tensor.data.size() != count * sizeof(float))
                    {
                        return status::error::construct(
                            status::error_code::mismatched_length,
                            "F32 tensor byte size mismatch");
                    }

                    const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                    if constexpr (std::is_same_v<T, float>)
                    {
                        std::memmove(dst, src, tensor.data.size());
                    }
                    else
                    {
                        for (std::size_t i = 0; i < count; ++i)
                        {
                            dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]);
                        }
                    }
                    return mat;
                }

                if (tensor.dtype == "BF16")
                {
                    if (tensor.data.size() != count * sizeof(__bf16))
                    {
                        return status::error::construct(
                            status::error_code::mismatched_length,
                            "BF16 tensor byte size mismatch");
                    }

                    const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                    if constexpr (std::is_same_v<T, __bf16>)
                    {
                        std::memmove(dst, src, tensor.data.size());
                    }
                    else
                    {
                        for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                    }
                    return mat;
                }
            }
        }
        if (tensor.shape.size() == 3)
        {
            const auto rows  = static_cast<std::size_t>(tensor.shape[1]);
            const auto cols  = static_cast<std::size_t>(tensor.shape[2]);
            const auto count = rows * cols;

            auto maybe_mat = basic::matrix<T, L>::construct(rows, cols);
            if (!maybe_mat)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "matrix allocation failed");
            }

            auto mat = std::move(*maybe_mat);
            T* dst   = mat.data().data();

            if (tensor.dtype == "F32")
            {
                if (tensor.data.size() != count * sizeof(float))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "F32 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                if constexpr (std::is_same_v<T, float>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]); }
                }
                return mat;
            }

            if (tensor.dtype == "BF16")
            {
                if (tensor.data.size() != count * sizeof(__bf16))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "BF16 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                if constexpr (std::is_same_v<T, __bf16>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                }
                return mat;
            }
        }
        return status::error::construct(
            status::error_code::unexpected_type,
            "unsupported safetensor dtype: " + tensor.dtype);
    }

    template <typename T, basic_layout L, basic_layout I>
    static auto tensor_to_tiled(const safe_tensor::tensor& tensor)
        -> std::expected<tiled::matrix<T, L, I>, status::error>
    {
        if (tensor.shape.size() == 3)
        {
            const auto tiles      = static_cast<std::size_t>(tensor.shape[0]);
            const auto rows       = static_cast<std::size_t>(tensor.shape[1]);
            const auto cols       = static_cast<std::size_t>(tensor.shape[2]);
            const auto total_cols = tiles * cols;
            const auto count      = total_cols * rows;

            auto maybe_mat = tiled::matrix<T, L, I>::construct(rows, total_cols, rows, cols);
            if (!maybe_mat)
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "matrix allocation failed");
            }

            auto mat = std::move(*maybe_mat);
            T* dst   = mat.data().data();

            if (tensor.dtype == "F32")
            {
                if (tensor.data.size() != count * sizeof(float))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "F32 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const float*>(tensor.data.data());

                if constexpr (std::is_same_v<T, float>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[i]); }
                }
                return mat;
            }

            if (tensor.dtype == "BF16")
            {
                if (tensor.data.size() != count * sizeof(__bf16))
                {
                    return status::error::construct(
                        status::error_code::mismatched_length,
                        "BF16 tensor byte size mismatch");
                }

                const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());

                if constexpr (std::is_same_v<T, __bf16>)
                {
                    std::memmove(dst, src, tensor.data.size());
                }
                else
                {
                    for (std::size_t i = 0; i < count; ++i) { dst[i] = simd::dispatch::default_bf16_ops::scalar_to_float(src[i]); }
                }
                return mat;
            }
        }

        return status::error::construct(
            status::error_code::unexpected_type,
            "unsupported safetensor dtype: " + tensor.dtype);
    }

    template <typename T, basic_layout L>
    static auto tensor_to_cnn_mat(const safe_tensor::tensor& tensor)
        -> std::expected<basic::matrix<T, L>, status::error>
    {
        static_assert(
            std::is_same_v<T, float> || std::is_same_v<T, __bf16>,
            "tensor_to_cnn_mat supports only float or bf16");

        if (tensor.shape.size() != 4)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "tensor_to_cnn_mat expects rank-4 tensor");
        }

        const std::size_t OC = tensor.shape[0];
        const std::size_t IC = tensor.shape[1];
        const std::size_t HW = tensor.shape[2] * tensor.shape[3];

        if (IC != 3)
        {
            return status::error::construct(
                status::error_code::invalid_dimensions,
                "expected 3 input channels");
        }

        const std::size_t rows = OC * IC;
        const std::size_t cols = HW;

        auto maybe_mat = basic::matrix<T, L>::construct(rows, cols);
        if (!maybe_mat)
        {
            return status::error::construct(
                status::error_code::invalid_operation,
                "matrix allocation failed");
        }

        auto mat = std::move(*maybe_mat);
        T* dst   = mat.data().data();

        if (tensor.dtype == "F32")
        {
            const auto* src = reinterpret_cast<const float*>(tensor.data.data());
            for (std::size_t i = 0; i < rows; ++i)
            {
                if constexpr (std::is_same_v<T, float>)
                {
                    std::memcpy(dst + (i * cols), src + (i * cols), cols * sizeof(float));
                }
                else
                {
                    for (std::size_t j = 0; j < cols; ++j)
                    {
                        dst[(i * cols) + j] = simd::dispatch::default_bf16_ops::scalar_to_bf16(src[(i * cols) + j]);
                    }
                }
            }
            return mat;
        }

        if (tensor.dtype == "BF16")
        {
            const auto* src = reinterpret_cast<const __bf16*>(tensor.data.data());
            for (std::size_t i = 0; i < rows; ++i)
            {
                if constexpr (std::is_same_v<T, __bf16>)
                {
                    std::memcpy(dst + (i * cols), src + (i * cols), cols * sizeof(__bf16));
                }
                else
                {
                    for (std::size_t j = 0; j < cols; ++j)
                    {
                        dst[(i * cols) + j] = simd::dispatch::default_bf16_ops::scalar_to_float(src[(i * cols) + j]);
                    }
                }
            }
            return mat;
        }

        return status::error::construct(status::error_code::unexpected_type, "unsupported dtype");
    }

    auto get_tensors() const -> const std::unordered_map<std::string, safe_tensor::tensor>&
    {
        return m_tensor;
    }

private:
    explicit safe_tensor_loader(std::unordered_map<std::string, safe_tensor::tensor> x)
        : m_tensor(std::move(x))
    {
    }

    std::unordered_map<std::string, safe_tensor::tensor> m_tensor;

    static auto read_u64_le(std::ifstream& file) -> std::expected<std::uint64_t, status::error>;

    static auto load_raw_tensors(const std::filesystem::path& path)
        -> std::expected<std::unordered_map<std::string, safe_tensor::tensor>, status::error>;
};