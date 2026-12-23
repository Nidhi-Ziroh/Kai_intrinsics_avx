#pragma once

#include "../error/error.hpp"
#include "../multiplication/avx/vec_vec.hpp"
#include "../utils/conversions.hpp"
#include "basic/matrix.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "core/simd/dispatcher.hpp"
#include "matrix_details.hpp"
#include "tiled/matrix.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <iostream>
#include <limits>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

template <matrix_kind M>
inline void fill_mat(M& mat) noexcept
{
    namespace stdrv = std::ranges::views;
    auto val        = typename M::value_type{};
    for (auto i : stdrv::iota(std::size_t{}, mat.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, mat.cols())) { mat[i, j] = ++val; }
    }
}

template <array_kind T>
inline void print_array(
    const T& arr,
    std::optional<std::size_t> stride = {},
    std::string_view message          = "") noexcept
{
    namespace stdrv = std::ranges::views;
    const auto st   = std::min(arr.size(), stride.value_or(arr.size()));
    if (!message.empty()) { std::println("{}:", message); }
    if constexpr (std::is_same_v<typename T::value_type, __bf16>)
    {
        for (const auto& x : arr | stdrv::take(st))
        {
            std::print("{} ", simd::dispatch::default_bf16_ops::scalar_to_float(x));
        }
    }
    else
    {
        for (const auto& x : arr | stdrv::take(st)) { std::print("{} ", x); }
    }
    std::println("\n");
}

template <matrix_kind T>
inline void print_matrix(const T& m, std::string_view message = "") noexcept
{
    namespace stdrv = std::ranges::views;
    if (!message.empty()) { std::println("{}:", message); }
    for (auto i : stdrv::iota(std::size_t{}, m.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, m.cols()))
        {
            auto val = m[i, j];
            if constexpr (std::is_same_v<typename T::value_type, __bf16>)
            {
                std::print("{} ", simd::dispatch::default_bf16_ops::scalar_to_float(val));
            }
            else
            {
                std::print("{} ", val);
            }
        }
        std::println();
    }
    std::println();
}

template <tile_matrix_kind T>
inline void print_tile_matrix_info(const T& m, std::string_view message = "")
{
    if (!message.empty()) { std::println("{}:", message); }
    std::println("rows = {}", m.rows());
    std::println("cols = {}", m.cols());
    std::println("row capacity = {}", m.capacity_row());
    std::println("col capacity = {}", m.capacity_col());
    std::println("tile rows = {}", m.tile_rows());
    std::println("tile cols = {}", m.tile_cols());
    std::println("vertical tiles = {}", m.vertical_tiles());
    std::println("horizontal tiles = {}", m.horizontal_tiles());
    std::println();
}

template <tile_matrix_kind T>
inline void print_all_tiles(const T& m, std::string_view message = "")
{
    namespace stdrv = std::ranges::views;
    if (!message.empty()) { std::println("{}:", message); }
    for (auto ti : stdrv::iota(std::size_t{}, m.vertical_tiles()))
    {
        for (auto tj : stdrv::iota(std::size_t{}, m.horizontal_tiles()))
        {
            auto tile = m.tile(ti, tj);
            print_matrix(tile);
        }
    }
}

template <matrix_kind T, matrix_kind U>
inline auto are_same(const T& a, const U& b) -> bool
{
    namespace stdrv = std::ranges::views;
    if (a.rows() != b.rows() || a.cols() != b.cols()) { return {}; }
    for (auto i : stdrv::iota(std::size_t{}, a.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, a.cols()))
        {
            if (a[i, j] != b[i, j]) { return {}; }
        }
    }
    return true;
}

template <matrix_kind T>
inline auto dimensionally_similar_basic_matrices(const T& a, const T& b) -> bool
{
    return a.rows() == b.rows() && a.cols() == b.cols();
}

template <tile_matrix_kind T>
inline auto dimensionally_similar_tiled_matrices(const T& a, const T& b) -> bool
{
    // clang-format off
    return a.rows() == b.rows() &&
           a.cols() == b.cols() &&
           a.tile_rows() == b.tile_rows() &&
           a.tile_cols() == b.tile_cols();
    // clang-format on
}

template <matrix_kind MA, matrix_kind MB>
inline auto multiplible_basic_matrices(const MA& a, const MB& b) -> bool
{
    return a.cols() == b.rows();
}

template <tile_matrix_kind TMA, tile_matrix_kind TMB>
inline auto multiplible_tiled_matrices(const TMA& a, const TMB& b) -> bool
{
    return a.cols() == b.rows() && a.tile_cols() == b.tile_rows();
}

template <matrix_kind T>
inline auto accumulate(T& a, const T& b) noexcept -> std::expected<void, status::error>
{
    namespace stdrv = std::ranges::views;
    if (a.rows() != b.rows() || a.cols() != b.cols())
    {
        return status::error::construct(status::error_code::invalid_dimensions);
    }
    for (auto i : stdrv::iota(std::size_t{}, a.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, a.cols())) { a[i, j] += b[i, j]; }
    }
    return {};
}

template <matrix_kind T>
inline auto accumulate(std::vector<T>& output, const std::vector<T>& input) noexcept
    -> std::expected<void, status::error>
{
#ifndef NDEBUG
    for (auto&& [a, b] : std::views::zip(output, input))
    {
        if (a.rows() != b.rows() || a.cols() != b.cols())
        {
            return status::error::construct(status::error_code::invalid_dimensions);
        }
    }
#endif
    for (auto i = 0; i < output.size(); ++i)
    {
        kernel::accumulate_parallel(output[i].data(), input[i].data());
    }
    return {};
}

inline void apply_softmax(std::span<float> data) noexcept
{
    namespace stdrv    = std::ranges::views;
    const auto max_elm = *std::ranges::max_element(data);
    float exp_sum{};
    for (auto& x : data)
    {
        x = std::exp(x - max_elm);
        exp_sum += x;
    }
    const auto one_over_exp_sum = 1.0F / exp_sum;
    for (auto& x : data | stdrv::reverse) { x *= one_over_exp_sum; }
}

inline void apply_softmax(std::span<__bf16> bf16_data) noexcept
{
    std::vector<float> fp32_data(bf16_data.size());
    bf16_to_fp32(bf16_data, fp32_data);
    apply_softmax(fp32_data);
    fp32_to_bf16(fp32_data, bf16_data);
}

inline void
apply_softmax(basic::matrix_view<float, row_major> mat, std::size_t rows_to_processed) noexcept
{
    namespace stdrv = std::ranges::views;
    for (auto i : stdrv::iota(std::size_t{}, rows_to_processed))
    {
        apply_softmax(mat.ith_row(i).subspan(0, rows_to_processed));
    }
}

inline void
apply_softmax(basic::matrix_view<__bf16, row_major> mat, std::size_t rows_to_processed) noexcept
{
    namespace stdrv = std::ranges::views;
    for (auto i : stdrv::iota(std::size_t{}, rows_to_processed))
    {
        apply_softmax(mat.ith_row(i).subspan(0, rows_to_processed));
    }
}

inline auto get_softcap(const float x) noexcept -> float
{
    static constexpr float softcap          = 50.0F;
    static constexpr float one_over_softcap = 1 / softcap;
    return softcap * std::tanh(x * one_over_softcap);
}

template <matrix_kind M>
inline void apply_softcap(M& mat)
{
    for (auto& x : mat.data())
    {
        x = static_cast<M::value_type>(get_softcap(static_cast<float>(x)));
    }
}

template <matrix_kind M>
inline void transpose(const M& src, M& dst) noexcept
{
    namespace stdrv = std::ranges::views;
    assert(src.rows() == dst.cols());
    assert(src.cols() == dst.rows());
    for (auto i : stdrv::iota(std::size_t{}, dst.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, dst.cols())) { dst[i, j] = src[j, i]; }
    }
}

template <matrix_kind M, basic_layout L = row_major>
inline auto get_transpose(const M& src) noexcept -> basic::matrix<typename M::value_type, L>
{
    auto res = *basic::matrix<typename M::value_type, L>::construct(src.cols(), src.rows());
    transpose(src, res);
    return res;
}

template <tile_matrix_kind TM, basic_layout E = row_major, basic_layout I = row_major>
inline auto get_transpose(const TM& src) noexcept -> tiled::matrix<typename TM::value_type, E, I>
{
    auto res = *tiled::matrix<typename TM::value_type, E, I>::construct(
        src.cols(),
        src.rows(),
        src.tile_cols(),
        src.tile_rows());
    transpose(src, res);
    return res;
}

template <matrix_kind M>
inline void causal_masking(M& mat, std::size_t size)
{
    for (std::size_t i = 0; i < size; ++i)
    {
        for (std::size_t j = i + 1; j < size; ++j)
        {
            if constexpr (std::is_same_v<typename M::value_type, __bf16>)
            {
                mat[i, j] = simd::dispatch::default_bf16_ops::scalar_to_bf16(
                    -std::numeric_limits<float>::infinity());
            }
            else
            {
                mat[i, j] = -std::numeric_limits<typename M::value_type>::infinity();
            }
        }
    }
}

template <matrix_kind M>
inline void div_by_root_dk(M& src, std::size_t dk) noexcept
{
    const float scale = 1.0F / static_cast<float>(std::sqrt(dk));
    for (std::size_t i = 0; i < src.rows(); i++)
    {
        for (std::size_t j = 0; j < src.cols(); j++)
        {
            if constexpr (std::is_same_v<typename M::value_type, __bf16>)
            {
                src[i, j] = simd::dispatch::default_bf16_ops::scalar_to_bf16(
                    simd::dispatch::default_bf16_ops::scalar_to_float(src[i, j]) * scale);
            }
            else
            {
                src[i, j] = src[i, j] * scale;
            }
        }
    }
}
inline void div_by_root_dk(std::span<__bf16> src, std::size_t dk) noexcept
{
    const float scale = 1.0F / static_cast<float>(std::sqrt(dk));

    for (__bf16& j : src)
    {
        j = simd::dispatch::default_bf16_ops::scalar_to_bf16(
            simd::dispatch::default_bf16_ops::scalar_to_float(j) * scale);
    }
}
inline void div_by_root_dk(std::span<float> src, std::size_t dk) noexcept
{
    const float scale = 1.0F / static_cast<float>(std::sqrt(dk));

    for (float& j : src) { j = ((j)*scale); }
}

// template <matrix_kind M>
// inline auto multiply_element_wise(M& a, const M& b) noexcept -> std::expected<void,
// status::error>
// {
//     if (a.rows() != b.rows() || a.cols() != b.cols())
//     {
//         return status::error::construct(status::error_code::invalid_dimensions);
//     }
//     avx::vec_mul_accumulate(a.data(), b.data());
//     return {};
// }

// template <matrix_kind M>
// inline auto add_bias(M& src, const M& bias, std::size_t rows_to_process) noexcept
//     -> std::expected<void, status::error>
// {
//     namespace stdrv = std::ranges::views;
//     if (src.cols() != bias.cols())
//     {
//         return status::error::construct(status::error_code::invalid_dimensions);
//     }
//     for (auto i : stdrv::iota(std::size_t{}, rows_to_process))
//     {
//         auto src_row = src.ith_row(i);
//         avx::vec_elem_sum(src_row, src_row, bias.ith_row(0));
//     }
//     return {};
// }

template <matrix_kind M, basic_layout L = row_major>
inline auto split_matrix_horizontal(M& src, std::vector<std::size_t> node_ids) noexcept
    -> std::expected<
        std::vector<basic::matrix<typename M::value_type, L, std::vector, numa_allocator<__bf16>>>,
        status::error>
{
    namespace stdrv         = std::ranges::views;
    using split_matrix_type = basic::
        matrix<typename M::value_type, L, std::vector, numa_allocator<typename M::value_type>>;

    const auto rows   = src.rows();
    const auto cols   = src.cols();
    const auto splits = node_ids.size();

    [[unlikely]] if (rows == 0)
    {
        return status::error::construct(status::error_code::invalid_dimensions);
    }

    const auto split_size = (rows + splits - 1) / splits; // ceil divisioin

    std::vector<split_matrix_type> matrix_splits;
    matrix_splits.reserve(splits);

    for (auto s : stdrv::iota(std::size_t{}, splits))
    {
        const auto size    = std::min(split_size, rows - (s * split_size));
        auto matrix_result = split_matrix_type::construct(size, cols, node_ids.at(s));
        if (!matrix_result) { return matrix_result.error().propagate(); }
        auto res_matrix = std::move(*matrix_result);

        auto row_offset = s * split_size;
#pragma omp parallel for num_threads(model_planner::max_threads) collapse(2)
        for (std::size_t i = 0; i < size; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j) { res_matrix[i, j] = src[row_offset + i, j]; }
        }
        matrix_splits.emplace_back(std::move(res_matrix));
    }

    return matrix_splits;
}

template <matrix_kind M, basic_layout L = row_major>
inline auto
split_matrix_vertically(const M& src, const std::vector<std::size_t>& node_ids) -> std::expected<
    std::vector<
        basic::
            matrix<typename M::value_type, L, std::vector, numa_allocator<typename M::value_type>>>,
    status::error>
{
    namespace stdrv         = std::ranges::views;
    using split_matrix_type = basic::
        matrix<typename M::value_type, L, std::vector, numa_allocator<typename M::value_type>>;

    const auto rows   = src.rows();
    const auto cols   = src.cols();
    const auto splits = node_ids.size();

    [[unlikely]] if (cols == 0)
    {
        return status::error::construct(status::error_code::invalid_dimensions);
    }

    auto split_size = (src.cols() + splits - 1) / splits; // ceil divisioin

    std::vector<split_matrix_type> matrix_splits;
    matrix_splits.reserve(splits);

    for (auto s : stdrv::iota(std::size_t{}, splits))
    {
        const auto size    = std::min(split_size, src.cols() - (s * split_size));
        auto matrix_result = split_matrix_type::construct(src.rows(), size, node_ids.at(s));
        if (!matrix_result) { return matrix_result.error().propagate(); }
        auto res_matrix = std::move(*matrix_result);

        auto col_offset = s * split_size;

#pragma omp parallel for num_threads(model_planner::max_threads) collapse(2)
        for (std::size_t i = 0; i < src.rows(); ++i)
        {
            for (std::size_t j = 0; j < size; ++j) { res_matrix[i, j] = src[i, col_offset + j]; }
        }
        matrix_splits.push_back(std::move(res_matrix));
    }

    return matrix_splits;
}

template <matrix_kind M>
inline void scale_parallel(M& src, const float scale_val) noexcept
{
    kernel::scale_parallel(src.data(), scale_val);
}

template <matrix_kind M>
inline void scale_parallel(M& src, const __bf16 scale_val) noexcept
{
    kernel::scale_parallel(src.data(), scale_val);
}