#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

struct row_major
{
};

struct col_major
{
};

template <typename Layout>
concept basic_layout = std::is_same_v<Layout, row_major> || std::is_same_v<Layout, col_major>;

template <typename T>
concept array_kind = requires(const T& a, const std::size_t i) {
    typename T::value_type;
    typename T::size_type;
    typename T::iterator;
    { a.size() } -> std::convertible_to<typename T::size_type>;
    { a[i] } -> std::convertible_to<const typename T::value_type&>;
};

template <typename T>
concept matrix_condition = requires(const T& m) {
    typename T::value_type;
    typename T::size_type;
    { m.rows() } -> std::convertible_to<typename T::size_type>;
    { m.cols() } -> std::convertible_to<typename T::size_type>;
};

template <typename T>
concept matrix_kind =
    matrix_condition<T> && requires(const T& m, const std::size_t i, const std::size_t j) {
        { m[i, j] } -> std::convertible_to<const typename T::value_type&>;
    };

template <typename T>
concept tile_matrix_kind =
    matrix_condition<T> && requires(const T& tmat, const std::size_t ti, const std::size_t tj) {
        { tmat.tile(ti, tj) };
        { tmat.tile_rows() } -> std::convertible_to<typename T::size_type>;
        { tmat.tile_cols() } -> std::convertible_to<typename T::size_type>;
        { tmat.vertical_tiles() } -> std::convertible_to<typename T::size_type>;
        { tmat.horizontal_tiles() } -> std::convertible_to<typename T::size_type>;
    };
