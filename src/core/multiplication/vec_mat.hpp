#pragma once

#include "../matrices/basic/matrix_view.hpp"
#include "../matrices/matrix_details.hpp"
#include "../utils/utils.hpp"
#include "vec_vec.hpp"

#include <optional>
#include <span>
#include <vector>

/**
 * Following functions can be used as a reference for other implementaions
 */

/**
 * @brief performs multiplication of a vector and a col-major matrix, returns the result as a vector
 *
 * @tparam T data-type
 * @param vec input vector [std::span]
 * @param mat input matrix [col-major basic matrix]
 * @return std::vector<T> multiplication of `vec` and `mat` as std::vector
 */
template <typename T>
inline auto vec_mat_mul(std::span<const T> vec, basic::matrix_view<const T, col_major> mat) noexcept
    -> std::vector<T>
{
    std::vector<T> res(mat.cols());
    for (auto i : in_range({}, mat.cols()))
    {
        // operator[i] returns ith column in a column major matrix as std::span,
        // which can be used as input to vec_dot function to complute the dot product
        auto col = mat[i];
        res[i]   = vec_dot(vec, col);
    }
    return res;
}

/**
 * @brief performs multiplication of a vector and a col-major matrix
 *
 * @tparam T data-type
 * @param vec input vector [std::span]
 * @param mat input matrix [col-major basic matrix]
 * @return std::optional<std::vector<T>> multiplication of `vec` and `mat` as std::vector, or
 * std::nullopt if the size of `vec` is not equal to no. of rows in `mat`
 */
template <typename T>
inline auto
vec_mat_mul_checked(std::span<const T> vec, basic::matrix_view<const T, col_major> mat) noexcept
    -> std::optional<std::vector<T>>
{
    if (vec.size() != mat.rows()) { return {}; }
    std::vector<T> res(mat.cols());
    for (auto i : in_range({}, mat.cols()))
    {
        auto col = mat[i];
        res[i]   = vec_dot(vec, col);
    }
    return res;
}