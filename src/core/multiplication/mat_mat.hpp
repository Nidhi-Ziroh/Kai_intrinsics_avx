#pragma once

#include "../matrices/basic/matrix_view.hpp"
#include "../matrices/matrix_details.hpp"
#include "../matrices/tiled/matrix_view.hpp"
#include "../utils/utils.hpp"
#include "vec_vec.hpp"

/**
 * Following functions can be used as a reference for other implementaions
 */

/**
 * @brief performs matrix multiplication of 2 row-major matrices and stores the result in a
 * preallocated row-major matrix
 *
 * @tparam T data-type of the input matrices
 * @tparam R data-type of the result matrix
 * @param res_mat row-major result matrix (must be non const)
 * @param a_mat row-major matrix
 * @param b_mat row-major matrix
 */
template <typename T, typename R>
inline void mat_mat_mul(
    basic::matrix_view<R, row_major> res_mat,
    basic::matrix_view<const T, row_major> a_mat,
    basic::matrix_view<const T, row_major> b_mat) noexcept
{
    for (auto i : in_range({}, a_mat.rows())) // for(std::size_t i = 0; i < a_mat.rows(); ++i)
    {
        for (auto j : in_range({}, b_mat.cols()))
        {
            R sum{};
            for (auto k : in_range({}, a_mat.cols())) { sum += a_mat[i, k] * b_mat[k, j]; }
            res_mat[i, j] += sum; // operator[i, j] return the object at logical location (i, j)
        }
    }
}

/**
 * @brief performs matrix multiplication of a row-major matrix (lhs) and a column major matrix (rhs)
 * and stores the result in a preallocated row-major matrix
 *
 * @tparam T data-type of the input matrices
 * @tparam R data-type of the result matrix
 * @param res_mat result matrix [row-major basic matrix] (must be non const)
 * @param a_mat input matrix a [row-major basic matrix]
 * @param b_mat input matrix b [col-major basic matrix]
 */
template <typename T, typename R>
inline void mat_mat_mul(
    basic::matrix_view<R, row_major> res_mat,
    basic::matrix_view<const T, row_major> a_mat,
    basic::matrix_view<const T, col_major> b_mat) noexcept
{
    for (auto i : in_range({}, a_mat.rows()))
    {
        // operator[i] returns ith row in a row-major matrix and ith column in a column major matrix
        // as std::span, which can be used as input to vec_dot function to complute the dot product
        auto a_row = a_mat[i];
        for (auto j : in_range({}, b_mat.cols()))
        {
            auto b_col    = b_mat[i];
            res_mat[i, j] = // operator[i, j] return the object at logical location (i, j)
                vec_dot(a_row, b_col);
        }
    }
}

/**
 * @brief performs matrix multiplication of two row-major row-major tiled matrices and stores the
 * result in a preallocated row-major row-major tiled
 *
 * @tparam T data-type of the input matrices
 * @tparam R data-type of the result matrix
 * @param res_tmat result matrix [row-major row-major tiled matrix] (must be non const)
 * @param a_tmat input matrix a [row-major row-major tiled matrix]
 * @param b_tmat input matrix b [row-major row-major tiled matrix]
 */
template <typename T, typename R>
inline void mat_mat_mul(
    tiled::matrix_view<R, row_major, row_major> res_tmat,
    tiled::matrix_view<const T, row_major, row_major> a_tmat,
    tiled::matrix_view<const T, row_major, row_major> b_tmat) noexcept
{
    // ti, tj, tk are the tile indices, not to be confused with element indices
    for (auto ti : in_range({}, a_tmat.horizontal_tiles()))
    {
        for (auto tj : in_range({}, b_tmat.vertical_tiles()))
        {
            // function tile(ti, tj) return the tile at the location (ti, tj) as a
            // basic::matrix_view, which is then used as input for basic matrix mat_mat_mul
            auto c_tile = res_tmat.tile(ti, tj);
            for (auto tk : in_range({}, a_tmat.vertical_tiles()))
            {
                auto a_tile = a_tmat.tile(ti, tk);
                auto b_tile = b_tmat.tile(tk, tj);
                mat_mat_mul(c_tile, a_tile, b_tile);
            }
        }
    }
}