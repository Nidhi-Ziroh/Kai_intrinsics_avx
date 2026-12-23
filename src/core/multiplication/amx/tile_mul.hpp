#pragma once
#ifdef __AMX_TILE__

#include "../../error/error.hpp"
#include "../../error/error_utils.hpp"
#include "../../matrices/basic/matrix_view.hpp"
#include "../../matrices/matrix_details.hpp"
#include "../../matrices/tiled/matrix_view.hpp"
#include "core/matrices/amx/lhs/matrix_view.hpp"
#include "core/utils/conversions.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#  include <immintrin.h>
#endif
#include <optional>
#include <sys/syscall.h>
#include <unistd.h>

namespace amx::config {

    [[maybe_unused]]
    static constexpr int ARCH_GET_XCOMP_PERM = 0x1022;
    static constexpr int ARCH_REQ_XCOMP_PERM = 0x1023;
    [[maybe_unused]]
    static constexpr int XFEATURE_XTILECFG  = 0x11;
    static constexpr int XFEATURE_XTILEDATA = 0x12;

    /** For bf16 datatype*/
    static constexpr std::size_t LHS_LOADABLE_ROWS_INTO_AMX_TILE = 16;
    static constexpr std::size_t LHS_LOADABLE_COLS_INTO_AMX_TILE = 32;
    static constexpr std::size_t RHS_LOADABLE_ROWS_INTO_AMX_TILE = 32;
    static constexpr std::size_t RHS_LOADABLE_COLS_INTO_AMX_TILE = 16;
    static constexpr std::size_t OUT_LOADABLE_COLS_INTO_AMX_TILE = 16;

    struct tile_config
    {
        std::uint8_t palette_id;
        std::uint8_t start_row;
        std::uint8_t reserved_0[14];
        std::uint16_t colsb[16];
        std::uint8_t rows[16];
    };

    inline auto set_tiledata_use() noexcept -> std::expected<void, status::error>
    {
        // NOLINTNEXTLINE
        if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0) { return {}; }
        return status::error::construct(
            status::error_code::unsupported_operation,
            "error while setting up amx-tmul");
    }

    inline auto set_tile_config(
        const std::uint8_t a_rows,
        const std::uint16_t a_colsb,
        const std::uint8_t b_rows,
        const std::uint16_t b_colsb,
        const std::uint8_t rem_a_rows = 16) noexcept -> std::expected<void, status::error>
    {
        if (auto err = status::check_error(set_tiledata_use())) { return err->propagate(); }

        tile_config tile_con{};

        tile_con.palette_id = 1;
        tile_con.start_row  = 0;

        // result
        tile_con.rows[0]  = a_rows;
        tile_con.colsb[0] = b_colsb;

        // input A
        tile_con.rows[1]  = a_rows;
        tile_con.colsb[1] = a_colsb;

        // input B
        tile_con.rows[2]  = b_rows;
        tile_con.colsb[2] = b_colsb;

        tile_con.rows[3]  = b_rows;
        tile_con.colsb[3] = b_colsb;

        // result
        tile_con.rows[4]  = a_rows;
        tile_con.colsb[4] = b_colsb;

        // reminder rows of a
        tile_con.rows[5]  = rem_a_rows;
        tile_con.colsb[5] = a_colsb;

        // result for reminder
        tile_con.rows[6]  = rem_a_rows;
        tile_con.colsb[6] = b_colsb;

        _tile_loadconfig(&tile_con);

        return {};
    }
} // namespace amx::config

namespace amx {
    inline void hardware_mul(
        basic::matrix_view<float, row_major> r,
        basic::matrix_view<const __bf16, row_major> a,
        basic::matrix_view<const __bf16, row_major> b) noexcept
    {
        static constexpr std::size_t ROWS     = 16;
        static constexpr std::size_t COLBYTES = 64;

        static constexpr std::size_t STRIDE_A = 64;
        static constexpr std::size_t STRIDE_B = 64;
        static constexpr std::size_t STRIDE_R = 64; // 64 or 128

        config::set_tile_config(ROWS, COLBYTES, ROWS, COLBYTES);
        _tile_loadd(0, r.data_handle(), STRIDE_R);
        _tile_loadd(1, a.data_handle(), STRIDE_A);
        _tile_loadd(2, b.data_handle(), STRIDE_B);
        _tile_dpbf16ps(0, 1, 2);
        _tile_stored(0, r.data_handle(), STRIDE_R);
        _tile_release();
    }

    inline auto tile_mat_mul(
        tiled::matrix_view<float, row_major, row_major> r_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> a_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> b_mat) noexcept
        -> std::expected<void, status::error>
    {
        static constexpr std::size_t AMX_ROWS      = 16;
        static constexpr std::size_t AMX_COL_BYTES = 64;

        static constexpr std::size_t STRIDE_A = 64;
        static constexpr std::size_t STRIDE_B = 64;
        static constexpr std::size_t STRIDE_R = 64;

        if (auto err = status::check_error(
                amx::config::set_tile_config(AMX_ROWS, AMX_COL_BYTES, AMX_ROWS, AMX_COL_BYTES)))
        {
            return err->propagate();
        }

        for (std::size_t ti = 0; ti < a_mat.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < b_mat.vertical_tiles(); ++tj)
            {
                auto r_tile = r_mat.tile(ti, tj);
                _tile_loadd(0, r_tile.data_handle(), STRIDE_R);
                for (std::size_t tk = 0; tk < a_mat.vertical_tiles(); ++tk)
                {
                    auto a_tile = a_mat.tile(ti, tk);
                    auto b_tile = b_mat.tile(tk, tj);
                    _tile_loadd(1, a_tile.data_handle(), STRIDE_A);
                    _tile_loadd(2, b_tile.data_handle(), STRIDE_B);
                    _tile_dpbf16ps(0, 1, 2);
                }
                _tile_stored(0, r_tile.data_handle(), STRIDE_R);
            }
        }
        _tile_release();
        return {};
    }

    /**
     * @brief Multiplies A tile and B tile and stores in the row_major resultant buffer.
     *
     * @param r_mat Result buffer
     * @param a_mat Tile of A matrix
     * @param b_mat Tile of B matrix
     * @param b_mat_idx N index of b_mat in the original matrix
     * @return std::expected<void, status::error>
     */
    inline auto tile_mat_mul_row_major_result(
        tiled::matrix_view<float, row_major, row_major> r_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> a_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> b_mat,
        std::size_t b_mat_idx) -> std::expected<void, status::error>
    {
        static constexpr std::size_t AMX_ROWS      = 16;
        static constexpr std::size_t AMX_COL_BYTES = 64;

        static constexpr std::size_t STRIDE_A = 64;
        static constexpr std::size_t STRIDE_B = 64;
        const std::size_t STRIDE_R            = r_mat.cols() * sizeof(float);

        if (auto err = status::check_error(
                amx::config::set_tile_config(AMX_ROWS, AMX_COL_BYTES, AMX_ROWS, AMX_COL_BYTES)))
        {
            return err->propagate();
        }

        for (std::size_t ti = 0; ti < a_mat.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < b_mat.vertical_tiles(); ++tj)
            {
                const std::size_t out_position =
                    (tj * config::OUT_LOADABLE_COLS_INTO_AMX_TILE) + (b_mat_idx * b_mat.cols()) +
                    (ti * (config::LHS_LOADABLE_ROWS_INTO_AMX_TILE * r_mat.cols()));
                const auto* r_tile_position = r_mat.data_handle() + out_position;

                _tile_loadd(0, r_tile_position, STRIDE_R);

                for (std::size_t tk = 0; tk < a_mat.vertical_tiles(); ++tk)
                {
                    auto a_tile = a_mat.tile(ti, tk);
                    auto b_tile = b_mat.tile(tk, tj);
                    _tile_loadd(1, a_tile.data_handle(), STRIDE_A);
                    _tile_loadd(2, b_tile.data_handle(), STRIDE_B);
                    _tile_dpbf16ps(0, 1, 2);
                }
                _tile_stored(0, r_tile_position, STRIDE_R);
            }
        }
        _tile_release();
        return {};
    }

    /**
     * @brief Multiplies A tile in row major format and B tile and stores in the row_major resultant
     * buffer.
     *
     * @param r_mat Result buffer
     * @param a_mat Tile of A matrix in row major
     * @param b_mat Tile of B matrix
     * @param b_mat_idx N index of b_mat in the original matrix
     * @return std::expected<void, status::error>
     */
    inline auto tile_mat_mul_row_major_input_output(
        tiled::matrix_view<float, row_major, row_major> r_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> a_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> b_mat,
        std::size_t b_mat_col_idx) -> std::expected<void, status::error>
    {
        static constexpr std::size_t AMX_ROWS      = 16;
        static constexpr std::size_t AMX_COL_BYTES = 64;

        const std::size_t STRIDE_A            = a_mat.cols() * sizeof(__bf16);
        static constexpr std::size_t STRIDE_B = 64;
        const std::size_t STRIDE_R            = r_mat.cols() * sizeof(float);

        if (auto err = status::check_error(
                amx::config::set_tile_config(AMX_ROWS, AMX_COL_BYTES, AMX_ROWS, AMX_COL_BYTES)))
        {
            return err->propagate();
        }

        for (std::size_t ti = 0; ti < a_mat.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < b_mat.vertical_tiles(); ++tj)
            {
                const std::size_t out_position =
                    (tj * config::OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                    (b_mat_col_idx * b_mat.cols()) +
                    (ti * (config::LHS_LOADABLE_ROWS_INTO_AMX_TILE * r_mat.cols()));
                const auto* r_tile_position = r_mat.data_handle() + out_position;

                _tile_loadd(0, r_tile_position, STRIDE_R);

                for (std::size_t tk = 0; tk < a_mat.vertical_tiles(); ++tk)
                {
                    auto a_position = (tk * config::LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                      +(ti * (AMX_ROWS * a_mat.cols()));
                    const auto* a_tile_position = a_mat.data_handle() + a_position;

                    auto b_tile = b_mat.tile(tk, tj);

                    _tile_loadd(1, a_tile_position, STRIDE_A);
                    _tile_loadd(2, b_tile.data_handle(), STRIDE_B);
                    _tile_dpbf16ps(0, 1, 2);
                }
                _tile_stored(0, r_tile_position, STRIDE_R);
            }
        }
        _tile_release();
        return {};
    }
    inline auto basic_basic_lhs_tiled_rhs_tiled_mul(
        basic::matrix_view<__bf16, row_major> r_mat_bf16,
        basic::matrix_view<float, row_major> r_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> a_mat,
        tiled::matrix_view<const __bf16, row_major, row_major> b_mat)
        -> std::expected<void, status::error>
    {
        static constexpr std::size_t AMX_ROWS      = 16;
        static constexpr std::size_t AMX_COL_BYTES = 64;

        const std::size_t STRIDE_A            = a_mat.cols() * sizeof(__bf16);
        static constexpr std::size_t STRIDE_B = 64;
        const std::size_t STRIDE_R            = r_mat.cols() * sizeof(float);

        if (auto err = status::check_error(
                amx::config::set_tile_config(AMX_ROWS, AMX_COL_BYTES, AMX_ROWS, AMX_COL_BYTES)))
        {
            return err->propagate();
        }

        for (std::size_t ti = 0; ti < a_mat.horizontal_tiles(); ++ti)
        {
            for (std::size_t tj = 0; tj < b_mat.vertical_tiles(); ++tj)
            {
                const std::size_t out_position =
                    (tj * config::OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                    (ti * (config::LHS_LOADABLE_ROWS_INTO_AMX_TILE * r_mat.cols()));
                const auto* r_tile_position = r_mat.data_handle() + out_position;

                _tile_loadd(0, r_tile_position, STRIDE_R);

                for (std::size_t tk = 0; tk < a_mat.vertical_tiles(); ++tk)
                {
                    auto a_position = (tk * config::LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                      +(ti * (AMX_ROWS * a_mat.cols()));
                    const auto* a_tile_position = a_mat.data_handle() + a_position;

                    auto b_tile = b_mat.tile(tk, tj);

                    _tile_loadd(1, a_tile_position, STRIDE_A);
                    _tile_loadd(2, b_tile.data_handle(), STRIDE_B);
                    _tile_dpbf16ps(0, 1, 2);
                }
                _tile_stored(0, r_tile_position, STRIDE_R);
            }
        }
        _tile_release();
        fp32_to_bf16(r_mat.data(), r_mat_bf16.data());
        return {};
    }

} // namespace amx
#endif