#pragma once

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && defined(__AMX_TILE__)

    #include "core/simd/avx512_ops.hpp"
    #include <array>
    #include <cmath>
    #include <cstddef>
    #include <cstdint>
    #include <cstdlib>
    #include <cstring>
    #include <immintrin.h>
    #include <sys/syscall.h>
    #include <unistd.h>
    #include <vector>

namespace simd {
    namespace amx {
        static constexpr int ARCH_GET_XCOMP_PERM = 0x1022;
        static constexpr int ARCH_REQ_XCOMP_PERM = 0x1023;
        static constexpr int XFEATURE_XTILECFG   = 17;
        static constexpr int XFEATURE_XTILEDATA  = 18;

        /** For bf16 datatype*/
        static constexpr std::size_t LHS_LOADABLE_ROWS_INTO_AMX_TILE = 16;
        static constexpr std::size_t LHS_LOADABLE_COLS_INTO_AMX_TILE = 32;
        static constexpr std::size_t RHS_LOADABLE_ROWS_INTO_AMX_TILE = 32;
        static constexpr std::size_t RHS_LOADABLE_COLS_INTO_AMX_TILE = 16;
        static constexpr std::size_t OUT_LOADABLE_COLS_INTO_AMX_TILE = 16;
        static constexpr std::size_t AMX_TILE_SIZE_BF16   = static_cast<const std::size_t>(16 * 32);
        static constexpr std::size_t AMX_RESULT_TILE_SIZE = static_cast<const std::size_t>(16 * 16);
        /** End - For bf16 datatype*/

        /**For int8 datatype*/
        static constexpr std::size_t LHS_LOADABLE_ROWS_INTO_AMX_TILE_INT8 = 16;
        static constexpr std::size_t LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8 = 64;
        static constexpr std::size_t RHS_LOADABLE_ROWS_INTO_AMX_TILE_INT8 = 64;
        static constexpr std::size_t RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8 = 16;
        static constexpr std::size_t AMX_TILE_SIZE_INT8 = static_cast<const std::size_t>(16 * 64);
        /** End - For int8 datatype*/

        static auto set_tiledata_use() noexcept -> bool
        {
            // AMX tile-data permission (ARCH_REQ_XCOMP_PERM) is granted per thread
            // and is sticky for the lifetime of that thread, so the arch_prctl
            // syscall only needs to run once per worker. Caching it in a
            // thread_local turns every subsequent call into a plain bool read
            // instead of a serializing kernel syscall on the GEMV/GEMM hot path.
            static thread_local const bool enabled =
                syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
            return enabled;
        }

        /**
         * @brief Structure for tile configuration defined by AMX.
         *
         */
        struct alignas(64) tile_config
        {
            std::uint8_t palette_id;
            std::uint8_t start_row;
            std::array<std::uint8_t, 14> reserved_0;
            std::array<std::uint16_t, 16> colsb;
            std::array<std::uint8_t, 16> rows;
        };

        inline void set_tile_config(
            std::size_t a_rows,
            std::size_t a_column_bytes,
            std::size_t b_rows,
            std::size_t b_column_bytes)
        {
            set_tiledata_use();

            tile_config tileConfig = {};

            tileConfig.palette_id = 1;
            tileConfig.start_row  = 0;

            /* used for output*/
            tileConfig.colsb[0] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[0]  = static_cast<std::uint8_t>(a_rows);

            /* used for input A*/
            tileConfig.colsb[1] = static_cast<std::uint16_t>(a_column_bytes);
            tileConfig.rows[1]  = static_cast<std::uint8_t>(a_rows);

            /* used for input B*/
            tileConfig.colsb[2] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[2]  = static_cast<std::uint8_t>(b_rows);

            /* used for output*/
            tileConfig.colsb[3] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[3]  = static_cast<std::uint8_t>(a_rows);

            /* used for input A*/
            tileConfig.colsb[4] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[4]  = static_cast<std::uint8_t>(b_rows);

            tileConfig.colsb[5] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[5]  = static_cast<std::uint8_t>(a_rows);

            tileConfig.colsb[6] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[6]  = static_cast<std::uint8_t>(b_rows);

            _tile_loadconfig(&tileConfig);
        }
        inline void set_tile_config_2m2n(
            std::size_t a_rows,
            std::size_t a_column_bytes,
            std::size_t b_rows,
            std::size_t b_column_bytes)
        {
            set_tiledata_use();

            tile_config tileConfig = {};

            tileConfig.palette_id = 1;
            tileConfig.start_row  = 0;

            /* used for output m0n0*/
            tileConfig.colsb[0] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[0]  = static_cast<std::uint8_t>(a_rows);

            /* used for output m0n1*/
            tileConfig.colsb[1] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[1]  = static_cast<std::uint8_t>(a_rows);

            /* used for output m1n0*/
            tileConfig.colsb[2] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[2]  = static_cast<std::uint8_t>(a_rows);

            /* used for output m1n1*/
            tileConfig.colsb[3] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[3]  = static_cast<std::uint8_t>(a_rows);

            /* used for input A R0*/
            tileConfig.colsb[4] = static_cast<std::uint16_t>(a_column_bytes);
            tileConfig.rows[4]  = static_cast<std::uint8_t>(a_rows);

            /* used for input A R1*/
            tileConfig.colsb[5] = static_cast<std::uint16_t>(a_column_bytes);
            tileConfig.rows[5]  = static_cast<std::uint8_t>(a_rows);

            /* used for input B R0*/
            tileConfig.colsb[6] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[6]  = static_cast<std::uint8_t>(b_rows);

            /* used for input B R1*/
            tileConfig.colsb[7] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[7]  = static_cast<std::uint8_t>(b_rows);

            _tile_loadconfig(&tileConfig);
        }

        inline void set_tile_config_1m3n(
            std::size_t a_rows,
            std::size_t a_column_bytes,
            std::size_t b_rows,
            std::size_t b_column_bytes)
        {
            set_tiledata_use();

            tile_config tileConfig = {};

            tileConfig.palette_id = 1;
            tileConfig.start_row  = 0;

            /* used for output n0*/
            tileConfig.colsb[0] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[0]  = static_cast<std::uint8_t>(a_rows);

            /* used for output n1*/
            tileConfig.colsb[1] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[1]  = static_cast<std::uint8_t>(a_rows);

            /* used for output n2*/
            tileConfig.colsb[2] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[2]  = static_cast<std::uint8_t>(a_rows);

            /* used for input A*/
            tileConfig.colsb[4] = static_cast<std::uint16_t>(a_column_bytes);
            tileConfig.rows[4]  = static_cast<std::uint8_t>(a_rows);

            /* used for input B n0*/
            tileConfig.colsb[5] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[5]  = static_cast<std::uint8_t>(b_rows);

            /* used for input B n1*/
            tileConfig.colsb[6] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[6]  = static_cast<std::uint8_t>(b_rows);

            /* used for input B n2*/
            tileConfig.colsb[7] = static_cast<std::uint16_t>(b_column_bytes);
            tileConfig.rows[7]  = static_cast<std::uint8_t>(b_rows);

            _tile_loadconfig(&tileConfig);
        }

        /**
         * @brief Maps the 2D position to 1 memory alignment for the input amx tiles.
         *
         * @param row_index
         * @param column_index
         * @param num_tiles_in_row
         * @return std::size_t 1D index
         */
        inline auto map_input_index(
            std::size_t row_index,
            std::size_t column_index,
            std::size_t num_tiles_in_row) -> std::size_t
        {
            return (
                (row_index * AMX_TILE_SIZE_BF16 * num_tiles_in_row) +
                (column_index * AMX_TILE_SIZE_BF16));
        }

        inline auto map_input_index_INT8(
            std::size_t row_index,
            std::size_t column_index,
            std::size_t num_tiles_in_row) -> std::size_t
        {
            return (
                (row_index * AMX_TILE_SIZE_INT8 * num_tiles_in_row) +
                (column_index * AMX_TILE_SIZE_INT8));
        }

        inline void gemm_rm_rm_tm(
            float* __restrict__ out_matrix,
            const __bf16* __restrict__ matrix_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t matrix_a_rows,
            std::size_t matrix_a_cols,
            std::size_t matrix_b_cols,
            std ::size_t matrix_a_col_capacity,
            std ::size_t matrix_b_col_capacity,
            std ::size_t matrix_out_col_capacity,
            bool accumulate_output)
        {
            // TILE_A =  16 x cols_A; TILE_B = 32 X 16
            const std::size_t M =
                std::ceil((float)matrix_a_rows / (float)LHS_LOADABLE_ROWS_INTO_AMX_TILE);
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t K =
                std::ceil((float)matrix_a_cols / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t N_cap =
                std::ceil((float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            std::size_t amx_a_rows = LHS_LOADABLE_ROWS_INTO_AMX_TILE;
            if (matrix_a_rows < LHS_LOADABLE_ROWS_INTO_AMX_TILE) { amx_a_rows = matrix_a_rows; }

            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = matrix_a_col_capacity * 2; // *2 => bf16 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = matrix_out_col_capacity * 4; // *4=> float data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            for (std::size_t m = 0; m < M; ++m)
            {
                std::size_t n = 0;
                for (n = 0; n + 1 < N; n += 2)
                {
                    const std::size_t out_position_1 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t out_position_2 =
                        ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float_1 = out_matrix + out_position_1;
                    auto* tile_data_begin_out_float_2 = out_matrix + out_position_2;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                        _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(3);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position_1 = map_input_index(k, n, N_cap);
                        auto b_position_2 = map_input_index(k, n + 1, N_cap);

                        const auto* tile_data_begin_A   = matrix_a + a_position;
                        const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                        const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                        _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                        _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                        _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                        _tile_dpbf16ps(0, 1, 2);
                        _tile_dpbf16ps(3, 1, 4);
                    }
                    _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stored(3, tile_data_begin_out_float_2, out_stride);
                }

                if (n < N)
                {
                    const std::size_t out_position =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float = out_matrix + out_position;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position = map_input_index(k, n, N_cap);

                        const auto* tile_data_begin_A = matrix_a + a_position;
                        const auto* tile_data_begin_B = matrix_b + b_position;

                        _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                        _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                        _tile_dpbf16ps(0, 1, 2);
                    }
                    _tile_stored(0, tile_data_begin_out_float, out_stride);
                }
            }
            _tile_release();
        }

        inline void gemm_rm_rm_tm_32x32(
            float* __restrict__ out_matrix,
            const __bf16* __restrict__ matrix_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t matrix_a_rows,
            std::size_t matrix_a_cols,
            std::size_t matrix_b_cols,
            std ::size_t matrix_a_col_capacity,
            std ::size_t matrix_b_col_capacity,
            std ::size_t matrix_out_col_capacity,
            bool accumulate_output)
        {
            // TILE_A =  16 x cols_A; TILE_B = 32 X 16
            const std::size_t M =
                std::ceil((float)matrix_a_rows / (float)LHS_LOADABLE_ROWS_INTO_AMX_TILE);
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t K =
                std::ceil((float)matrix_a_cols / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t N_cap =
                std::ceil((float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            std::size_t amx_a_rows = LHS_LOADABLE_ROWS_INTO_AMX_TILE;
            if (matrix_a_rows < LHS_LOADABLE_ROWS_INTO_AMX_TILE) { amx_a_rows = matrix_a_rows; }

            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = matrix_a_col_capacity * 2; // *2 => bf16 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = matrix_out_col_capacity * 4; // *4=> float data type

            if (M == 1) // single A row block: 1x3 blocking so one A load feeds 3 B tiles
            {
                set_tile_config_1m3n(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

                std::size_t n = 0;
                for (; n + 2 < N; n += 3)
                {
                    auto* tile_data_begin_out_float_n0 =
                        out_matrix + (n * OUT_LOADABLE_COLS_INTO_AMX_TILE);
                    auto* tile_data_begin_out_float_n1 =
                        out_matrix + ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE);
                    auto* tile_data_begin_out_float_n2 =
                        out_matrix + ((n + 2) * OUT_LOADABLE_COLS_INTO_AMX_TILE);

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_n0, out_stride);
                        _tile_stream_loadd(1, tile_data_begin_out_float_n1, out_stride);
                        _tile_stream_loadd(2, tile_data_begin_out_float_n2, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(1);
                        _tile_zero(2);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        const auto* tile_data_begin_A =
                            matrix_a + (k * LHS_LOADABLE_COLS_INTO_AMX_TILE);
                        const auto* tile_data_begin_B_1 = matrix_b + map_input_index(k, n, N_cap);
                        const auto* tile_data_begin_B_2 =
                            matrix_b + map_input_index(k, n + 1, N_cap);
                        const auto* tile_data_begin_B_3 =
                            matrix_b + map_input_index(k, n + 2, N_cap);

                        // plain loads (not stream): the NT hint defeats HW prefetch;
                        // measured 1.3-1.7x slower even with B larger than LLC
                        _tile_loadd(4, tile_data_begin_A, a_stride);
                        _tile_loadd(5, tile_data_begin_B_1, b_stride);
                        _tile_loadd(6, tile_data_begin_B_2, b_stride);
                        _tile_loadd(7, tile_data_begin_B_3, b_stride);

                        _tile_dpbf16ps(0, 4, 5);
                        _tile_dpbf16ps(1, 4, 6);
                        _tile_dpbf16ps(2, 4, 7);
                    }
                    _tile_stored(0, tile_data_begin_out_float_n0, out_stride);
                    _tile_stored(1, tile_data_begin_out_float_n1, out_stride);
                    _tile_stored(2, tile_data_begin_out_float_n2, out_stride);
                }

                if (n + 1 < N) // 2-wide remainder
                {
                    auto* tile_data_begin_out_float_n0 =
                        out_matrix + (n * OUT_LOADABLE_COLS_INTO_AMX_TILE);
                    auto* tile_data_begin_out_float_n1 =
                        out_matrix + ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE);

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_n0, out_stride);
                        _tile_stream_loadd(1, tile_data_begin_out_float_n1, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(1);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        const auto* tile_data_begin_A =
                            matrix_a + (k * LHS_LOADABLE_COLS_INTO_AMX_TILE);
                        const auto* tile_data_begin_B_1 = matrix_b + map_input_index(k, n, N_cap);
                        const auto* tile_data_begin_B_2 =
                            matrix_b + map_input_index(k, n + 1, N_cap);

                        _tile_loadd(4, tile_data_begin_A, a_stride);
                        _tile_loadd(5, tile_data_begin_B_1, b_stride);
                        _tile_loadd(6, tile_data_begin_B_2, b_stride);

                        _tile_dpbf16ps(0, 4, 5);
                        _tile_dpbf16ps(1, 4, 6);
                    }
                    _tile_stored(0, tile_data_begin_out_float_n0, out_stride);
                    _tile_stored(1, tile_data_begin_out_float_n1, out_stride);
                    n += 2;
                }

                if (n < N) // last single tile
                {
                    auto* tile_data_begin_out_float =
                        out_matrix + (n * OUT_LOADABLE_COLS_INTO_AMX_TILE);

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        const auto* tile_data_begin_A =
                            matrix_a + (k * LHS_LOADABLE_COLS_INTO_AMX_TILE);
                        const auto* tile_data_begin_B = matrix_b + map_input_index(k, n, N_cap);

                        _tile_loadd(4, tile_data_begin_A, a_stride);
                        _tile_loadd(5, tile_data_begin_B, b_stride);

                        _tile_dpbf16ps(0, 4, 5);
                    }
                    _tile_stored(0, tile_data_begin_out_float, out_stride);
                }

                _tile_release();
                return;
            }

            set_tile_config_2m2n(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            std::size_t m = 0;
            for (; m + 1 < M; m += 2)
            {
                std::size_t n = 0;
                for (n = 0; n + 1 < N; n += 2)
                {
                    const std::size_t out_position_m0n0 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t out_position_m0n1 =
                        ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t out_position_m1n0 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        ((m + 1) * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t out_position_m1n1 =
                        ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        ((m + 1) * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float_m0n0 = out_matrix + out_position_m0n0;
                    auto* tile_data_begin_out_float_m0n1 = out_matrix + out_position_m0n1;
                    auto* tile_data_begin_out_float_m1n0 = out_matrix + out_position_m1n0;
                    auto* tile_data_begin_out_float_m1n1 = out_matrix + out_position_m1n1;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_m0n0, out_stride);
                        _tile_stream_loadd(1, tile_data_begin_out_float_m0n1, out_stride);
                        _tile_stream_loadd(2, tile_data_begin_out_float_m1n0, out_stride);
                        _tile_stream_loadd(3, tile_data_begin_out_float_m1n1, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(1);
                        _tile_zero(2);
                        _tile_zero(3);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position_1 = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                            (m * (amx_a_rows * matrix_a_col_capacity));
                        auto a_position_2 = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                            ((m + 1) * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position_1 = map_input_index(k, n, N_cap);
                        auto b_position_2 = map_input_index(k, n + 1, N_cap);

                        const auto* tile_data_begin_A_1 = matrix_a + a_position_1;
                        const auto* tile_data_begin_A_2 = matrix_a + a_position_2;
                        const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                        const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                        // plain loads (not stream): the NT hint defeats HW prefetch;
                        // measured 1.6x slower on the same loop
                        _tile_loadd(4, tile_data_begin_A_1, a_stride);
                        _tile_loadd(5, tile_data_begin_A_2, a_stride);
                        _tile_loadd(6, tile_data_begin_B_1, b_stride);
                        _tile_loadd(7, tile_data_begin_B_2, b_stride);

                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(1, 4, 7);
                        _tile_dpbf16ps(2, 5, 6);
                        _tile_dpbf16ps(3, 5, 7);
                    }
                    _tile_stored(0, tile_data_begin_out_float_m0n0, out_stride);
                    _tile_stored(1, tile_data_begin_out_float_m0n1, out_stride);
                    _tile_stored(2, tile_data_begin_out_float_m1n0, out_stride);
                    _tile_stored(3, tile_data_begin_out_float_m1n1, out_stride);
                }

                if (n < N) // odd trailing N tile: both row blocks against one B column
                {
                    const std::size_t out_position_m0n0 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));
                    const std::size_t out_position_m1n0 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        ((m + 1) * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float_m0n0 = out_matrix + out_position_m0n0;
                    auto* tile_data_begin_out_float_m1n0 = out_matrix + out_position_m1n0;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_m0n0, out_stride);
                        _tile_stream_loadd(2, tile_data_begin_out_float_m1n0, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(2);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position_1 = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                            (m * (amx_a_rows * matrix_a_col_capacity));
                        auto a_position_2 = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                            ((m + 1) * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position = map_input_index(k, n, N_cap);

                        const auto* tile_data_begin_A_1 = matrix_a + a_position_1;
                        const auto* tile_data_begin_A_2 = matrix_a + a_position_2;
                        const auto* tile_data_begin_B   = matrix_b + b_position;

                        _tile_loadd(4, tile_data_begin_A_1, a_stride);
                        _tile_loadd(5, tile_data_begin_A_2, a_stride);
                        _tile_loadd(6, tile_data_begin_B, b_stride);

                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(2, 5, 6);
                    }
                    _tile_stored(0, tile_data_begin_out_float_m0n0, out_stride);
                    _tile_stored(2, tile_data_begin_out_float_m1n0, out_stride);
                }
            }

            if (m < M) // odd trailing M block: one A row block against B column pairs
            {
                std::size_t n = 0;
                for (n = 0; n + 1 < N; n += 2)
                {
                    const std::size_t out_position_m0n0 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));
                    const std::size_t out_position_m0n1 =
                        ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float_m0n0 = out_matrix + out_position_m0n0;
                    auto* tile_data_begin_out_float_m0n1 = out_matrix + out_position_m0n1;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_m0n0, out_stride);
                        _tile_stream_loadd(1, tile_data_begin_out_float_m0n1, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(1);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position_1 = map_input_index(k, n, N_cap);
                        auto b_position_2 = map_input_index(k, n + 1, N_cap);

                        const auto* tile_data_begin_A   = matrix_a + a_position;
                        const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                        const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                        _tile_loadd(4, tile_data_begin_A, a_stride);
                        _tile_loadd(6, tile_data_begin_B_1, b_stride);
                        _tile_loadd(7, tile_data_begin_B_2, b_stride);

                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(1, 4, 7);
                    }
                    _tile_stored(0, tile_data_begin_out_float_m0n0, out_stride);
                    _tile_stored(1, tile_data_begin_out_float_m0n1, out_stride);
                }

                if (n < N)
                {
                    const std::size_t out_position_m0n0 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float = out_matrix + out_position_m0n0;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position = map_input_index(k, n, N_cap);

                        const auto* tile_data_begin_A = matrix_a + a_position;
                        const auto* tile_data_begin_B = matrix_b + b_position;

                        _tile_loadd(4, tile_data_begin_A, a_stride);
                        _tile_loadd(6, tile_data_begin_B, b_stride);

                        _tile_dpbf16ps(0, 4, 6);
                    }
                    _tile_stored(0, tile_data_begin_out_float, out_stride);
                }
            }
            _tile_release();
        }

        inline void gemv_rm_rm_tm(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            std::size_t vector_a_size,
            std::size_t matrix_b_cols,
            std::size_t vector_a_capacity,
            std::size_t matrix_b_col_capacity,
            std::size_t vector_out_capacity,
            bool accumulate_output)
        {
            // TILE_A =  1 x colsA; TILE_B = 32 X 16
            const std::size_t M = 1;
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t K =
                std::ceil((float)vector_a_size / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t N_cap =
                std::ceil((float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);

            const std::size_t amx_a_rows = 1;
            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = vector_a_capacity * 2; // *2 => bf16 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = vector_out_capacity * 4; // *4=> float data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            std::size_t n = 0;
            for (n = 0; n + 1 < N; n += 2)
            {
                const std::size_t out_position_1 = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;
                const std::size_t out_position_2 = (n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float_1 = out_vector + out_position_1;
                auto* tile_data_begin_out_float_2 = out_vector + out_position_2;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                }
                else
                {
                    _tile_zero(0);
                    _tile_zero(3);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position   = k * LHS_LOADABLE_COLS_INTO_AMX_TILE;
                    auto b_position_1 = map_input_index(k, n, N_cap);
                    auto b_position_2 = map_input_index(k, n + 1, N_cap);

                    const auto* tile_data_begin_A   = vector_a + a_position;
                    const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                    const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                    _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                    _tile_dpbf16ps(0, 1, 2);
                    _tile_dpbf16ps(3, 1, 4);
                }
                _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                _tile_stored(3, tile_data_begin_out_float_2, out_stride);
            }

            if (n < N)
            {
                const std::size_t out_position = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float = out_vector + out_position;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                }
                else
                {
                    _tile_zero(0);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position = k * LHS_LOADABLE_COLS_INTO_AMX_TILE;
                    auto b_position = map_input_index(k, n, N_cap);

                    const auto* tile_data_begin_A = vector_a + a_position;
                    const auto* tile_data_begin_B = matrix_b + b_position;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                    _tile_dpbf16ps(0, 1, 2);
                }
                _tile_stored(0, tile_data_begin_out_float, out_stride);
            }

            _tile_release();
        }

        inline void gemm_rm_rm_tm_bias(
            float* __restrict__ out_matrix,
            const __bf16* __restrict__ matrix_a,
            const __bf16* __restrict__ matrix_b,
            float* __restrict__ bias,
            std::size_t matrix_a_rows,
            std::size_t matrix_a_cols,
            std::size_t matrix_b_cols,
            std ::size_t matrix_a_col_capacity,
            std ::size_t matrix_b_col_capacity,
            std ::size_t matrix_out_col_capacity,
            bool accumulate_output)
        {
            // TILE_A =  16 x cols_A; TILE_B = 32 X 16
            const std::size_t M =
                std::ceil((float)matrix_a_rows / (float)LHS_LOADABLE_ROWS_INTO_AMX_TILE);
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t K =
                std::ceil((float)matrix_a_cols / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t N_cap =
                std::ceil((float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            std::size_t amx_a_rows = LHS_LOADABLE_ROWS_INTO_AMX_TILE;
            if (matrix_a_rows < LHS_LOADABLE_ROWS_INTO_AMX_TILE) { amx_a_rows = matrix_a_rows; }

            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = matrix_a_col_capacity * 2; // *2 => bf16 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = matrix_out_col_capacity * 4; // *4=> float data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            for (std::size_t m = 0; m < M; ++m)
            {
                std::size_t n = 0;
                for (n = 0; n + 1 < N; n += 2)
                {
                    const std::size_t out_position_1 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t out_position_2 =
                        ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t bias_position_1 = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;
                    const std::size_t bias_position_2 = (n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                    auto* tile_data_begin_out_float_1  = out_matrix + out_position_1;
                    auto* tile_data_begin_out_float_2  = out_matrix + out_position_2;
                    auto* tile_data_begin_bias_float_1 = bias + bias_position_1;
                    auto* tile_data_begin_bias_float_2 = bias + bias_position_2;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                        _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                    }
                    else
                    {
                        _tile_stream_loadd(0, tile_data_begin_bias_float_1, 0);
                        _tile_stream_loadd(3, tile_data_begin_bias_float_2, 0);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position_1 = map_input_index(k, n, N_cap);
                        auto b_position_2 = map_input_index(k, n + 1, N_cap);

                        const auto* tile_data_begin_A   = matrix_a + a_position;
                        const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                        const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                        _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                        _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                        _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                        _tile_dpbf16ps(0, 1, 2);
                        _tile_dpbf16ps(3, 1, 4);
                    }
                    _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stored(3, tile_data_begin_out_float_2, out_stride);
                }

                if (n < N)
                {
                    const std::size_t out_position =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));
                    const std::size_t bias_position = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                    auto* tile_data_begin_out_float  = out_matrix + out_position;
                    auto* tile_data_begin_bias_float = bias + bias_position;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                    }
                    else
                    {
                        _tile_stream_loadd(0, tile_data_begin_bias_float, 0);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position = map_input_index(k, n, N_cap);

                        const auto* tile_data_begin_A = matrix_a + a_position;
                        const auto* tile_data_begin_B = matrix_b + b_position;

                        _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                        _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                        _tile_dpbf16ps(0, 1, 2);
                    }
                    _tile_stored(0, tile_data_begin_out_float, out_stride);
                }
            }
            _tile_release();
        }

        inline void gemv_rm_rm_tm_bias(
            float* __restrict__ out_vector,
            const __bf16* __restrict__ vector_a,
            const __bf16* __restrict__ matrix_b,
            float* __restrict__ bias,
            std::size_t vector_a_size,
            std::size_t matrix_b_cols,
            std::size_t vector_a_capacity,
            std::size_t matrix_b_col_capacity,
            std::size_t vector_out_capacity,
            bool accumulate_output)
        {
            // TILE_A =  1 x colsA; TILE_B = 32 X 16
            const std::size_t M = 1;
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t K =
                std::ceil((float)vector_a_size / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE);
            const std::size_t N_cap =
                std::ceil((float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE);

            const std::size_t amx_a_rows = 1;
            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = vector_a_capacity * 2; // *2 => bf16 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = vector_out_capacity * 4; // *4=> float data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            std::size_t n = 0;
            for (n = 0; n + 1 < N; n += 2)
            {
                const std::size_t out_position_1 = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;
                const std::size_t out_position_2 = (n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                const std::size_t bias_position_1 = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;
                const std::size_t bias_position_2 = (n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float_1  = out_vector + out_position_1;
                auto* tile_data_begin_out_float_2  = out_vector + out_position_2;
                auto* tile_data_begin_bias_float_1 = bias + bias_position_1;
                auto* tile_data_begin_bias_float_2 = bias + bias_position_2;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                }
                else
                {
                    _tile_stream_loadd(0, tile_data_begin_bias_float_1, 0);
                    _tile_stream_loadd(3, tile_data_begin_bias_float_2, 0);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position   = k * LHS_LOADABLE_COLS_INTO_AMX_TILE;
                    auto b_position_1 = map_input_index(k, n, N_cap);
                    auto b_position_2 = map_input_index(k, n + 1, N_cap);

                    const auto* tile_data_begin_A   = vector_a + a_position;
                    const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                    const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                    _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                    _tile_dpbf16ps(0, 1, 2);
                    _tile_dpbf16ps(3, 1, 4);
                }
                _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                _tile_stored(3, tile_data_begin_out_float_2, out_stride);
            }

            if (n < N)
            {
                const std::size_t out_position = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float = out_vector + out_position;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                }
                else
                {
                    _tile_zero(0);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position = k * LHS_LOADABLE_COLS_INTO_AMX_TILE;
                    auto b_position = map_input_index(k, n, N_cap);

                    const auto* tile_data_begin_A = vector_a + a_position;
                    const auto* tile_data_begin_B = matrix_b + b_position;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                    _tile_dpbf16ps(0, 1, 2);
                }
                _tile_stored(0, tile_data_begin_out_float, out_stride);
            }

            _tile_release();
        }

        inline void gemv_rm_rm_tm(
            std::int32_t* __restrict__ out_vector,
            const std::int8_t* __restrict__ vector_a,
            const std::int8_t* __restrict__ matrix_b,
            std::size_t vector_a_size,
            std::size_t matrix_b_cols,
            std::size_t vector_a_capacity,
            std::size_t matrix_b_col_capacity,
            std::size_t vector_out_capacity,
            bool accumulate_output)
        {
            // std::vector<std::int32_t> out_vector2(matrix_b_cols, 0);
            // std::int32_t* __restrict__ out_vector = out_vector2.data();
            // TILE_A =  1 x colsA; TILE_B = 32 X 16
            const std::size_t M = 1;
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            const std::size_t K =
                std::ceil((float)vector_a_size / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            const std::size_t N_cap = std::ceil(
                (float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);

            const std::size_t amx_a_rows = 1;
            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = vector_a_capacity * 1; // *1 => int8 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = vector_out_capacity * 4; // *4=> int32 data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            std::size_t n = 0;
            for (n = 0; n + 1 < N; n += 2)
            {
                const std::size_t out_position_1 = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;
                const std::size_t out_position_2 = (n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float_1 = out_vector + out_position_1;
                auto* tile_data_begin_out_float_2 = out_vector + out_position_2;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                }
                else
                {
                    _tile_zero(0);
                    _tile_zero(3);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position   = k * LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8;
                    auto b_position_1 = map_input_index_INT8(k, n, N_cap);
                    auto b_position_2 = map_input_index_INT8(k, n + 1, N_cap);

                    const auto* tile_data_begin_A   = vector_a + a_position;
                    const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                    const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                    _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                    _tile_dpbssd(0, 1, 2);
                    _tile_dpbssd(3, 1, 4);
                }
                _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                _tile_stored(3, tile_data_begin_out_float_2, out_stride);
            }

            if (n < N)
            {
                const std::size_t out_position = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float = out_vector + out_position;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                }
                else
                {
                    _tile_zero(0);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position = k * LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8;
                    auto b_position = map_input_index_INT8(k, n, N_cap);

                    const auto* tile_data_begin_A = vector_a + a_position;
                    const auto* tile_data_begin_B = matrix_b + b_position;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                    _tile_dpbssd(0, 1, 2);
                }
                _tile_stored(0, tile_data_begin_out_float, out_stride);
            }

            _tile_release();
        }

        inline void gemm_rm_rm_tm(
            std::int32_t* __restrict__ out_matrix,
            const int8_t* __restrict__ matrix_a,
            const int8_t* __restrict__ matrix_b,
            std::size_t matrix_a_rows,
            std::size_t matrix_a_cols,
            std::size_t matrix_b_cols,
            std ::size_t matrix_a_col_capacity,
            std ::size_t matrix_b_col_capacity,
            std ::size_t matrix_out_col_capacity,
            bool accumulate_output)
        {
            // TILE_A =  16 x cols_A; TILE_B = 32 X 16
            const std::size_t M =
                std::ceil((float)matrix_a_rows / (float)LHS_LOADABLE_ROWS_INTO_AMX_TILE);
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            const std::size_t K =
                std::ceil((float)matrix_a_cols / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            const std::size_t N_cap = std::ceil(
                (float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            std::size_t amx_a_rows = LHS_LOADABLE_ROWS_INTO_AMX_TILE;
            if (matrix_a_rows < LHS_LOADABLE_ROWS_INTO_AMX_TILE) { amx_a_rows = matrix_a_rows; }

            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = matrix_a_col_capacity; // *2 => bf16 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = matrix_out_col_capacity * 4; // *4=> float data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            for (std::size_t m = 0; m < M; ++m)
            {
                std::size_t n = 0;
                for (n = 0; n + 1 < N; n += 2)
                {
                    const std::size_t out_position_1 =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    const std::size_t out_position_2 =
                        ((n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float_1 = out_matrix + out_position_1;
                    auto* tile_data_begin_out_float_2 = out_matrix + out_position_2;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                        _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                        _tile_zero(3);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position_1 = map_input_index_INT8(k, n, N_cap);
                        auto b_position_2 = map_input_index_INT8(k, n + 1, N_cap);

                        const auto* tile_data_begin_A   = matrix_a + a_position;
                        const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                        const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                        _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                        _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                        _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                        _tile_dpbssd(0, 1, 2);
                        _tile_dpbssd(3, 1, 4);
                    }
                    _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stored(3, tile_data_begin_out_float_2, out_stride);
                }

                if (n < N)
                {
                    const std::size_t out_position =
                        (n * OUT_LOADABLE_COLS_INTO_AMX_TILE) +
                        (m * (LHS_LOADABLE_ROWS_INTO_AMX_TILE * matrix_out_col_capacity));

                    auto* tile_data_begin_out_float = out_matrix + out_position;

                    if (accumulate_output)
                    {
                        _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                    }
                    else
                    {
                        _tile_zero(0);
                    }

                    for (std::size_t k = 0; k < K; k += 1)
                    {
                        auto a_position = (k * LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8) +
                                          (m * (amx_a_rows * matrix_a_col_capacity));
                        auto b_position = map_input_index_INT8(k, n, N_cap);

                        const auto* tile_data_begin_A = matrix_a + a_position;
                        const auto* tile_data_begin_B = matrix_b + b_position;

                        _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                        _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                        _tile_dpbssd(0, 1, 2);
                    }
                    _tile_stored(0, tile_data_begin_out_float, out_stride);
                }
            }
            _tile_release();
        }

        inline void gemv_rm_rm_tm(
            std::int32_t* __restrict__ out_vector1,
            const std::int8_t* __restrict__ vector_a,
            const std::int8_t* __restrict__ matrix_b,
            std::size_t vector_a_size,
            std::size_t matrix_b_cols,
            std::size_t vector_a_capacity,
            std::size_t matrix_b_col_capacity,
            std::size_t vector_out_capacity,
            bool accumulate_output,
            float* __restrict__ dst,
            const float* __restrict__ scale_b,
            __m512 scale_a_vec)
        {
            // std::vector<std::int32_t> out_vector2(matrix_b_cols, 0);
            // std::int32_t* __restrict__ out_vector = out_vector2.data();
            // TILE_A =  1 x colsA; TILE_B = 32 X 16

            std::vector<std::int32_t> out(vector_out_capacity, 0);
            std::int32_t* __restrict__ out_vector = out.data();

            const std::size_t M = 1;
            const std::size_t N =
                std::ceil((float)matrix_b_cols / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            const std::size_t K =
                std::ceil((float)vector_a_size / (float)LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);
            const std::size_t N_cap = std::ceil(
                (float)matrix_b_col_capacity / (float)RHS_LOADABLE_COLS_INTO_AMX_TILE_INT8);

            const std::size_t amx_a_rows = 1;
            const std::size_t amx_a_cols = 64;
            const std::size_t amx_b_rows = 16;
            const std::size_t amx_b_cols = 64;

            const std::size_t a_stride   = vector_a_capacity * 1; // *1 => int8 datatype
            const std::size_t b_stride   = 64;
            const std::size_t out_stride = vector_out_capacity * 4; // *4=> int32 data type

            set_tile_config(amx_a_rows, amx_a_cols, amx_b_rows, amx_b_cols);

            std::size_t n = 0;
            for (n = 0; n + 1 < N; n += 2)
            {
                const std::size_t out_position_1 = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;
                const std::size_t out_position_2 = (n + 1) * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float_1 = out_vector + out_position_1;
                auto* tile_data_begin_out_float_2 = out_vector + out_position_2;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float_1, out_stride);
                    _tile_stream_loadd(3, tile_data_begin_out_float_2, out_stride);
                }
                else
                {
                    _tile_zero(0);
                    _tile_zero(3);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position   = k * LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8;
                    auto b_position_1 = map_input_index_INT8(k, n, N_cap);
                    auto b_position_2 = map_input_index_INT8(k, n + 1, N_cap);

                    const auto* tile_data_begin_A   = vector_a + a_position;
                    const auto* tile_data_begin_B_1 = matrix_b + b_position_1;
                    const auto* tile_data_begin_B_2 = matrix_b + b_position_2;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B_1, b_stride);
                    _tile_stream_loadd(4, tile_data_begin_B_2, b_stride);

                    _tile_dpbssd(0, 1, 2);
                    _tile_dpbssd(3, 1, 4);
                }
                _tile_stored(0, tile_data_begin_out_float_1, out_stride);
                _tile_stored(3, tile_data_begin_out_float_2, out_stride);
                const auto i32_vec  = _mm512_loadu_epi32(tile_data_begin_out_float_1);
                const auto fp32_vec = _mm512_cvtepi32_ps(i32_vec);
                const auto sb_vec   = simd::avx512::load(scale_b + n);
                const auto result =
                    simd::avx512::mul_f32(simd::avx512::mul_f32(fp32_vec, scale_a_vec), sb_vec);
                simd::avx512::store(dst + n, result);
                const auto i32_vec1  = _mm512_loadu_epi32(tile_data_begin_out_float_2);
                const auto fp32_vec1 = _mm512_cvtepi32_ps(i32_vec1);
                const auto sb_vec1   = simd::avx512::load(scale_b + n + 16);
                const auto result1 =
                    simd::avx512::mul_f32(simd::avx512::mul_f32(fp32_vec1, scale_a_vec), sb_vec1);
                simd::avx512::store(dst + n + 16, result1);
            }

            if (n < N)
            {
                const std::size_t out_position = n * OUT_LOADABLE_COLS_INTO_AMX_TILE;

                auto* tile_data_begin_out_float = out_vector + out_position;

                if (accumulate_output)
                {
                    _tile_stream_loadd(0, tile_data_begin_out_float, out_stride);
                }
                else
                {
                    _tile_zero(0);
                }

                for (std::size_t k = 0; k < K; k += 1)
                {
                    auto a_position = k * LHS_LOADABLE_COLS_INTO_AMX_TILE_INT8;
                    auto b_position = map_input_index_INT8(k, n, N_cap);

                    const auto* tile_data_begin_A = vector_a + a_position;
                    const auto* tile_data_begin_B = matrix_b + b_position;

                    _tile_stream_loadd(1, tile_data_begin_A, a_stride);
                    _tile_stream_loadd(2, tile_data_begin_B, b_stride);

                    _tile_dpbssd(0, 1, 2);
                }
                _tile_stored(0, tile_data_begin_out_float, out_stride);
                const auto i32_vec  = _mm512_loadu_epi32(tile_data_begin_out_float);
                const auto fp32_vec = _mm512_cvtepi32_ps(i32_vec);
                const auto sb_vec   = simd::avx512::load(scale_b + n);
                const auto result =
                    simd::avx512::mul_f32(simd::avx512::mul_f32(fp32_vec, scale_a_vec), sb_vec);
                simd::avx512::store(dst + n, result);
            }

            _tile_release();
        }

    } // namespace amx
} // namespace simd

#endif // x86 && AMX
