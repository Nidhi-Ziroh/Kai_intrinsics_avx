#pragma once

#include "../../error/error.hpp"
#include "../../utils/utils.hpp"
#include "../basic/matrix_view.hpp"
#include "../matrix_details.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/numa_allocator.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "span_vector.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tiled {
    template <typename T, basic_layout E, basic_layout I>
    class matrix_view;

    template <
        typename T,
        basic_layout E,
        basic_layout I,
        template <typename...> class Container = std::vector,
        class Allocator                        = std::allocator<T>>
        requires(std::is_same_v<T, std::remove_cvref_t<T>>)
    class matrix
    {
    public:
        using value_type   = T;
        using ext_layout   = E;
        using int_layout   = I;
        using allocator    = Allocator;
        using storage_type = Container<value_type, allocator>;
        using self_type    = matrix<value_type, ext_layout, int_layout, Container, Allocator>;
        using size_type    = std::size_t;
        using csize_type   = const size_type;
        using error_type   = status::error;
        using errc         = status::error_code;

    private:
        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

        template <typename Self, template <typename...> class Wrapper, typename... Args>
        using cc_wrapper_type = Wrapper<cc_value_type<Self>, Args...>;

        template <typename Self>
        using cc_tile_type = cc_wrapper_type<Self, basic::matrix_view, int_layout>;

    public:
        static constexpr auto construct(
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols) noexcept -> std::expected<self_type, error_type>
        {
            return construct(rows, cols, rows, cols, tile_rows, tile_cols);
        }

        static constexpr auto construct(
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols,
            csize_type node_id) noexcept -> std::expected<self_type, error_type>
        {
            return construct(rows, cols, rows, cols, tile_rows, tile_cols, node_id);
        }

        static constexpr auto reserve(
            csize_type row_cap,
            csize_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols) noexcept -> std::expected<self_type, error_type>
        {
            return construct(0, 0, row_cap, col_cap, tile_rows, tile_cols);
        }

        static constexpr auto construct(
            csize_type rows,
            csize_type cols,
            size_type row_cap,
            size_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols) noexcept -> std::expected<self_type, error_type>
        {
            row_cap = std::max(row_cap, rows);
            col_cap = std::max(col_cap, cols);

            if (row_cap * col_cap == 0 || tile_rows * tile_cols == 0)
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "row & col capacities and tile dimensions must be non zero");
            }

            if (row_cap < tile_rows || col_cap < tile_cols)
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "row & col capacities must not be less then tile_rows & tile_cols "
                    "respectively");
            }

            return self_type{ rows, cols, row_cap, col_cap, tile_rows, tile_cols };
        }

        static constexpr auto construct(
            csize_type rows,
            csize_type cols,
            size_type row_cap,
            size_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols,
            csize_type node_id) noexcept -> std::expected<self_type, error_type>
        {
            row_cap = std::max(row_cap, rows);
            col_cap = std::max(col_cap, cols);

            if (row_cap * col_cap == 0 || tile_rows * tile_cols == 0)
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "row & col capacities and tile dimensions must be non zero");
            }

            if (row_cap < tile_rows || col_cap < tile_cols)
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "row & col capacities must not be less then tile_rows & tile_cols "
                    "respectively");
            }

            return self_type{ rows, cols, row_cap, col_cap, tile_rows, tile_cols, node_id };
        }

        template <tile_matrix_kind TM>
        static constexpr auto construct_like(const TM& src) noexcept -> self_type
        {
            return self_type{ src.rows(),         src.cols(),      src.capacity_row(),
                              src.capacity_col(), src.tile_rows(), src.tile_cols() };
        }

        template <matrix_kind M>
            requires(std::is_same_v<typename M::value_type, value_type>)
        static auto
        construct_from(const M& src, csize_type tile_rows, csize_type tile_cols) noexcept
            -> std::expected<self_type, error_type>
        {
            auto elm = construct(
                src.rows(),
                src.cols(),
                src.capacity_row(),
                src.capacity_col(),
                tile_rows,
                tile_cols);
            if (elm)
            {
                auto& mat = *elm;
#pragma omp parallel for num_threads(96) collapse(2)
                for (std::size_t i = 0; i < src.rows(); ++i)
                {
                    for (std::size_t j = 0; j < src.cols(); ++j) { mat[i, j] = src[i, j]; }
                }
            }
            return elm;
        }

        template <matrix_kind M>
            requires(std::is_same_v<typename M::value_type, value_type>)
        static auto construct_from(
            const M& src,
            csize_type tile_rows,
            csize_type tile_cols,
            int node_id) noexcept -> std::expected<self_type, error_type>
        {
            auto elm = construct(
                src.rows(),
                src.cols(),
                src.capacity_row(),
                src.capacity_col(),
                tile_rows,
                tile_cols,
                node_id);
            if (elm)
            {
                auto& mat = *elm;
#pragma omp parallel for num_threads(96) collapse(2)
                for (std::size_t i = 0; i < src.rows(); ++i)
                {
                    for (std::size_t j = 0; j < src.cols(); ++j) { mat[i, j] = src[i, j]; }
                }
            }
            return elm;
        }
        template <matrix_kind M>
            requires(std::is_same_v<typename M::value_type, value_type>)
        static auto construct_from(
            const M& src,
            csize_type src_tile_rows,
            csize_type src_tile_cols,
            csize_type dst_rows,
            csize_type dst_cols,
            csize_type dst_tile_rows,
            csize_type dst_tile_cols,
            int node_id) noexcept -> std::expected<self_type, error_type>
        {
            auto elm = construct(
                dst_rows,
                dst_cols,
                dst_rows,
                dst_cols,
                dst_tile_rows,
                dst_tile_cols,
                node_id);

            if (!elm) { return std::unexpected(elm.error()); }

            auto& dst = *elm;

            const std::size_t vertical_tiles = (src.rows() + src_tile_rows - 1) / src_tile_rows;

            const std::size_t horizontal_tiles = (src.cols() + src_tile_cols - 1) / src_tile_cols;

#pragma omp parallel for num_threads(96) collapse(2)
            for (std::size_t tr = 0; tr < vertical_tiles; ++tr)
            {
                for (std::size_t tc = 0; tc < horizontal_tiles; ++tc)
                {
                    auto dst_tile = dst.tile(tr, tc);

                    const std::size_t src_row_base = tr * src_tile_rows;
                    const std::size_t src_col_base = tc * src_tile_cols;

                    for (std::size_t r = 0; r < src_tile_rows && src_row_base + r < src.rows(); ++r)
                    {
                        for (std::size_t c = 0; c < src_tile_cols && src_col_base + c < src.cols();
                             ++c)
                        {
                            dst_tile[r, c] = src[src_row_base + r, src_col_base + c];
                        }
                    }
                }
            }

            return elm;
        }

        template <tile_matrix_kind TM>
            requires(std::is_same_v<typename TM::value_type, value_type>)
        static constexpr auto construct_from(const TM& src) noexcept -> self_type
        {
            auto elm = construct(src.rows(), src.cols(), src.tile_rows(), src.tile_cols()).value();
            for (auto i : std::ranges::views::iota({}, src.rows()))
            {
                for (auto j : std::ranges::views::iota({}, src.cols())) { elm[i, j] = src[i, j]; }
            }
            return elm;
        }

        template <tile_matrix_kind TMA, tile_matrix_kind TMB>
        static constexpr auto construct_for_matmul_res(const TMA& a, const TMB& b) noexcept
            -> std::expected<self_type, error_type>
        {
            const auto multiplible_tiled_matrices = [](const TMA& a, const TMB& b) noexcept -> bool
            {
                return a.cols() == b.rows() && a.tile_cols() == b.tile_rows();
            };
            if (!multiplible_tiled_matrices(a, b))
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "matrices cannot be multiplied");
            }
            return construct(a.rows(), b.cols(), a.tile_rows(), b.tile_cols());
        }

        template <tile_matrix_kind TMA, tile_matrix_kind TMB>
        static constexpr auto
        construct_for_matmul_row_major_res(const TMA& a, const TMB& b) noexcept
            -> std::expected<self_type, error_type>
        {
            const auto multiplible_tiled_matrices = [](const TMA& a, const TMB& b) -> bool
            {
                return a.cols() == b.rows() && a.tile_cols() == b.tile_rows();
            };
            if (!multiplible_tiled_matrices(a, b))
            {
                return error_type::construct(
                    errc::invalid_arguments,
                    "matrices cannot be multiplied");
            }
            return construct(a.rows(), b.cols(), a.tile_rows(), b.cols());
        }

        constexpr auto clone() const noexcept -> self_type { return *this; }

        constexpr auto rows() const noexcept -> size_type { return m_rows; }
        constexpr auto cols() const noexcept -> size_type { return m_cols; }

        constexpr auto capacity_row() const noexcept -> size_type { return m_row_cap; }
        constexpr auto capacity_col() const noexcept -> size_type { return m_col_cap; }

        constexpr auto tile_rows() const noexcept -> size_type { return m_tile_rows; }
        constexpr auto tile_cols() const noexcept -> size_type { return m_tile_cols; }
        constexpr auto node_id() const noexcept -> int { return m_node_id; }

        constexpr auto dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { rows(), cols() };
        }

        constexpr auto tile_dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { tile_rows(), tile_cols() };
        }

        constexpr auto all_dims() const noexcept
            -> std::tuple<size_type, size_type, size_type, size_type>
        {
            return { rows(), cols(), tile_rows(), tile_cols() };
        }

        constexpr auto horizontal_tiles() const noexcept -> size_type
        {
            return ceil_divide(rows(), tile_rows());
        }

        constexpr auto vertical_tiles() const noexcept -> size_type
        {
            return ceil_divide(cols(), tile_cols());
        }

        constexpr auto capacity_horizontal_tiles() const noexcept -> size_type
        {
            return capacity_row() / tile_rows();
        }

        constexpr auto capacity_vertical_tiles() const noexcept -> size_type
        {
            return capacity_col() / tile_cols();
        }

        constexpr auto data_size() const noexcept -> size_type { return rows() * cols(); }
        constexpr auto tile_area() const noexcept -> size_type { return tile_rows() * tile_cols(); }

        constexpr auto data_handle() noexcept -> value_type* { return m_data.data(); }
        constexpr auto data_handle() const noexcept -> const value_type* { return m_data.data(); }

        constexpr auto data() noexcept -> storage_type& { return m_data; }
        constexpr auto data() const noexcept -> const storage_type& { return m_data; }

        template <typename Self>
        constexpr auto view(this Self&& self) noexcept
            -> cc_wrapper_type<Self, matrix_view, ext_layout, int_layout>
        {
            return cc_wrapper_type<Self, matrix_view, ext_layout, int_layout>{ std::forward<Self>(
                self) };
        }

        template <typename Self>
        constexpr auto operator[](this Self&& self, csize_type i, csize_type j) noexcept
            -> cc_value_type<Self>&
        {
            csize_type index = self.p_flat_index(i, j);
            return std::forward<Self>(self).data_handle()[index];
        }

        template <typename Self>
        constexpr auto at(this Self&& self, csize_type i, csize_type j) noexcept
            -> std::optional<cc_wrapper_type<Self, std::reference_wrapper>>
        {
            if (i >= self.rows() || j >= self.cols()) { return {}; }
            csize_type index = self.p_flat_index(i, j);
            if (index >= self.data_size()) { return {}; }
            return std::forward<Self>(self).data_handle()[index];
        }

        template <typename Self>
        constexpr auto tile(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_tile_type<Self>
        {
            csize_type offset = self.p_tile_index(ti, tj) * self.tile_area();
            return { &std::forward<Self>(self).data_handle()[offset],
                     self.tile_rows(),
                     self.tile_cols() };
        }

        template <typename Self>
        constexpr auto tile_at(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> std::optional<cc_tile_type<Self>>
        {
            if (ti >= self.vertical_tiles() || tj >= self.horizontal_tiles()) { return {}; }
            csize_type offset = self.p_tile_index(ti, tj) * self.tile_area();
            return cc_tile_type<Self>{ &std::forward<Self>(self).data_handle()[offset],
                                       self.tile_rows(),
                                       self.tile_cols() };
        }

        template <typename Self>
        constexpr auto ith_row(this Self&& self, csize_type i) noexcept
            -> span_vector<cc_value_type<Self>>
            requires(std::is_same_v<int_layout, row_major>)
        {
            auto row = span_vector<cc_value_type<Self>>::reserve(
                self.horizontal_tiles(),
                self.tile_cols());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(i, 0);
            for (size_type tj = 0; tj < self.horizontal_tiles(); ++tj)
            {
                auto tile = std::forward<Self>(self).tile(ti, tj);
                auto trow = tile.ith_row(li);
                row.push_back(trow);
            }
            return row;
        }

        template <typename Self>
        constexpr auto jth_col(this Self&& self, csize_type j) noexcept
            -> span_vector<cc_value_type<Self>>
            requires(std::is_same_v<int_layout, col_major>)
        {
            auto col =
                span_vector<cc_value_type<Self>>::reserve(self.vertical_tiles(), self.tile_rows());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(0, j);
            for (size_type ti = 0; ti < self.vertical_tiles(); ++ti)
            {
                auto tile = std::forward<Self>(self).tile(ti, tj);
                auto tcol = tile.jth_col(lj);
                col.push_back(tcol);
            }
            return col;
        }

        template <typename Self>
        constexpr auto ith_row_at(this Self&& self, csize_type i) noexcept
            -> std::optional<span_vector<cc_value_type<Self>>>
            requires(std::is_same_v<int_layout, row_major>)
        {
            auto row = span_vector<cc_value_type<Self>>::reserve(
                self.horizontal_tiles(),
                self.tile_cols());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(i, 0);
            for (size_type tj = 0; tj < self.horizontal_tiles(); ++tj)
            {
                auto tile = std::forward<Self>(self).tile_at(ti, tj);
                if (!tile) { return {}; }
                auto trow = tile->ith_row_at(li);
                if (!trow) { return {}; }
                row.push_back(*trow);
            }
            return row;
        }

        template <typename Self>
        constexpr auto jth_col_at(this Self&& self, csize_type j) noexcept
            -> std::optional<span_vector<cc_value_type<Self>>>
            requires(std::is_same_v<int_layout, col_major>)
        {
            auto col =
                span_vector<cc_value_type<Self>>::reserve(self.vertical_tiles(), self.tile_rows());
            auto&& [ti, tj, li, lj] = self.p_global_to_tile(0, j);
            for (size_type ti = 0; ti < self.vertical_tiles(); ++ti)
            {
                auto tile = std::forward<Self>(self).tile_at(ti, tj);
                if (!tile) { return {}; }
                auto tcol = tile->jth_col_at(lj);
                if (!tcol) { return {}; }
                col.push_back(*tcol);
            }
            return col;
        }

        constexpr auto update_row_size(std::size_t rows, std::size_t tile_rows) noexcept
            -> std::expected<void, error_type>
        {
            if (rows > capacity_row())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }

            m_rows      = rows;
            m_tile_rows = tile_rows;
            return {};
        }

        constexpr auto update_column_size(std::size_t cols, std::size_t tile_cols) noexcept
            -> std::expected<void, error_type>
        {
            if (cols > capacity_col())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }

            m_cols      = cols;
            m_tile_cols = tile_cols;
            return {};
        }

        constexpr auto insert_row(std::span<const value_type> data) noexcept
            -> std::expected<void, error_type>
        {
            auto& self           = *this;
            const auto input_len = data.size();
            if (rows() == capacity_row())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }
            if (input_len > capacity_col())
            {
                return error_type::construct(
                    errc::unsupported_operation,
                    "data size must not be more than capacity of matrix row");
            }
            m_cols = std::max(m_cols, input_len);
            for (size_type j = 0; j < input_len; ++j) { self[m_rows, j] = data[j]; }
            ++m_rows;
            return {};
        }

        constexpr auto insert_col(std::span<const value_type> data) noexcept
            -> std::expected<void, error_type>
        {
            auto& self           = *this;
            const auto input_len = data.size();
            if (cols() == capacity_col())
            {
                return error_type::construct(errc::overflow, "matrix is full");
            }
            if (input_len > capacity_row())
            {
                return error_type::construct(
                    errc::unsupported_operation,
                    "data size must not be more than capacity of matrix col");
            }
            m_rows = std::max(m_rows, input_len);
            for (size_type i = 0; i < input_len; ++i) { self[i, m_cols] = data[i]; }
            ++m_cols;
            return {};
        }

        constexpr void transpose() noexcept
        {
            if (rows() == cols() && tile_rows() == tile_cols())
            {
                p_transpose_optimized();
                return;
            }
            auto& self = *this;
            auto tran  = self_type{ cols(),         rows(),      capacity_col(),
                                   capacity_row(), tile_cols(), tile_rows() };
            for (size_type i = 0; i < tran.rows(); ++i)
            {
                for (size_type j = 0; j < tran.cols(); ++j) { tran[i, j] = self[j, i]; }
            }
            self = std::move(tran);
        }
        //for fp32 path
        constexpr void transpose(
            matrix& out,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    auto input_tile  = tile(ti, tj);
                    auto output_tile = out.tile(tj, ti + merge_tile_index);
                    p_transpose(output_tile, input_tile);
                }
            }
        }

        // int8 analog of interleave_row_pair: packs each tile into the K-quad
        // VNNI layout consumed by the AVX-512 vpdpbusd kernels — quad block q
        // holds source rows 4q..4q+3 interleaved four-wise across the full
        // tile width (flat: out[4q*C + 4c + p] = in[4q + p][c]).
        constexpr auto interleave_row_quad() noexcept
            requires(sizeof(value_type) == 1)
        {
            auto& self           = *this;
            auto mat_interleaved = construct(rows(), cols(), tile_rows(), tile_cols()).value();

            for (int h = 0; h < horizontal_tiles(); h++)
            {
                for (int v = 0; v < vertical_tiles(); v++)
                {
                    auto input_tile  = tile(h, v);
                    auto output_tile = mat_interleaved.tile(h, v);
                    p_interleave_row_quad_tile(output_tile, input_tile);
                }
            }

            std::span src(mat_interleaved.data_handle(), mat_interleaved.data_size());
            std::ranges::copy(src, data_handle());
        }

        constexpr auto interleave_row_pair() noexcept
        {
            auto& self = *this;

            auto mat_interleaved = construct(rows(), cols(), tile_rows(), tile_cols()).value();

            for (int h = 0; h < horizontal_tiles(); h++)
            {
                for (int v = 0; v < vertical_tiles(); v++)
                {

                    auto input_tile  = tile(h, v);
                    auto output_tile = mat_interleaved.tile(h, v);
                    p_interleave_row_pair_tile(output_tile, input_tile);
                }
            }

            std::span src(mat_interleaved.data_handle(), mat_interleaved.data_size());
            std::ranges::copy(src, data_handle());
        }

        constexpr void interleave_row_pair(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            interleave_row_pair(out, 0, merge_tile_index, tiles_to_copy);
        }

        constexpr void interleave_row_pair(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    auto input_tile  = tile(ti + src_tile_index, tj);
                    auto output_tile = out.tile(ti + merge_tile_index, tj);
                    p_interleave_row_pair_tile(output_tile, input_tile);
                }
            }
        }

        // Column-window variant: interleave only source column tile
        // src_col_tile into dst column tile dst_col_tile (one KV head of a
        // V_out part landing in a cache part that holds fewer heads).
        constexpr void interleave_row_pair(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy,
            std::size_t src_col_tile,
            std::size_t dst_col_tile) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                auto input_tile  = tile(ti + src_tile_index, src_col_tile);
                auto output_tile = out.tile(ti + merge_tile_index, dst_col_tile);
                p_interleave_row_pair_tile(output_tile, input_tile);
            }
        }

        void transpose_and_interleave_row_pair(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            transpose_and_interleave_row_pair(out, 0, merge_tile_index, tiles_to_copy);
        }

        constexpr void transpose_and_interleave_row_pair(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            auto mat_interleaved =
                construct(out.rows(), out.cols(), out.tile_rows(), out.tile_cols()).value();
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    auto input_tile  = tile(ti + src_tile_index, tj);
                    auto output_tile = out.tile(tj, ti + merge_tile_index);
                    p_transpose(output_tile, input_tile);

                    auto tile_interleaved = mat_interleaved.tile(tj, ti + merge_tile_index);
                    p_interleave_row_pair_tile(tile_interleaved, output_tile);
                    std::span src(tile_interleaved.data_handle(), tile_interleaved.data_size());
                    std::ranges::copy(src, output_tile.data_handle());
                }
            }
        }

        // Column-window variant: transpose only source column tile src_col_tile
        // into dst row tile dst_row_tile (one KV head of a K_out part landing
        // in a cache part that holds fewer heads). A single-tile scratch takes
        // the transposed data so the interleave writes the dst tile once.
        constexpr void transpose_and_interleave_row_pair(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy,
            std::size_t src_col_tile,
            std::size_t dst_row_tile) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            auto scratch =
                construct(out.tile_rows(), out.tile_cols(), out.tile_rows(), out.tile_cols())
                    .value();
            auto scratch_tile = scratch.tile(0, 0);
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                auto input_tile  = tile(ti + src_tile_index, src_col_tile);
                auto output_tile = out.tile(dst_row_tile, ti + merge_tile_index);
                p_transpose(scratch_tile, input_tile);
                p_interleave_row_pair_tile(output_tile, scratch_tile);
            }
        }

        // -----------------------------------------------------------------
        //  Plain tile copies — the interleave-free counterparts of the
        //  *_interleave_row_pair family above.
        //
        //  The interleaved layouts exist to feed AMX tiles and the AVX-512
        //  dpbf16 kernels. Backends that consume B row-major (SVE2, and any
        //  x86 without AMX-BF16 or AVX512-BF16) still need the *copy* those
        //  functions perform, just without the reordering — kernel::pack_b
        //  is the only thing that moves K_out/V_out into the KV cache, so a
        //  backend with no branch there gets an empty cache rather than a
        //  differently-shaped one.
        // -----------------------------------------------------------------
        constexpr void copy_tiles(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            copy_tiles(out, 0, merge_tile_index, tiles_to_copy);
        }

        constexpr void copy_tiles(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    auto input_tile  = tile(ti + src_tile_index, tj);
                    auto output_tile = out.tile(ti + merge_tile_index, tj);
                    p_copy_tile(output_tile, input_tile);
                }
            }
        }

        /// Column-window variant: copy only source column tile src_col_tile into
        /// dst column tile dst_col_tile.
        constexpr void copy_tiles(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy,
            std::size_t src_col_tile,
            std::size_t dst_col_tile) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                auto input_tile  = tile(ti + src_tile_index, src_col_tile);
                auto output_tile = out.tile(ti + merge_tile_index, dst_col_tile);
                p_copy_tile(output_tile, input_tile);
            }
        }

        constexpr void transpose_copy_tiles(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            transpose_copy_tiles(out, 0, merge_tile_index, tiles_to_copy);
        }

        constexpr void transpose_copy_tiles(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                for (auto tj : stdrv::iota(size_type{}, vertical_tiles()))
                {
                    // Note the swapped destination indices: transposing a tile
                    // grid moves tile (ti, tj) to (tj, ti), matching what
                    // transpose_and_interleave_row_pair does.
                    auto input_tile  = tile(ti + src_tile_index, tj);
                    auto output_tile = out.tile(tj, ti + merge_tile_index);
                    p_transpose(output_tile, input_tile);
                }
            }
        }

        /// Column-window variant: transpose only source column tile src_col_tile
        /// into dst row tile dst_row_tile.
        constexpr void transpose_copy_tiles(
            matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>& out,
            std::size_t src_tile_index,
            std::size_t merge_tile_index,
            std::size_t tiles_to_copy,
            std::size_t src_col_tile,
            std::size_t dst_row_tile) noexcept
            requires(sizeof(value_type) <= 4)
        {
            namespace stdrv = std::ranges::views;
            for (auto ti : stdrv::iota(size_type{}, tiles_to_copy))
            {
                auto input_tile  = tile(ti + src_tile_index, src_col_tile);
                auto output_tile = out.tile(dst_row_tile, ti + merge_tile_index);
                p_transpose(output_tile, input_tile);
            }
        }

    private:
        constexpr auto p_global_to_tile(csize_type i, csize_type j) const noexcept
            -> std::tuple<size_type, size_type, size_type, size_type>
        {
            csize_type tr = tile_rows();
            csize_type tc = tile_cols();
            csize_type ti = i / tr;
            csize_type tj = j / tc;
            csize_type li = i % tr;
            csize_type lj = j % tc;
            return { ti, tj, li, lj };
        }

        constexpr auto p_tile_index(csize_type ti, csize_type tj) const noexcept -> size_type
        {
            if constexpr (std::is_same_v<ext_layout, row_major>)
            {
                return (ti * capacity_vertical_tiles()) + tj;
            }
            else { return (tj * capacity_horizontal_tiles()) + ti; }
        }

        constexpr auto p_index_wrt_tile(csize_type li, csize_type lj) const noexcept -> size_type
        {
            if constexpr (std::is_same_v<int_layout, row_major>) { return (li * tile_cols()) + lj; }
            else { return (lj * tile_rows()) + li; }
        }

        constexpr auto p_flat_index(csize_type i, csize_type j) const noexcept -> size_type
        {
            const auto [ti, tj, li, lj] = p_global_to_tile(i, j);
            const auto tile_index       = p_tile_index(ti, tj);
            const auto offset           = tile_index * tile_area();
            const auto index            = offset + p_index_wrt_tile(li, lj);
            return index;
        }

        constexpr void p_transpose_optimized() noexcept
        {
            auto& self = *this;
            for (size_type i = 0; i < rows(); ++i)
            {
                for (size_type j = i + 1; j < cols(); ++j)
                {
                    std::ranges::swap(self[i, j], self[j, i]);
                }
            }
            std::ranges::swap(m_row_cap, m_col_cap);
        }

        // Quad (int8/VNNI) analog of p_interleave_row_pair_tile. The 2D form
        // of the flat mapping out[4q*C + 4c + p] = in[4q + p][c]:
        // out[4q + s][4j + p] = in[4q + p][j + s*C/4].
        constexpr auto p_interleave_row_quad_tile(
            basic::matrix_view<value_type, row_major>& output_tile,
            basic::matrix_view<value_type, row_major>& input_tile)
            requires(sizeof(value_type) == 1)
        {
            const std::size_t rows         = input_tile.rows();
            const std::size_t cols         = input_tile.cols();
            const std::size_t quarter_cols = cols / 4;

            for (std::size_t i = 0; i + 3 < rows; i += 4)
            {
                for (std::size_t s = 0; s < 4; ++s)
                {
                    for (std::size_t j = 0; j < quarter_cols; ++j)
                    {
                        for (std::size_t p = 0; p < 4; ++p)
                        {
                            output_tile[i + s, (4 * j) + p] =
                                input_tile[i + p, j + (s * quarter_cols)];
                        }
                    }
                }
            }
        }

        constexpr auto p_interleave_row_pair_tile(
            basic::matrix_view<__bf16, row_major>& output_tile,
            basic::matrix_view<__bf16, row_major>& input_tile)
        {
            std::size_t rows      = input_tile.rows();
            std::size_t cols      = input_tile.cols();
            std::size_t half_cols = cols / 2;

            for (int i = 0; i < rows; i += 2)
            {
                for (int j = 0; j < half_cols; j++)
                {
                    output_tile[i, (j * 2) + 0] = input_tile[i, j];

                    output_tile[i, (j * 2) + 1] = input_tile[i + 1, j];

                    output_tile[i + 1, (j * 2) + 0] = input_tile[i, j + half_cols];

                    output_tile[i + 1, (j * 2) + 1] = input_tile[i + 1, j + half_cols];
                }
            }
        }

        /// Element-wise tile copy. Uses the 2D subscript rather than a flat span
        /// copy so differing row capacities between src and dst are handled.
        constexpr auto p_copy_tile(
            basic::matrix_view<__bf16, row_major>& output_tile,
            basic::matrix_view<__bf16, row_major>& input_tile)
        {
            const std::size_t rows = input_tile.rows();
            const std::size_t cols = input_tile.cols();

            for (size_type i = 0; i < rows; ++i)
            {
                for (size_type j = 0; j < cols; ++j) { output_tile[i, j] = input_tile[i, j]; }
            }
        }

        constexpr auto p_transpose(
            basic::matrix_view<__bf16, row_major>& output_tile,
            basic::matrix_view<__bf16, row_major>& input_tile)
        {
            std::size_t rows = input_tile.rows();
            std::size_t cols = input_tile.cols();

            for (size_type i = 0; i < rows; ++i)
            {
                for (size_type j = 0; j < cols; ++j) { output_tile[j, i] = input_tile[i, j]; }
            }
        }

        constexpr matrix(
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_rows(rows),
              m_cols(cols),
              m_row_cap(ceil_divide(row_cap, tile_rows) * tile_rows),
              m_col_cap(ceil_divide(col_cap, tile_cols) * tile_cols),
              m_tile_rows(tile_rows),
              m_tile_cols(tile_cols),
              m_data(m_row_cap * m_col_cap)
        {
        }

        constexpr matrix(
            csize_type rows,
            csize_type cols,
            csize_type row_cap,
            csize_type col_cap,
            csize_type tile_rows,
            csize_type tile_cols,
            csize_type node_id) noexcept
            requires(std::constructible_from<Allocator, size_type>)
            : m_rows(rows),
              m_cols(cols),
              m_row_cap(ceil_divide(row_cap, tile_rows) * tile_rows),
              m_col_cap(ceil_divide(col_cap, tile_cols) * tile_cols),
              m_tile_rows(tile_rows),
              m_tile_cols(tile_cols),
              m_node_id(node_id),
              m_data(Allocator(node_id))
        {
            m_data.resize(m_row_cap * m_col_cap);
        }

        constexpr matrix(const matrix&) noexcept                    = default;
        constexpr auto operator=(const matrix&) noexcept -> matrix& = default;

    public:
        constexpr matrix(matrix&&) noexcept                    = default;
        constexpr auto operator=(matrix&&) noexcept -> matrix& = default;
        constexpr ~matrix() noexcept                           = default;

    private:
        size_type m_rows{};
        size_type m_cols{};
        size_type m_row_cap{};
        size_type m_col_cap{};
        size_type m_tile_rows{};
        size_type m_tile_cols{};
        int m_node_id = -1;

        storage_type m_data;
    };

    using row_row_major_numa_bf16 =
        matrix<__bf16, row_major, row_major, std::vector, numa_allocator<__bf16>>;
    using row_row_major_numa_fp32 =
        matrix<float, row_major, row_major, std::vector, numa_allocator<float>>;
    using row_row_major_numa_int8 =
        matrix<int8_t, row_major, row_major, std::vector, numa_allocator<int8_t>>;
    using col_row_major_numa_int8 =
        matrix<int8_t, col_major, row_major, std::vector, numa_allocator<int8_t>>;
    using row_row_major_numa_int32 =
        matrix<int32_t, row_major, row_major, std::vector, numa_allocator<int32_t>>;
} // namespace tiled

#include "matrix_view.hpp"
