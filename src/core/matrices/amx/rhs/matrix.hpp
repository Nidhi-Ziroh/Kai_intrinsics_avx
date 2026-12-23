#pragma once

#include "../../../error/error.hpp"
#include "../../matrix_details.hpp"
#include "../hardware/tile_view.hpp"

#include <cstddef>
#include <expected>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace amx::rhs {
    template <typename T, basic_layout E, basic_layout I>
    class matrix_view;

    template <typename T, basic_layout E, basic_layout I>
    class matrix
    {
    public:
        using value_type     = T;
        using layout_level_1 = E;
        using layout_level_2 = I;
        using size_type      = std::size_t;
        using csize_type     = const size_type;
        using self_type      = matrix<value_type, layout_level_1, layout_level_2>;

    private:
        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

        template <typename Self, template <typename...> class Wrapper, typename... Args>
        using cc_wrapper_type = Wrapper<cc_value_type<Self>, Args...>;

    public:
        static auto construct(
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols) noexcept -> std::expected<self_type, status::error>
        {
            if (rows * cols == 0 || tile_rows * tile_cols == 0)
            {
                return status::error::construct(
                    status::error_code::unexpected_zero,
                    "dimensions cannot be zero");
            }

            if (rows % tile_rows != 0 || cols % tile_cols != 0 ||
                tile_rows % amx::hardware::dimensions<value_type>::ROWS != 0 ||
                tile_cols % amx::hardware::dimensions<value_type>::COLS != 0)
            {
                return status::error::construct(
                    status::error_code::unsupported_operation,
                    "matrix must be perfectly tilable");
            }

            return self_type{ rows, cols, tile_rows, tile_cols };
        }

        template <tile_matrix_kind TM>
        static auto construct_like(const TM& src) noexcept -> self_type
        {
            return self_type{ src.rows(), src.cols(), src.tile_rows(), src.tile_cols() };
        }

        auto clone() const noexcept -> self_type { return *this; }

        auto rows() const noexcept -> size_type { return m_rows; }
        auto cols() const noexcept -> size_type { return m_cols; }

        auto tile_rows() const noexcept -> size_type { return m_tile_rows; }
        auto tile_cols() const noexcept -> size_type { return m_tile_cols; }

        auto dims() const noexcept -> std::pair<size_type, size_type> { return { rows(), cols() }; }

        auto tile_dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { tile_rows(), tile_cols() };
        }

        auto all_dims() const noexcept -> std::tuple<size_type, size_type, size_type, size_type>
        {
            return { rows(), cols(), tile_rows(), tile_cols() };
        }

        auto vertical_tiles() const noexcept -> size_type { return rows() / tile_rows(); }
        auto horizontal_tiles() const noexcept -> size_type { return cols() / tile_cols(); }

        auto data_size() const noexcept -> size_type { return m_data.size(); }

        auto tile_area() const noexcept -> size_type { return tile_rows() * tile_cols(); }

        auto total_tiles() const noexcept -> size_type
        {
            return horizontal_tiles() * vertical_tiles();
        }

        auto data_handle() noexcept -> value_type* { return m_data.data(); }
        auto data_handle() const noexcept -> const value_type* { return m_data.data(); }

        auto data() noexcept -> std::vector<value_type>& { return m_data; }
        auto data() const noexcept -> const std::vector<value_type>& { return m_data; }

        template <typename Self>
        auto view(this Self&& self) noexcept
            -> cc_wrapper_type<Self, matrix_view, layout_level_1, layout_level_2>
        {
            return cc_wrapper_type<Self, matrix_view, layout_level_1, layout_level_2>{
                std::forward<Self>(self)
            };
        }

    private:
        matrix(
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_rows(rows),
              m_cols(cols),
              m_tile_rows(tile_rows),
              m_tile_cols(tile_cols),
              m_data(rows * cols)
        {
        }

        matrix(const matrix&) noexcept                    = default;
        auto operator=(const matrix&) noexcept -> matrix& = default;

    public:
        ~matrix() noexcept                           = default;
        matrix(matrix&&) noexcept                    = default;
        auto operator=(matrix&&) noexcept -> matrix& = default;

    private:
        size_type m_rows{};
        size_type m_cols{};
        size_type m_tile_rows{};
        size_type m_tile_cols{};

        std::vector<value_type> m_data;
    };

} // namespace amx::rhs

#include "matrix_view.hpp"