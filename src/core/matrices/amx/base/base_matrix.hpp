#pragma once

#include "../../../error/error.hpp"
#include "../../matrix_details.hpp"
#include "../hardware/tile_view.hpp"

#include <cstddef>
#include <expected>
#include <type_traits>
#include <vector>

namespace amx {
    template <typename T, basic_layout E, basic_layout I>
    class base_matrix
    {
    public:
        using value_type     = T;
        using layout_level_1 = E;
        using layout_level_2 = I;
        using size_type      = std::size_t;
        using csize_type     = const size_type;

    private:
        using self_type = base_matrix<value_type, layout_level_1, layout_level_2>;

        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

        template <typename Self, template <typename...> class Wrapper, typename... Args>
        using cc_wrapper_type = Wrapper<cc_value_type<Self>, Args...>;

        base_matrix(const base_matrix&) noexcept                    = default;
        auto operator=(const base_matrix&) noexcept -> base_matrix& = default;

    public:
        ~base_matrix() noexcept                                = default;
        base_matrix(base_matrix&&) noexcept                    = default;
        auto operator=(base_matrix&&) noexcept -> base_matrix& = default;

    protected:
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

    private:
        base_matrix(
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

        size_type m_rows{};
        size_type m_cols{};
        size_type m_tile_rows{};
        size_type m_tile_cols{};

        std::vector<value_type> m_data;
    };
} // namespace amx