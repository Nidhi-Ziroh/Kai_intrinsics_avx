#pragma once

/**
 * @note Header includes features intended for internal usage only.
 *
 */

#include "../../basic/matrix_view.hpp"
#include "../../matrix_details.hpp"
#include "../../tiled/matrix_view.hpp"
#include "../hardware/tile_view.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace amx {
    template <typename T, basic_layout LL2, basic_layout LL3>
    class base_tile
    {
    public:
        using value_type     = T;
        using layout_level_2 = LL2;
        using layout_level_3 = LL3;
        using tile_type      = amx::hardware::tile_view<value_type>;
        using size_type      = std::size_t;
        using csize_type     = const size_type;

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
        using cc_tile_type = cc_wrapper_type<Self, amx::hardware::tile_view>;

    public:
        constexpr auto rows() const noexcept -> size_type { return m_view.rows(); }
        constexpr auto cols() const noexcept -> size_type { return m_view.cols(); }

        constexpr auto tile_rows() const noexcept -> size_type { return m_view.tile_rows(); }
        constexpr auto tile_cols() const noexcept -> size_type { return m_view.tile_cols(); }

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

        constexpr auto vertical_tiles() const noexcept -> size_type
        {
            return m_view.vertical_tiles();
        }

        constexpr auto horizontal_tiles() const noexcept -> size_type
        {
            return m_view.horizontal_tiles();
        }

        constexpr auto data_size() const noexcept -> size_type { return m_view.data_size(); }

        constexpr auto data_handle() noexcept -> value_type* { return m_view.data_handle(); }
        constexpr auto data_handle() const noexcept -> const value_type*
        {
            return m_view.data_handle();
        }

        constexpr auto data() noexcept -> std::span<value_type> { return m_view.data(); }
        constexpr auto data() const noexcept -> std::span<const value_type>
        {
            return m_view.data();
        }

        template <typename Self>
        constexpr auto operator[](this Self&& self, csize_type i, csize_type j) noexcept
            -> cc_value_type<Self>&
        {
            return std::forward<Self>(self).m_view[i, j];
        }

        template <typename Self>
        constexpr auto at(this Self&& self, csize_type i, csize_type j) noexcept
            -> std::optional<cc_wrapper_type<Self, std::reference_wrapper>>
        {
            return std::forward<Self>(self).m_view.at(i, j);
        }

        template <typename Self>
        constexpr auto tile(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_tile_type<Self>
        {
            return cc_tile_type<Self>{ std::forward<Self>(self).m_view.tile(ti, tj).data_handle() };
        }

        template <typename Self>
        constexpr auto tile_at(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> std::optional<cc_tile_type<Self>>
        {
            auto tile = std::forward<Self>(self).m_view.tile_at(ti, tj);
            if (!tile) { return {}; }
            return cc_tile_type<Self>{ tile->data_handle() };
        }

        template <typename Self>
        constexpr auto tile_as_basic(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_wrapper_type<Self, basic::matrix_view, row_major>
        {
            auto tile = std::forward<Self>(self).m_view.tile(ti, tj);
            return { tile.data_handle(), self.tile_rows(), self.tile_cols() };
        }

    protected:
        constexpr base_tile(
            value_type* data_ptr,
            csize_type rows,
            csize_type cols,
            csize_type tile_rows,
            csize_type tile_cols) noexcept
            : m_view{ data_ptr, rows, cols, tile_rows, tile_cols }
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr base_tile(const base_tile<T, LL2, LL3>& src) noexcept
            : m_view{ src.data_handle(), src.rows(), src.cols(), src.tile_rows(), src.tile_cols() }
        {
        }

        tiled::matrix_view<value_type, layout_level_2, layout_level_3> m_view;
    };
} // namespace amx