#pragma once

#include "../../matrix_details.hpp"
#include "../../tiled/matrix.hpp"
#include "../hardware/tile_view.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace amx::res {
    template <typename T, basic_layout LL1, basic_layout LL2>
    class matrix_view
    {
    public:
        using value_type     = T;
        using layout_level_1 = LL1;
        using layout_level_2 = LL2;
        using layout_level_3 = row_major;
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
        using cc_tile_type =
            cc_wrapper_type<Self, tiled::matrix_view, layout_level_2, layout_level_3>;

    public:
        constexpr matrix_view(
            tiled::matrix_view<value_type, layout_level_1, layout_level_2> view) noexcept
            : m_view(view)
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr matrix_view(const matrix_view<U, layout_level_1, layout_level_2>& src) noexcept
            : m_view{ src.data_handle(), src.rows(), src.cols(), src.tile_rows(), src.tile_cols() }
        {
        }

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

        constexpr auto data_handle() noexcept -> value_type* { return m_view.data_handle(); }
        constexpr auto data_handle() const noexcept -> const value_type*
        {
            return m_view.data_handle();
        }

        constexpr auto data() noexcept -> std::span<value_type>
        {
            return { data_handle(), rows() * cols() };
        }

        constexpr auto data() const noexcept -> std::span<const value_type>
        {
            return { data_handle(), rows() * cols() };
        }

        template <typename Self>
        constexpr auto tile(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> cc_tile_type<Self>
        {
            auto til = std::forward<Self>(self).m_view.tile(ti, tj);
            return cc_tile_type<Self>{ til.data_handle(),
                                       til.rows(),
                                       til.cols(),
                                       subtile_rows,
                                       subtile_cols };
        }

        template <typename Self>
        constexpr auto tile_at(this Self&& self, csize_type ti, csize_type tj) noexcept
            -> std::optional<cc_tile_type<Self>>
        {
            auto til = std::forward<Self>(self).m_view.tile_at(ti, tj);
            if (!til) { return {}; }
            return cc_tile_type<Self>{ til->data_handle(),
                                       til->rows(),
                                       til->cols(),
                                       subtile_rows,
                                       subtile_cols };
        }

        static constexpr size_type subtile_rows = amx::hardware::dimensions<value_type>::ROWS;
        static constexpr size_type subtile_cols = amx::hardware::dimensions<value_type>::ROWS;

    private:
        tiled::matrix_view<value_type, layout_level_1, layout_level_2> m_view;
    };
} // namespace amx::res