#pragma once

#include "../../matrix_details.hpp"
#include "../base/base_tile_view.hpp"
#include "../hardware/tile_view.hpp"

#include <type_traits>

namespace amx::lhs {
    template <typename T, basic_layout E, basic_layout I>
    class tile_view //
        : public amx::base_tile<T, E, I>
    {
    public:
        using value_type     = T;
        using layout_level_2 = E;
        using layout_level_3 = I;

        using base_type =
            amx::base_tile<value_type, layout_level_2, layout_level_3>;

        using typename base_type::csize_type;

        constexpr tile_view(value_type* data_ptr, csize_type rows, csize_type cols) noexcept
            : base_type{ data_ptr,
                         rows,
                         cols,
                         amx::hardware::dimensions<value_type>::ROWS,
                         amx::hardware::dimensions<value_type>::COLS }
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr tile_view(const tile_view<U, E, I>& src) noexcept
            : base_type{ src.data_handle(),
                         src.rows(),
                         src.cols(),
                         amx::hardware::dimensions<value_type>::ROWS,
                         amx::hardware::dimensions<value_type>::COLS }
        {
        }
    };
}