#pragma once

/**
 * @note Header includes features intended for internal usage only.
 *
 */

#include <cstddef>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

namespace amx::hardware {
    template <typename T>
    struct dimensions
    {
        static constexpr std::size_t ROWS          = 16;
        static constexpr std::size_t BYTES_PER_ROW = 64;
        static constexpr std::size_t COLS          = BYTES_PER_ROW / sizeof(T);
        static constexpr std::size_t TILE_ROWS     = 2;
        static constexpr std::size_t TILE_COLS     = COLS;
        static constexpr auto dims() noexcept -> std::pair<std::size_t, std::size_t>
        {
            return { ROWS, COLS };
        }
    };

    template <typename T>
    class tile_view
    {
    public:
        using value_type = T;
        using size_type  = std::size_t;
        using csize_type = const size_type;

    private:
        template <typename Self>
        using cc_value_type = //
            std::conditional_t<
                std::is_const_v<std::remove_reference_t<Self>>,
                const value_type,
                value_type>;

    public:
        constexpr tile_view(value_type* data_ptr) noexcept
            : m_data_ptr(data_ptr)
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr tile_view(const tile_view<U>& src) noexcept
            : m_data_ptr(src.data_handle())
        {
        }

        constexpr auto rows() const noexcept -> size_type { return dimensions<value_type>::ROWS; }
        constexpr auto cols() const noexcept -> size_type { return dimensions<value_type>::COLS; }

        constexpr auto dims() const noexcept -> std::pair<size_type, size_type>
        {
            return { rows(), cols() };
        }

        constexpr auto tile_rows() const noexcept -> size_type
        {
            return dimensions<value_type>::TILE_ROWS;
        }

        constexpr auto tile_cols() const noexcept -> size_type
        {
            return dimensions<value_type>::TILE_COLS;
        }

        constexpr auto vertical_tiles() const noexcept -> size_type { return rows() / tile_rows(); }
        constexpr auto horizontal_tiles() const noexcept -> size_type
        {
            return cols() / tile_cols();
        }

        constexpr auto data_size() const noexcept -> size_type { return rows() * cols(); }
        constexpr auto tile_area() const noexcept -> size_type { return tile_rows() * tile_cols(); }

        template <typename Self>
        auto operator[](this Self&& self, csize_type i, csize_type j) noexcept
            -> cc_value_type<Self>&
        {
            return std::forward<Self>(self).m_data_ptr[self.p_offset(i, j)];
        }

        template <typename Self>
        auto at(this Self&& self, csize_type i, csize_type j) noexcept
            -> std::optional<std::reference_wrapper<cc_value_type<Self>>>
        {
            if (i >= self.rows() || j >= self.cols()) [[unlikely]] { return {}; }
            return std::forward<Self>(self)[i, j];
        }

    private:
        constexpr auto p_offset(csize_type i, csize_type j) const noexcept -> size_type
        {
            csize_type block_row   = i / tile_rows();
            csize_type local_row   = i % tile_rows();
            csize_type block_start = p_block_index(block_row);
            csize_type offset      = block_start + (j * tile_rows()) + local_row;
            return offset;
        }

        constexpr auto p_block_index(csize_type block_number) const noexcept -> size_type
        {
            return block_number * tile_area();
        }

        value_type* m_data_ptr;
    };
} // namespace amx::hardware