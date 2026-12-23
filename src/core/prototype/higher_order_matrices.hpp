#pragma once

// #warning "header contains exprimental features"

#include "../matrices/matrix_details.hpp"
#include "../matrices/matrix_utils.hpp"
#include "../matrices/tiled/matrix_view.hpp"

#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * @brief implementation of a level 3 matrix_view which can be generalized to any order
 *
 * @tparam T
 */
template <typename T>
class level3_matrix_view
{
public:
    using value_type     = T;
    using size_type      = std::size_t;
    using csize_type     = const size_type;
    using layout_level_1 = row_major;
    using layout_level_2 = row_major;
    using layout_level_3 = row_major;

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
    level3_matrix_view(
        value_type* data_ptr,
        csize_type rows,
        csize_type cols,
        csize_type tile_rows,
        csize_type tile_cols,
        csize_type l3_rows,
        csize_type l3_cols) noexcept
        : m_data_view{ data_ptr, rows, cols, tile_rows, tile_cols },
          m_l3_rows(l3_rows),
          m_l3_cols(l3_cols)
    {
    }

    auto rows() const noexcept -> size_type { return m_data_view.rows(); }
    auto cols() const noexcept -> size_type { return m_data_view.cols(); }
    auto tile_rows() const noexcept -> size_type { return m_data_view.tile_rows(); }
    auto tile_cols() const noexcept -> size_type { return m_data_view.tile_cols(); }

    auto vertical_tiles() const noexcept -> size_type { return m_data_view.vertical_tiles(); }
    auto horizontal_tiles() const noexcept -> size_type { return m_data_view.horizontal_tiles(); }

    auto data() noexcept -> std::span<value_type> { return m_data_view.data(); }
    auto data() const noexcept -> std::span<const value_type> { return m_data_view.data(); }

    auto data_handle() noexcept -> value_type* { return m_data_view.data_handle(); }
    auto data_handle() const noexcept -> const value_type* { return m_data_view.data_handle(); }

    auto tile(csize_type ti, csize_type tj) noexcept
        -> tiled::matrix_view<value_type, layout_level_2, layout_level_3>
    {
        auto til = m_data_view.tile(ti, tj);
        return { til.data_handle(), til.rows(), til.cols(), m_l3_rows, m_l3_cols };
    }

    auto tile(csize_type ti, csize_type tj) const noexcept
        -> tiled::matrix_view<const value_type, layout_level_2, layout_level_3>
    {
        auto til = m_data_view.tile(ti, tj);
        return { til.data_handle(), til.rows(), til.cols(), m_l3_rows, m_l3_cols };
    }

    auto tile_as_self_type(
        csize_type ti,
        csize_type tj,
        csize_type inner_tile_rows,
        csize_type inner_tile_cols) noexcept -> level3_matrix_view<value_type>
    {
        auto til = tile(ti, tj);
        return { til.data_handle(), til.rows(),      til.cols(),     til.tile_rows(),
                 til.tile_cols(),   inner_tile_rows, inner_tile_cols };
    }

    auto tile_as_self_type(
        csize_type ti,
        csize_type tj,
        csize_type inner_tile_rows,
        csize_type inner_tile_cols) const noexcept -> level3_matrix_view<const value_type>
    {
        auto til = tile(ti, tj);
        return { til.data_handle(), til.rows(),      til.cols(),     til.tile_rows(),
                 til.tile_cols(),   inner_tile_rows, inner_tile_cols };
    }

    template <typename Self>
    auto operator[](this Self&& self, csize_type i, csize_type j) noexcept -> cc_value_type<Self>&
    {
        const auto&& [ti, tj, li, lj] = self.p_transformed_coordinates(i, j);
        tiled::matrix_view tile       = std::forward<Self>(self).tile(ti, tj);
        return tile[li, lj];
    }

private:
    auto p_transformed_coordinates(csize_type i, csize_type j) const noexcept
        -> std::tuple<size_type, size_type, size_type, size_type>
    {
        csize_type ti = i / tile_rows();
        csize_type tj = j / tile_cols();
        csize_type li = i % tile_rows();
        csize_type lj = j % tile_cols();
        return { ti, tj, li, lj };
    }

private:
    tiled::matrix_view<value_type, layout_level_1, layout_level_2> m_data_view;
    size_type m_l3_rows;
    size_type m_l3_cols;
};

/**
 * @brief implementation of a level 4 matrix_view
 * 
 * @tparam T 
 */
template <typename T>
class level4_matrix_view
{
public:
    using value_type     = T;
    using size_type      = std::size_t;
    using csize_type     = const size_type;
    using layout_level_1 = row_major;
    using layout_level_2 = row_major;
    using layout_level_3 = row_major;
    using layout_level_4 = row_major;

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
    level4_matrix_view(
        value_type* data_ptr,
        csize_type l1_rows,
        csize_type l1_cols,
        csize_type l2_rows,
        csize_type l2_cols,
        csize_type l3_rows,
        csize_type l3_cols,
        csize_type l4_rows,
        csize_type l4_cols) noexcept
        : m_data_view(data_ptr, l1_rows, l1_cols, l2_rows, l2_cols, l3_rows, l3_cols),
          m_inner_tile_rows(l4_rows),
          m_inner_tile_cols(l4_cols)
    {
    }

    auto rows() const noexcept -> size_type { return m_data_view.rows(); }
    auto cols() const noexcept -> size_type { return m_data_view.cols(); }
    auto tile_rows() const noexcept -> size_type { return m_data_view.tile_rows(); }
    auto tile_cols() const noexcept -> size_type { return m_data_view.tile_cols(); }

    auto vertical_tiles() const noexcept -> size_type { return m_data_view.vertical_tiles(); }
    auto horizontal_tiles() const noexcept -> size_type { return m_data_view.horizontal_tiles(); }

    auto data() noexcept -> std::span<value_type> { return m_data_view.data(); }
    auto data() const noexcept -> std::span<const value_type> { return m_data_view.data(); }

    auto data_handle() noexcept -> value_type* { return m_data_view.data_handle(); }
    auto data_handle() const noexcept -> const value_type* { return m_data_view.data_handle(); }

    auto tile(csize_type ti, csize_type tj) noexcept -> level3_matrix_view<value_type>
    {
        auto til = m_data_view.tile_as_self_type(ti, tj, m_inner_tile_rows, m_inner_tile_cols);
        return til;
    }

    auto tile(csize_type ti, csize_type tj) const noexcept -> level3_matrix_view<const value_type>
    {
        auto til = m_data_view.tile_as_self_type(ti, tj, m_inner_tile_rows, m_inner_tile_cols);
        return til;
    }

    auto operator[](csize_type i, csize_type j) noexcept -> value_type&
    {
        const auto&& [ti, tj, li, lj] = p_transformed_coordinates(i, j);
        auto til                      = tile(ti, tj);
        return til[li, lj];
    }

    auto operator[](csize_type i, csize_type j) const noexcept -> const value_type&
    {
        const auto&& [ti, tj, li, lj] = p_transformed_coordinates(i, j);
        auto til                      = tile(ti, tj);
        return til[li, lj];
    }

private:
    auto p_transformed_coordinates(csize_type i, csize_type j) const noexcept
        -> std::tuple<size_type, size_type, size_type, size_type>
    {
        csize_type ti = i / tile_rows();
        csize_type tj = j / tile_cols();
        csize_type li = i % tile_rows();
        csize_type lj = j % tile_cols();
        return { ti, tj, li, lj };
    }

    level3_matrix_view<value_type> m_data_view;
    size_type m_inner_tile_rows;
    size_type m_inner_tile_cols;
};

inline void test_level3_matrix() noexcept
{
    using value_type = std::int16_t;
    namespace stdrv  = std::ranges::views;
    std::vector<value_type> data(64);
    auto mat = level3_matrix_view(data.data(), 8, 8, 4, 4, 2, 2);
    value_type val{};
    for (auto i : stdrv::iota(std::size_t{}, mat.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, mat.cols())) { mat[i, j] = ++val; }
    }

    print_matrix(mat);
    print_array(data);
}

inline void test_level4_matrix() noexcept
{
    using value_type = std::int16_t;
    namespace stdrv  = std::ranges::views;

    static constexpr std::size_t l1_rows = 16;
    static constexpr std::size_t l1_cols = 16;
    static constexpr std::size_t l2_rows = 8;
    static constexpr std::size_t l2_cols = 8;
    static constexpr std::size_t l3_rows = 4;
    static constexpr std::size_t l3_cols = 4;
    static constexpr std::size_t l4_rows = 2;
    static constexpr std::size_t l4_cols = 2;

    std::vector<value_type> data(l1_rows * l1_cols);
    auto mat = level4_matrix_view(
        data.data(),
        l1_rows,
        l1_cols,
        l2_rows,
        l2_cols,
        l3_rows,
        l3_cols,
        l4_rows,
        l4_cols);

    value_type val{};
    for (auto i : stdrv::iota(std::size_t{}, mat.rows()))
    {
        for (auto j : stdrv::iota(std::size_t{}, mat.cols())) { mat[i, j] = ++val; }
    }

    print_matrix(mat);
    print_array(data);
}
