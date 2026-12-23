#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/basic/matrix_view.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/utils/utils.hpp"

#include <cstddef>
#include <cstdlib>
#include <numeric>
#include <print>
#include <utility>
#include <vector>

namespace {
    [[maybe_unused]]
    void test_basic_matrix()
    {
        static constexpr std::size_t rows = 4;
        static constexpr std::size_t cols = 4;
        std::vector<int> data(rows * cols);
        std::ranges::iota(data, 1);
        auto maype_bas_mat = basic::matrix<int, row_major>::construct(rows, cols);
        if (!maype_bas_mat)
        {
            std::println("Construction failed: {}", maype_bas_mat.error().message());
            return;
        }

        auto& bas_mat  = *maype_bas_mat;
        bas_mat.data() = std::move(data);
        auto mv        = bas_mat.view();

        int x = 0;
        for (auto i : in_range({}, mv.rows())) // for (size_t i = 0; i < mv.rows(); ++i)
        {
            for (auto j : in_range({}, mv.cols()))
            {
                if (auto maybe_val = mv.at(i, j))
                {
                    auto& value = maybe_val->get();
                    value       = ++x;
                    continue;
                }
                std::println("invalid index {}, {}", i, j);
            }
        }

        for (auto i : in_range({}, mv.rows()))
        {
            for (auto j : in_range({}, mv.cols())) { ++mv[i, j]; }
        }

        for (auto i : in_range({}, mv.rows()))
        {
            for (auto j : in_range({}, mv.cols())) { std::print("{} ", mv[i, j]); }
            std::println();
        }
    }

    [[maybe_unused]]
    void test_basic_matrix_extra()
    {
        static constexpr std::size_t rows = 4;
        static constexpr std::size_t cols = 8;

        auto bas_mat = basic::matrix<int, col_major>::construct(rows, cols).value();
        auto mv      = bas_mat.view();
        std::ranges::iota(bas_mat.data(), 1);

        for (auto index : in_range({}, mv.cols()))
        {
            if (auto slice = mv.jth_col_at(index))
            {
                [[maybe_unused]] auto& r = *slice;
            } else {
                std::println("invalid index {}", index);
            }
        }

        print_matrix(mv);

        auto maybe_block = mv.block_at(2, 1);
        if (!maybe_block) { return; }
        auto& block = *maybe_block;

        print_matrix(block);
    }
} // namespace

int main() { return EXIT_SUCCESS; }