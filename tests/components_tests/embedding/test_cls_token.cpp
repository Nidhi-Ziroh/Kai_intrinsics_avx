#pragma once

#include "components/embedding/class_token_embedding.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_logger.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "core/utils/random.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <utility>

namespace test_cls {
    using value_type  = float;
    using layout_type = row_major;

    using matrix_type = tiled::matrix<value_type, layout_type, layout_type>;
}

inline void run_test_cls_token()
{
    constexpr std::size_t num_patches = 196;
    constexpr std::size_t hidden_dim  = 768;
    constexpr std::size_t total_rows  = num_patches + 1;

    using matrix = test_cls::matrix_type;

    auto maybe_buffer = matrix::construct(total_rows, hidden_dim, total_rows, hidden_dim);

    auto maybe_cls = matrix::construct(1, hidden_dim, 1, hidden_dim);

    if (!maybe_buffer || !maybe_cls)
    {
        std::println("Allocation failure");
        return;
    }

    matrix buffer = std::move(*maybe_buffer);
    matrix cls_t  = std::move(*maybe_cls);

    fill_random_with_seed<test_cls::value_type>(buffer.data(), 12, -1.0F, 1.0F);

    fill_random_with_seed<test_cls::value_type>(cls_t.data(), 45, -1.0F, 1.0F);

    logging::print_matrix(cls_t, "cls token");
    logging::print_matrix(buffer, "before cls insertion");

    auto maybe_cls_comp = cls_token<test_cls::value_type, row_major>::construct(std::move(cls_t));

    if (!maybe_cls_comp)
    {
        std::println("CLS construct failed");
        return;
    }

    auto& cls_comp = *maybe_cls_comp;

    auto result = cls_comp.apply(buffer.view());

    if (!result)
    {
        std::println("cls.apply failed");
        return;
    }

    logging::print_matrix(buffer, "after cls insertion");

    std::println("PASS!");
}

int main()
{
    run_test_cls_token();
    return 0;
}