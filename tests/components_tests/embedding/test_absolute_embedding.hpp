#pragma once

#include "../../../components/embedding/absolute_embedding.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"

#include <cstddef>
#include <print>
#include <utility>

namespace test_absolute {
    using value_type = int;
}

inline void run_test_absolute(std::size_t pos_rows, std::size_t embed_dim)
{
    using matrix   = basic::matrix<test_absolute::value_type, row_major>;
    auto maybe_pos = matrix::construct(pos_rows + 10, embed_dim);
    if (!maybe_pos)
    {
        std::println("Error constructing positional matrix: {}", maybe_pos.error().message());
        return;
    }

    auto pos = std::move(*maybe_pos);
    for (std::size_t i = 0; i < pos.rows(); ++i)
    {
        for (std::size_t j = 0; j < pos.cols(); ++j)
        {
            pos[i, j] = static_cast<test_absolute::value_type>(((i * 10) + j));
        }
    }

    std::println("POS Embed:");
    print_matrix(pos);

    auto abs_pos   = absolute<test_absolute::value_type, row_major>::construct(std::move(pos));
    auto maybe_tok = matrix::construct(pos_rows, embed_dim);
    if (!maybe_tok)
    {
        std::println("Error constructing token matrix: {}", maybe_tok.error().message());
        return;
    }

    auto tok = std::move(*maybe_tok);

    for (std::size_t i = 0; i < tok.rows(); ++i)
    {
        for (std::size_t j = 0; j < tok.cols(); ++j)
        {
            tok[i, j] = static_cast<test_absolute::value_type>(10 + (i * 10) + j);
        }
    }
    std::println("Before Application:");
    print_matrix(tok);
    auto getm = abs_pos->get_embedding(2);
    print_matrix(getm->view(), "This is the embeddings");

    auto maybe_added = abs_pos->add_get_embeddings(tok.view());
    if (!maybe_added)
    {
        std::println("Error adding embeddings: {}", maybe_added.error().message());
        return;
    }

    auto added = std::move(*maybe_added);
    print_matrix(added.view(), "Token + Pos Embeddings");

    auto all_embeds = abs_pos->get_embeddings();
    print_matrix(all_embeds, "All the absolute embeddings");

    for (std::size_t i = 0; i < pos_rows; ++i)
    {
        for (std::size_t j = 0; j < embed_dim; ++j)
        {
            auto const expect =
                static_cast<test_absolute::value_type>((10 + (i * 10) + j) + ((i * 10) + j));
            test_absolute::value_type const got = added.view()[i, j];
            if (static_cast<float>(expect - got) > 0.01F)
            {
                std::println(
                    "Mismatch: E{}, G{} Diff: {}",
                    expect,
                    got,
                    static_cast<float>(expect - got));
                return;
            }
        }
    }
    std::println("Absolute embedding test passed.\n");
}