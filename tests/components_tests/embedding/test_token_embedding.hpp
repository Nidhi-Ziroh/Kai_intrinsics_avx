#pragma once

#include "../../../components/embedding/token_embedding.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"

#include <cassert>
#include <iostream>
#include <vector>

inline void test_token_embedding_basic()
{
    using T      = float;
    using layout = row_major;

    using matrix_t = basic::matrix<T, layout>;
    using embed_t  = token_embed<T, layout>;

    constexpr std::size_t vocab_size = 5;
    constexpr std::size_t hidden_dim = 4;

    // 1. Create embedding matrix [vocab_size x hidden_dim]
    auto embed_mat_exp = matrix_t::construct(vocab_size, hidden_dim);
    assert(embed_mat_exp.has_value());

    auto& embed_mat = *embed_mat_exp;

    // Fill embedding matrix with deterministic values
    // embedding[row][col] = row * 10 + col
    for (std::size_t i = 0; i < vocab_size; ++i)
    {
        for (std::size_t j = 0; j < hidden_dim; ++j)
        {
            embed_mat[i, j] = static_cast<T>(i * 10 + j);
        }
    }

    // 2. Construct token_embed
    auto embedder_exp = embed_t::construct(std::move(embed_mat));
    assert(embedder_exp.has_value());

    const auto& embedder = *embedder_exp;

    // 3. Token IDs to embed
    std::vector<std::size_t> tokens = { 3, 1, 4 };

    // 4. Apply token embedding
    auto output_exp = embedder.apply(tokens);
    assert(output_exp.has_value());

    const auto& output = *output_exp;

    // 5. Check output shape
    assert(output.rows() == tokens.size());
    assert(output.cols() == hidden_dim);

    // 6. Verify values
    for (std::size_t i = 0; i < tokens.size(); ++i)
    {
        const std::size_t token_id = tokens[i];
        for (std::size_t j = 0; j < hidden_dim; ++j)
        {
            T expected = static_cast<T>(token_id * 10 + j);
            T actual   = output[i, j];

            assert(actual == expected);
        }
    }

    std::cout << "[PASS] token_embed basic test\n";
}
