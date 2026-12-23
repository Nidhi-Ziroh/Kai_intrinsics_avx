#pragma once

#include "../../../components/embedding/sinusoidal_embedding.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"

#include <cstddef>
#include <print>
#include <utility>

namespace test_sinusoidal {
    using value_type = __bf16;
    using matrix     = basic::matrix<test_sinusoidal::value_type, row_major>;
}

inline void run_test_sinusoidal(std::size_t seq_len, std::size_t embed_dim)
{
    std::println("=== Test: Sinusoidal Embedding ===");
    std::println("Sequence length: {}, Embedding dim: {}", seq_len, embed_dim);

    auto maybe_x = test_sinusoidal::matrix::construct(seq_len, embed_dim);
    if (!maybe_x)
    {
        std::println("Error constructing token embeddings: {}", maybe_x.error().message());
        return;
    }

    test_sinusoidal::matrix x = std::move(*maybe_x);

    for (std::size_t i = 0; i < seq_len; ++i)
    {
        for (std::size_t j = 0; j < embed_dim; ++j)
        {
            x[i, j] = static_cast<test_sinusoidal::value_type>((i * 10) + j);
        }
    }

    auto maybe_y = test_sinusoidal::matrix::construct(seq_len, embed_dim);
    if (!maybe_y)
    {
        std::println("Error constructing token embeddings: {}", maybe_y.error().message());
        return;
    }

    test_sinusoidal::matrix y = std::move(*maybe_y);

    for (std::size_t i = 0; i < seq_len; ++i)
    {
        for (std::size_t j = 0; j < embed_dim; ++j)
        {
            y[i, j] = static_cast<test_sinusoidal::value_type>((i * 10) + j);
        }
    }

    print_matrix(x, "Original token embeddings");

    auto some = sinusoidal<test_sinusoidal::value_type, row_major>::get_embedding(x.view());
    print_matrix(*some, "Generated sinusoidal embeddings (static)");
    auto sin_obj = sinusoidal<test_sinusoidal::value_type, row_major>::construct(std::move(x));
    // to use "." instead simply handle expected

    const auto emb_view = sin_obj->get_embedding();
    print_matrix(emb_view, "Internal stored sinusoidal embeddings");
    // assuming this gets fixed for const __bf16

    auto maybe_added_learned = sin_obj->add_get_embeddings_learned(y.view());
    if (!maybe_added_learned)
    {
        std::println(
            "Error in add_get_embeddings_learned: {}",
            maybe_added_learned.error().message());
        return;
    }

    auto added_learned = std::move(*maybe_added_learned);
    print_matrix(added_learned, "Token + (stored sinusoidal)");

    auto maybe_static_added =
        sinusoidal<test_sinusoidal::value_type, row_major>::add_get_embeddings(y.view());
    if (!maybe_static_added)
    {
        std::println("Static add_get failed: {}", maybe_static_added.error().message());
        return;
    }

    auto static_added = std::move(*maybe_static_added);
    print_matrix(static_added, "Token + sinusoidal (static)");

    std::println("=== Sinusoidal embedding test completed ===\n");
}