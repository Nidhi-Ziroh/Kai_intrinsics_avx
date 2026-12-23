#pragma once

#include "../../../components/embedding/segment_embedding.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <utility>

namespace test_segment {
    using value_type = __bf16;
}

void inline run_test_segment(std::size_t seg_rows, std::size_t embed_dim, std::size_t seg_index)
{
    using matrix = basic::matrix<test_segment::value_type, row_major>;

    auto maybe_seg_mat = matrix::construct(seg_rows, embed_dim);
    if (!maybe_seg_mat)
    {
        std::println("Error constructing segment matrix: {}", maybe_seg_mat.error().message());
        return;
    }

    auto seg_mat = std::move(*maybe_seg_mat);

    for (std::size_t i = 0; i < seg_rows; ++i)
    {
        for (std::size_t j = 0; j < embed_dim; ++j)
        {
            seg_mat[i, j] = static_cast<__bf16>(300 + (i * 10) + j);
        }
    }
    print_matrix(seg_mat, "Segment Embeddings");

    auto seg = segment<test_segment::value_type, row_major>::construct(std::move(seg_mat));
    if (!seg)
    {
        std::println("{}", seg.error().message());
        return;
    }

    auto maybe_tok = matrix::construct(6, embed_dim);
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

            tok[i, j] = static_cast<test_segment::value_type>(10 + (i * 10) + j);
        }
    }
    print_matrix(tok, "Token Embeddings");

    auto maybe_single = seg->get_embedding(1);
    if (!maybe_single)
    {
        std::println("Error getting single segment embedding: {}", maybe_single.error().message());
        return;
    }

    print_matrix(*maybe_single, "Segment A Embedding");

    maybe_single = seg->get_embedding(2);
    if (!maybe_single)
    {
        std::println("Error getting single segment embedding: {}", maybe_single.error().message());
        return;
    }

    auto test = seg->get_embeddings();
    print_matrix(test, "view of the segment embeds");

    print_matrix(*maybe_single, "Segment B Embedding");

    auto maybe_added = seg->add_get_embeddings(tok.view(), seg_index);
    if (!maybe_added)
    {
        std::println("Error adding segment embeddings: {}", maybe_added.error().message());
        return;
    }

    auto added = std::move(*maybe_added);
    print_matrix(added.view(), "Token + Segment Embeddings");

    std::println("Segment embedding test passed.\n");
}
