#include "components/config/model_config.hpp"
#include "components/lm_head/lm_head.hpp"
#include "components/lm_head/weights.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"

#include <algorithm>
#include <cstddef>
#include <print>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

inline void test_lm_head()
{
    auto C = configs::model_config::construct(
        16,
        32768,
        4096,
        32,
        8,
        32,
        14336,
        32000,
        "mistral-7b-v0.1",
        std::unordered_set<std::size_t>{ 2 });

    auto weight_matrix = basic::matrix<__bf16, row_major>::construct(1024, 2048);
    auto input         = tiled::matrix<__bf16, row_major, row_major>::construct(16, 1024, 16, 1024);

    fill_mat(input.value());
    fill_mat(weight_matrix.value());

    std::vector<__bf16> bias(2048);
    std::ranges::fill(bias.begin(), bias.end(), 12);

    const std::span<__bf16> s = bias;

    // usage example!
    auto lm_buffer = buffer::lm_head_buffer::construct(C);
    auto lm_wts    = weights::lm_head_weights::construct(std::move(weight_matrix.value()));

    auto lmhead =
        component::lm_head::construct(C, std::move(lm_wts.value()), std::move(lm_buffer), bias);
    std::println("construction succeded!");

    auto res_lm = lmhead->forward(input->view());
    std::println("{}", res_lm.value());
}