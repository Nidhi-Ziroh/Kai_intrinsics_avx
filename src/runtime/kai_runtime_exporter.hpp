#pragma once

#include "inference_params.hpp"
#include "logits_params.hpp"
#include "model_params.hpp"

#include <cstddef>

extern "C" {
    using kai_handler = void*;

    auto initialize_kai(configs::model_params* model_params, const char* weight_dir_path)
        -> kai_handler;

    auto start_inference(
        kai_handler handler,
        const std::size_t* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> std::size_t;

    auto start_inference_vision(
        kai_handler handler,
        const float* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> configs::prediction;

    auto start_inference_mlp(
        kai_handler handler,
        const std::size_t* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> configs::tokens;

    auto start_inference_audio(
        kai_handler handler,
        const float* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> std::size_t;

    auto has_next_token(kai_handler handler) -> bool;

    auto get_next_token(kai_handler handler) -> std::size_t;

    auto get_next_token_forced(kai_handler handler, std::size_t forced_token_id) -> std::size_t;

    void end_inference(kai_handler handler);

    void destroy_handler(kai_handler handler);

    auto get_logits(kai_handler handler, const std::size_t* token_ids, std::size_t tokens_size)
        -> configs::logits;

    auto start_inference_batch(kai_handler handler, const configs::prompt_batch* batch)
        -> configs::batch_result;

    auto get_next_token_batch(kai_handler handler) -> configs::batch_result;

    auto get_logits_batch(kai_handler handler, const configs::prompt_batch* batch)
        -> configs::logits;

    auto get_next_logits(
        kai_handler handler,
        const std::size_t* prompt_ids,
        const std::size_t* last_token_ids,
        std::size_t count) -> configs::logits;
};