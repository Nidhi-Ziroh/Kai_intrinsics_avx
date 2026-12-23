
#include "kai_runtime_exporter.hpp"
#include "inference_params.hpp"
#include "kai_runtime.hpp"
#include "logits_params.hpp"
#include "model_params.hpp"

#include <cstddef>
#include <vector>

#define EXPORT __attribute__((visibility("default")))

extern "C" {
    EXPORT auto initialize_kai(configs::model_params* model_params, const char* weight_dir_path)
        -> kai_handler
    {
        auto* runtime = new kai_runtime();
        runtime->load_model(*model_params, weight_dir_path);
        return runtime;
    }

    EXPORT auto start_inference(
        kai_handler handler,
        const std::size_t* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> std::size_t
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->start_inference(
            std::vector<std::size_t>(token_ids, token_ids + tokens_size),
            *infer_params);
    }

    EXPORT auto start_inference_vision(
        kai_handler handler,
        const float* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> configs::prediction
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->start_inference_vision(
            std::vector<float>(token_ids, token_ids + tokens_size),
            *infer_params);
    }

    EXPORT auto start_inference_mlp(
        kai_handler handler,
        const std::size_t* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> configs::tokens
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->start_inference_mlp(
            std::vector<std::size_t>(token_ids, token_ids + tokens_size),
            *infer_params);
    }

    EXPORT auto start_inference_audio(
        kai_handler handler,
        const float* token_ids,
        std::size_t tokens_size,
        configs::inference_param* infer_params) -> std::size_t
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->start_inference_audio(
            std::vector<float>(token_ids, token_ids + tokens_size),
            *infer_params);
    }

    EXPORT auto has_next_token(kai_handler handler) -> bool
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->has_next_token();
    }

    EXPORT auto get_next_token(kai_handler handler) -> std::size_t
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->generate_next_token();
    }

    EXPORT auto get_next_token_forced(kai_handler handler, std::size_t forced_token_id)
        -> std::size_t
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->generate_next_token(forced_token_id);
    }

    EXPORT void end_inference(kai_handler handler)
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        runtime->end_inference();
    }

    EXPORT void destroy_handler(kai_handler handler)
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        delete runtime;
    }

    // NOTE: the returned configs::logits views a buffer owned and reused by the
    // runtime -- valid until the next get_logits*/get_next_logits call on this
    // handler. Callers must NOT free it (this also holds for the two functions
    // below).
    EXPORT auto
    get_logits(kai_handler handler, const std::size_t* token_ids, std::size_t tokens_size)
        -> configs::logits
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        // Single-prompt scoring: max_length 1 keeps the session from continuing.
        const configs::prompt prompt{ .prompt_id    = 0,
                                      .tokens       = token_ids,
                                      .size         = tokens_size,
                                      .infer_params = { .max_length = 1 } };
        const configs::prompt_batch batch{ .prompts = &prompt, .count = 1 };
        return runtime->get_logits(batch);
    }

    EXPORT auto get_logits_batch(kai_handler handler, const configs::prompt_batch* batch)
        -> configs::logits
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->get_logits(*batch);
    }

    EXPORT auto get_next_logits(
        kai_handler handler,
        const std::size_t* prompt_ids,
        const std::size_t* last_token_ids,
        std::size_t count) -> configs::logits
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        // Pairs: prompt_ids[i] continues with sampled token last_token_ids[i].
        // The caller decides which prompts to keep stepping; any subset works.
        std::vector<std::size_t> ids(prompt_ids, prompt_ids + count);
        std::vector<std::size_t> tokens(last_token_ids, last_token_ids + count);
        return runtime->get_next_logits(ids, tokens);
    }

    EXPORT auto start_inference_batch(kai_handler handler, const configs::prompt_batch* batch)
        -> configs::batch_result
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->start_inference_batch(*batch);
    }

    EXPORT auto get_next_token_batch(kai_handler handler) -> configs::batch_result
    {
        auto* runtime = static_cast<kai_runtime*>(handler);
        return runtime->generate_next_token_batch();
    }
}