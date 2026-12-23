#pragma once

#include "components/config/batch.hpp"

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/utils/bitmask.hpp"
#include "logits_params.hpp"
#include <cstddef>
#include <utility>
#include <vector>

/** First generated token per prompt from a batched prefill, paired by index. */
struct batch_tokens
{
    std::vector<std::size_t> prompt_ids;
    std::vector<std::size_t> tokens;
};

/**
 * @brief  Abstract interface for all model transformers.
 *
 * Provides a uniform API that kai_runtime uses regardless of the
 * concrete model implementation (Qwen, Llama, etc.).
 */
class i_model
{
public:
    virtual ~i_model() = default;

    i_model()                                      = default;
    i_model(const i_model&)                        = delete;
    auto operator=(const i_model&) -> i_model&     = delete;
    i_model(i_model&&) noexcept                    = default;
    auto operator=(i_model&&) noexcept -> i_model& = default;

    /** Run the full forward pass on a token sequence (prefill). */
    virtual auto forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
        -> std::size_t = 0;

    /** Prefill a padded multi-prompt stream (mask bit set = real token, cleared = padding);
        returns the first generated token of each prompt with its prompt id. */
    virtual auto forward_batch(
        const std::vector<std::size_t>& padded_tokens,
        const utils::bitmask& padding_mask,
        configs::batch_config& batch) -> batch_tokens = 0;

    /** Generate the next token given the previous token id. */
    virtual auto forward_next(std::size_t token_id, configs::batch_config& batch)
        -> std::size_t = 0;

    virtual auto
    forward_next_batch(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
        -> batch_tokens = 0;

    /** Resize internal buffers for single-token generation.
        @p rows is 1 for single-prompt decode; batched decode passes the number
        of active prompts so each request keeps its own buffer row. */
    virtual void resize_for_next_token(std::size_t rows = 1) = 0;

    /** Check whether a token id is an end-of-sequence token. */
    virtual auto is_eos(std::size_t token_id) -> bool = 0;

    /** Reset for next prompt inference */
    virtual void reset() = 0;

    virtual auto get_logits(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
        -> basic::matrix<float, row_major> = 0;

    /** Batched prefill scoring: run the padded multi-prompt stream (same packing
        contract as forward_batch) and return one fp32 logits row per prompt, in
        batch order. Models without a batched scoring path return an empty matrix. */
    virtual auto get_logits_batch(
        const std::vector<std::size_t>& /*padded_tokens*/,
        const utils::bitmask& /*padding_mask*/,
        configs::batch_config& /*batch*/) -> basic::matrix<float, row_major>
    {
        return std::move(
            *basic::matrix<float, row_major>::construct_from(std::vector<float>{}, 0, 0));
    }

    /** Decode-step scoring: one forward step over the given per-session tokens,
        writing the merged fp32 logits (row-major, one row per session in batch
        order) into @p out. @p out is grow-only -- it is sized once and reused, so
        the steady-state decode path performs no allocation.
        @return {rows, cols} written; {0, 0} when the model has no such path. */
    virtual auto get_next_logits(
        const std::vector<std::size_t>& /*tokens*/,
        configs::batch_config& /*batch*/,
        std::vector<float>& /*out*/) -> std::pair<std::size_t, std::size_t>
    {
        return { 0, 0 };
    }

    virtual auto eos_token() const -> std::size_t = 0;

    /** Validate input token size against model and buffer limits, and return effective max length.
     */
    virtual auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool = 0;

    virtual auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
        -> std::size_t = 0;
};

class i_model_vision
{
public:
    virtual ~i_model_vision() = default;

    i_model_vision()                                             = default;
    i_model_vision(const i_model_vision&)                        = delete;
    auto operator=(const i_model_vision&) -> i_model_vision&     = delete;
    i_model_vision(i_model_vision&&) noexcept                    = default;
    auto operator=(i_model_vision&&) noexcept -> i_model_vision& = default;

    /** Run the full forward pass on a token sequence (prefill). */
    virtual auto forward(const std::vector<float>& tokens, configs::batch_config& batch)
        -> configs::prediction = 0;

    /** Reset for next prompt inference */
    virtual void reset() = 0;

    virtual auto get_logits(const std::vector<float>& tokens, configs::batch_config& batch)
        -> basic::matrix<float, row_major> = 0;

    virtual auto validate_input_size(const std::vector<float>& token_ids) const -> bool = 0;
};

class i_model_mlp
{
public:
    virtual ~i_model_mlp() = default;

    i_model_mlp()                                          = default;
    i_model_mlp(const i_model_mlp&)                        = delete;
    auto operator=(const i_model_mlp&) -> i_model_mlp&     = delete;
    i_model_mlp(i_model_mlp&&) noexcept                    = default;
    auto operator=(i_model_mlp&&) noexcept -> i_model_mlp& = default;

    /** Run a full forward pass and return predictions for every masked position. */
    virtual auto forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
        -> std::vector<std::size_t> = 0;

    /** Return the raw logits matrix (seq_len x vocab_size) for the full sequence. */
    virtual auto get_logits(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
        -> basic::matrix<float, row_major> = 0;

    /** Reset internal state between independent inference calls. */
    virtual void reset() = 0;

    virtual auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool = 0;
};

class i_model_audio
{
public:
    virtual ~i_model_audio() = default;

    i_model_audio()                                            = default;
    i_model_audio(const i_model_audio&)                        = delete;
    auto operator=(const i_model_audio&) -> i_model_audio&     = delete;
    i_model_audio(i_model_audio&&) noexcept                    = default;
    auto operator=(i_model_audio&&) noexcept -> i_model_audio& = default;

    /** Run the full forward pass on a token sequence (prefill). */
    virtual auto forward(const std::vector<float>& tokens, configs::batch_config& batch)
        -> std::size_t = 0;

    /** Generate the next token given the previous token id. */
    virtual auto forward_next(std::size_t token_id, configs::batch_config& batch)
        -> std::size_t = 0;

    /** Resize internal buffers for single-token generation. */
    virtual void resize_for_next_token() = 0;

    /** Check whether a token id is an end-of-sequence token. */
    virtual auto is_eos(std::size_t token_id) -> bool = 0;

    /** Reset for next prompt inference */
    virtual void reset() = 0;

    virtual auto get_logits(const std::vector<float>& tokens, configs::batch_config& batch)
        -> basic::matrix<float, row_major> = 0;

    virtual auto eos_token() const -> std::size_t = 0;

    virtual auto validate_input_size(const std::vector<float>& token_ids) const -> bool = 0;

    virtual auto validate_kv_cache(std::size_t requested_max_length) const -> std::size_t = 0;
};