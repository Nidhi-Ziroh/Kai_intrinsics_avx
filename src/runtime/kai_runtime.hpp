#pragma once

#include "components/config/batch.hpp"
#include "inference_params.hpp"
#include "logits_params.hpp"
#include "model_interface.hpp"
#include "model_params.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

/**
 * @brief Per-request generation state, tracked between start_inference* and end_inference.
 *
 * One entry per in-flight prompt. The single-prompt paths keep exactly one entry and
 * always address it as index 0; the batch paths keep one per prompt, ordered to match
 * the prompt_metadata entries in kai_runtime::m_batch.
 *
 * An entry is erased as soon as it can produce no further tokens (EOS seen, or
 * max_tokens reached), so the vector shrinks as a batch drains. Index i is therefore
 * only meaningful within a single decode step -- never cache it across calls.
 */
struct response_session
{
    /** Caller-supplied prompt id. Always 0 on the single-prompt paths. */
    std::size_t id{};

    /** Prompt length in tokens, excluding any padding added for batched prefill. */
    std::size_t input_size{};

    /** Tokens emitted so far, counting the one produced by prefill itself. */
    std::size_t num_tokens_generated{};

    /** Generation cap, already clamped to what the KV cache can hold.
        @see i_model::validate_kv_cache */
    std::size_t max_tokens{};

    /** When false, EOS is ignored and generation runs until max_tokens. */
    bool eos_enabled{};

    /** Most recently produced token; fed back as the input of the next decode step. */
    std::size_t last_token_id{};
};

/**
 * @brief Owns one loaded model and drives inference against it.
 *
 * Typical lifecycle:
 *
 *     load_model
 *       -> start_inference*            (prefill; returns the first token)
 *       -> generate_next_token*        (decode; repeat while has_next_token)
 *       -> end_inference               (release state, ready for the next prompt)
 *
 * Modality
 *   load_model probes the adapter registries and populates exactly one of the four
 *   m_model* slots, leaving the rest null. Callers must use the entry points that
 *   match the loaded modality -- e.g. calling start_inference on a loaded vision
 *   model dereferences a null pointer. The modality is chosen by model name, so this
 *   is a caller contract, not something the class can enforce.
 *
 * Ownership
 *   configs::tokens and configs::batch_result carry raw arrays allocated with
 *   new[]. They cross the C ABI in kai_runtime_exporter.cpp, so the caller takes
 *   ownership and must delete[] them. configs::logits is the exception: its data
 *   points into m_logit_buffer, which this class owns and reuses across calls --
 *   valid until the next get_logits/get_next_logits call, never freed by the caller.
 *
 * Threading
 *   Not thread-safe, and only one inference may be in flight per instance.
 *   Parallelism lives inside the model, not across these calls.
 */
class kai_runtime
{
public:
    kai_runtime() = default;

    // ── Model loading ──────────────────────────────────────────────────────

    /**
     * @brief Load weights and construct the backing model.
     *
     * Converts HF weights to decoder weights and initialises the transformer:
     *   1. build the model_config from @p model_params
     *   2. memory-map the safetensors under @p weights_path
     *   3. pick the adapter by model name and hand it the tensors
     *
     * @return false if the model name is unsupported, the weights fail to load, or
     *         the build's KAI_MODEL guard does not match @p model_params.model_name.
     */
    auto load_model(const configs::model_params& model_params, const std::string& weights_path)
        -> bool;

    // ── Single-prompt inference ────────────────────────────────────────────

    /** Prefill a text prompt. Returns the first generated token, or the EOS token if
        the prompt does not fit the model's input limits. */
    auto start_inference(
        const std::vector<std::size_t>& token_ids,
        const configs::inference_param& inference_param) -> std::size_t;

    /** Prefill a vision model from a pixel/patch tensor. Returns 0 on invalid input. */
    auto start_inference_vision(
        const std::vector<float>& token_ids,
        const configs::inference_param& inference_param) -> configs::prediction;

    /** Run an encoder-only (masked-LM / embedding) model in one shot.
        @return predictions for every masked position; caller must delete[] .data. */
    auto start_inference_mlp(
        const std::vector<std::size_t>& token_ids,
        const configs::inference_param& inference_param) -> configs::tokens;

    /** Prefill an audio model from a mel-spectrogram frame buffer. */
    auto start_inference_audio(
        const std::vector<float>& token_ids,
        const configs::inference_param& inference_param) -> std::size_t;

    // ── Single-prompt decode ───────────────────────────────────────────────

    /** True while a session is still live. Poll this before each generate_next_token. */
    auto has_next_token() -> bool;

    /** Decode one token, feeding back the session's previous token. */
    auto generate_next_token() -> std::size_t;

    /** Decode one token, overriding the fed-back token with @p forced_token_id.
        Used for teacher forcing and parity testing against a reference run. */
    auto generate_next_token(std::size_t forced_token_id) -> std::size_t;

    /**
     * @brief Prefill-score a batch of prompts: one fp32 logits row per prompt, in
     *        batch order.
     *
     * Uses the same packing/KV-slot scheme as start_inference_batch and registers a
     * session per prompt, so get_next_logits can keep stepping with externally
     * sampled tokens. For encoder-only (MLP) models, scores the first prompt and
     * returns seq_len rows instead.
     *
     * @return .data points into the reused m_logit_buffer -- valid until the next
     *         get_logits/get_next_logits call. Do NOT delete[] it.
     */
    auto get_logits(const configs::prompt_batch& batch) -> configs::logits;

    /**
     * @brief Decode one step for the given prompts and return their logits.
     *
     * The caller decides which prompts continue: @p prompt_ids names them and
     * @p last_token_ids pairs each with its externally sampled token. Each id
     * selects that prompt's live entry (and thereby its KV-cache slot), so any
     * subset of a batch can be stepped, in any order; ending a prompt is simply
     * never listing it again (nothing is drained here -- end_inference releases
     * everything). Logits come back one row per stepped prompt, in input order,
     * with .prompt_ids echoing the mapping.
     *
     * Ids without a live entry -- never started, or past the KV budget reserved
     * at get_logits time -- are skipped, so reconcile against .prompt_ids/.rows.
     *
     * The decode path reuses m_logit_buffer, so it performs no allocation after
     * the buffer's first growth. Same ownership rules as get_logits.
     */
    auto get_next_logits(
        const std::vector<std::size_t>& prompt_ids,
        const std::vector<std::size_t>& last_token_ids) -> configs::logits;

    // ── Batched inference (text only) ──────────────────────────────────────

    /**
     * @brief Prefill several prompts in one pass.
     *
     * Prompts are padded to a tile-aligned boundary and packed back-to-back into a
     * single token stream; a bitmask marks the real tokens. Each prompt owns a
     * KV-cache slot for the whole run, so decode can address slots by index.
     *
     * @return first token per prompt, paired with its prompt id.
     *         Caller must delete[] both .prompt_ids and .tokens.
     */
    auto start_inference_batch(const configs::prompt_batch& batch) -> configs::batch_result;

    /**
     * @brief Decode one token for every still-active prompt.
     *
     * Sessions that finish this step are dropped from both m_session and m_batch, so
     * .count shrinks over time. The result still reports every token produced by this
     * step, including the final token of a session that just ended.
     *
     * @return caller must delete[] both .prompt_ids and .tokens.
     */
    auto generate_next_token_batch() -> configs::batch_result;

    // ── Teardown ───────────────────────────────────────────────────────────

    /** Reset the model and drop all session state. The model stays loaded, so the
        next start_inference* can reuse it without paying for load_model again. */
    auto end_inference() -> bool;

private:
    /** Whether @p r_session may produce another token: under its max_tokens, and (when
        eos_enabled) not sitting on an EOS token. */
    auto p_session_has_next_token(response_session& r_session) -> bool;

    /** Copy @p logits into m_logit_buffer (grow-only) and return a view over it. */
    auto p_store_logits(const basic::matrix<float, row_major>& logits) -> configs::logits;

    /** In-flight sessions, index-aligned with m_batch's prompt_metadata. */
    std::vector<response_session> m_session;

    // Exactly one of the following is non-null once load_model succeeds; the rest stay
    // null and are used as the modality discriminator throughout this class.
    std::unique_ptr<i_model> m_model;
    std::unique_ptr<i_model_vision> m_model_vision;
    std::unique_ptr<i_model_mlp> m_model_mlp;
    std::unique_ptr<i_model_audio> m_model_audio;

    bool m_inference_in_progress{};

    /** Per-prompt metadata handed to the model on every forward pass: KV-cache slot,
        token span within the packed stream, and sequence position. */
    configs::batch_config m_batch;

    // For logits
    /** Reused fp32 storage backing every configs::logits this class returns.
        Grow-only (sized once to the high-water mark), so the per-token decode path
        never allocates. Contents are valid until the next get_logits/
        get_next_logits call. */
    std::vector<float> m_logit_buffer;
    /** Prompt id of each logits row returned by the most recent get_logits/
        get_next_logits call (rows shrink as sessions drain). Exposed to callers
        as configs::logits::prompt_ids, so like m_logit_buffer its storage must
        stay valid until the next logits call. */
    std::vector<std::size_t> m_prompt_ids;
};
