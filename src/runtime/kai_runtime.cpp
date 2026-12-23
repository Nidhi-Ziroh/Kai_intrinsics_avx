#include "kai_runtime.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/bitmask.hpp"
#include "core/utils/logger.hpp"
#include "core/utils/utils.hpp"
#include "inference_params.hpp"
#include "logits_params.hpp"
#include "model_adapters.hpp"
#include "model_interface.hpp"
#include "model_params.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Adapter registry
//
// A model is chosen by name. Each registry maps a name fragment to a factory that
// builds the concrete adapter and hands it back behind one of the four model
// interfaces. Adding a model means adding one row -- no changes to load_model.
// ─────────────────────────────────────────────────────────────────────────────

namespace {

    using tensor_map = std::unordered_map<std::string, safe_tensor::tensor>;

    /** Builds a model from its config and tensors, exposed as @p Interface. */
    template <typename Interface>
    using adapter_factory = std::function<
        std::unique_ptr<Interface>(configs::model_config&, const tensor_map&, std::size_t)>;

    template <typename Interface>
    using registry_table = std::span<const std::pair<std::string_view, adapter_factory<Interface>>>;

    auto to_lower(std::string s) -> std::string
    {
        std::ranges::transform(
            s,
            s.begin(),
            [](unsigned char c) -> char
            {
                return static_cast<char>(std::tolower(c));
            });
        return s;
    }

    /** Adapters come in two shapes: load(config, tensors) and load(config, tensors,
        num_layers). Detect which one this adapter offers so make_factory can absorb
        the difference and keep the registry tables uniform. */
    template <typename Adapter>
    constexpr bool adapter_takes_layers =
        requires(configs::model_config& mc, const tensor_map& t, std::size_t n) {
            Adapter::load(mc, t, n);
        };

    /** Erase @p Adapter behind @p Interface, dispatching to whichever load() it has. */
    template <typename Interface, typename Adapter>
    auto make_factory() -> adapter_factory<Interface>
    {
        return [](configs::model_config& mc,
                  const tensor_map& t,
                  std::size_t n) -> std::unique_ptr<Interface>
        {
            if constexpr (adapter_takes_layers<Adapter>) { return Adapter::load(mc, t, n); }
            else
            {
                return Adapter::load(mc, t);
            }
        };
    }

    /**
     * Find the factory whose key appears in @p model_name.
     *
     * Matching is substring, not exact, and @p model_name is lowercased while the
     * table keys are not -- so every key MUST be written lowercase. Because a
     * substring match wins, a key that contains another key has to be listed first.
     *
     * @return the first matching factory, or nullptr when nothing matches.
     */
    template <typename Interface>
    auto find_adapter(const std::string& model_name, registry_table<Interface> registry)
        -> adapter_factory<Interface>
    {
        const auto lowered = to_lower(model_name);
        for (const auto& [key, factory] : registry)
        {
            if (lowered.find(key) != std::string::npos) { return factory; }
        }
        return nullptr;
    }

    /** Qwen ships in a plain and a repetition-penalty flavour; KAI_REPEATITION_PENALTY
        selects between them at load time.

        NOTE: the `||` below is a tautology -- no string is both "1" and "1.0", so any
        value of the env var (including "1") selects the penalty adapter, and only
        leaving it unset selects the plain one. Left as-is because flipping it to `&&`
        would silently change generated output for existing deployments. */
    auto qwen_factory_from_env() -> adapter_factory<i_model>
    {
        const char* env = std::getenv("KAI_REPEATITION_PENALTY");
        if (env == nullptr) { return make_factory<i_model, qwen_adapter>(); }
        if (std::string_view(env) != "1" || std::string_view(env) != "1.0")
        {
            // return make_factory<i_model, qwen_repeatition_penalty_adapter>();
        }
        return make_factory<i_model, qwen_adapter>();
    }

    auto adapter_registry_text(const std::string& model_name) -> adapter_factory<i_model>
    {
        static const std::vector<std::pair<std::string_view, adapter_factory<i_model>>> registry = {
            { "qwen/qwen2.5-1.5b-instruct", qwen_factory_from_env() },
            { "qwen/qwen2.5-coder-1.5b-instruct", qwen_factory_from_env() },
            { "qwen/qwen2.5-math-1.5b-instruct", make_factory<i_model, qwen_adapter>() },
            { "deepseek-ai/deepseek-r1-distill-qwen-1.5b", make_factory<i_model, qwen_adapter>() },
            { "qwen/qwen2.5-7b-instruct", qwen_factory_from_env() },
            { "qwen/qwen2.5-coder-7b-instruct", qwen_factory_from_env() },
            { "qwen/qwen2.5-math-7b-instruct", make_factory<i_model, qwen_adapter>() },
            { "deepseek-ai/deepseek-r1-distill-qwen-7b", make_factory<i_model, qwen_adapter>() },
            { "mistralai/mistral-7b-instruct-v0.1", make_factory<i_model, mistral_adapter>() },
            { "microsoft/phi-3-mini-128k-instruct", make_factory<i_model, phi3_adapter>() },
            { "microsoft/phi-4-mini-instruct", make_factory<i_model, phi4_adapter>() },
            { "google/gemma-2-2b-it", make_factory<i_model, gemma2_2b_it_adapter>() },
            { "google/gemma-3-1b-it", make_factory<i_model, gemma3_adapter>() },
            { "qwen/qwen3-0.6b", make_factory<i_model, qwen3_adapter>() },
            { "qwen/qwen3-1.7b", make_factory<i_model, qwen3_adapter>() },
            { "qwen/qwen3-4b", make_factory<i_model, qwen3_adapter>() },
            { "qwen/qwen3-8b", make_factory<i_model, qwen3_adapter>() },
            { "qwen/qwen3-14b", make_factory<i_model, qwen3_adapter>() },
            { "meta-llama/llama-3.1-8b-instruct", make_factory<i_model, llama_adapter>() },
            { "meta-llama/llama-3.2-3b-instruct", make_factory<i_model, llama_3_2_3B_adapter>() },
            { "meta-llama/llama-3.2-1b-instruct", make_factory<i_model, llama_3_2_3B_adapter>() },
            { "google/flan-t5-small", make_factory<i_model, flan_t5_adapter>() },
            { "google/flan-t5-large", make_factory<i_model, flan_t5_adapter>() },
            { "google/flan-t5-base", make_factory<i_model, flan_t5_adapter>() },
            { "google/flan-t5-xl", make_factory<i_model, flan_t5_adapter>() },
        };

        return find_adapter<i_model>(model_name, registry);
    }

    auto adapter_registry_vision(const std::string& model_name) -> adapter_factory<i_model_vision>
    {
        static const std::vector<std::pair<std::string_view, adapter_factory<i_model_vision>>>
            registry = {
                {       "google/vit-base-patch16-224",make_factory<i_model_vision,      VIT_adapter>()                                                      },
                {      "google/vit-large-patch16-224", make_factory<i_model_vision,      VIT_adapter>() },
                { "google/vit-huge-patch14-224-in21k",
                 make_factory<i_model_vision, VIT_huge_adapter>()                                      },
        };

        return find_adapter<i_model_vision>(model_name, registry);
    }

    auto adapter_registry_mlp(const std::string& model_name) -> adapter_factory<i_model_mlp>
    {
        static const std::vector<std::pair<std::string_view, adapter_factory<i_model_mlp>>>
            registry = {
                {          "google-bert/bert-base-uncased",make_factory<i_model_mlp,      bert_adapter>()                },
                { "sentence-transformers/all-minilm-l6-v2",
                 make_factory<i_model_mlp, allMiniLM_adapter>() },
        };

        return find_adapter<i_model_mlp>(model_name, registry);
    }

    auto adapter_registry_audio(const std::string& model_name) -> adapter_factory<i_model_audio>
    {
        static const std::vector<std::pair<std::string_view, adapter_factory<i_model_audio>>>
            registry = {
                {          "openai/whisper-small", make_factory<i_model_audio, whisper_adapter>() },
                {           "openai/whisper-tiny", make_factory<i_model_audio, whisper_adapter>() },
                {           "openai/whisper-base", make_factory<i_model_audio, whisper_adapter>() },
                {         "openai/whisper-medium", make_factory<i_model_audio, whisper_adapter>() },
                {       "openai/whisper-large-v2", make_factory<i_model_audio, whisper_adapter>() },
                {       "openai/whisper-large-v3", make_factory<i_model_audio, whisper_adapter>() },
                { "openai/whisper-large-v3-turbo", make_factory<i_model_audio, whisper_adapter>() },
        };

        return find_adapter<i_model_audio>(model_name, registry);
    }

    auto build_model_config(const configs::model_params& mp) -> configs::model_config
    {
        std::unordered_set<std::size_t> eos_ids(
            mp.eos_token_ids,
            mp.eos_token_ids + mp.eos_token_size);

        return configs::model_config::construct(
            mp.context_length,
            mp.hidden_size,
            mp.num_attention_heads,
            mp.num_key_value_heads,
            mp.head_dim,
            mp.num_hidden_layers,
            mp.rms_norm_eps,
            mp.rope_theta,
            mp.intermediate_size,
            mp.vocab_size,
            mp.model_name,
            std::move(eos_ids),
            std::nullopt,
            mp.partial_rotary_factor,
            mp.sliding_window,
            mp.image_size,
            mp.patch_size,
            mp.num_channels,
            mp.decoder_start_token_id,
            mp.num_mel_bins,
            mp.encoder_blocks);
    }

} // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Model loading
// ─────────────────────────────────────────────────────────────────────────────

auto kai_runtime::load_model(
    const configs::model_params& model_params,
    const std::string& weights_path) -> bool
{
    std::println("Initializing model: {}", model_params.model_name);
    LOG_INFO("Kernel path: {}", simd::dispatch::backend_name(simd::dispatch::active_backend()));

    // KAI_MODEL is a deployment guard, not a selector. Buffer geometry and tiling
    // constants are baked in per model at build time (see model_planner), so running a
    // different model against this binary silently produces wrong output. Refuse early.
    const char* expected_model = std::getenv("KAI_MODEL");
    if (expected_model == nullptr ||
        std::string_view(model_params.model_name) != std::string_view(expected_model))
    {
        std::println("Incorrect KAI_MODEL value!");
        return false;
    }

    auto model_config     = build_model_config(model_params);
    auto maybe_safetensor = safe_tensor_loader::load(weights_path);

    if (!maybe_safetensor)
    {
        std::println("Safetensor load failed: {}", maybe_safetensor.error().message());
        return false;
    }
    auto safetensor     = std::move(*maybe_safetensor);
    const auto& tensors = safetensor.get_tensors();

    // Probe the registries in order; the first hit decides the modality and populates
    // exactly one m_model* slot. The rest stay null and act as the discriminator for
    // every later call.
    const auto& name        = model_params.model_name;
    const std::size_t layer = model_params.num_hidden_layers;

    if (auto factory = adapter_registry_text(name))
    {
        m_model = factory(model_config, tensors, layer);
        if (!m_model) { return false; }
        std::println("Text adapter created");
    }
    else if (auto factory_vision = adapter_registry_vision(name))
    {
        m_model_vision = factory_vision(model_config, tensors, layer);
        if (!m_model_vision) { return false; }
        std::println("Vision adapter created");
    }
    else if (auto factory_mlp = adapter_registry_mlp(name))
    {
        m_model_mlp = factory_mlp(model_config, tensors, layer);
        if (!m_model_mlp) { return false; }
        std::println("MLP adapter created");
    }
    else if (auto factory_audio = adapter_registry_audio(name))
    {
        m_model_audio = factory_audio(model_config, tensors, layer);
        if (!m_model_audio) { return false; }
        std::println("Audio adapter created");
    }
    else
    {
        std::println("Unsupported model: {}", model_params.model_name);
        return false;
    }

    m_batch = configs::batch_config::construct();
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Single-prompt inference
// ─────────────────────────────────────────────────────────────────────────────

auto kai_runtime::start_inference(
    const std::vector<std::size_t>& token_ids,
    const configs::inference_param& inference_param) -> std::size_t
{
    if (!m_model->validate_input_size(token_ids)) { return m_model->eos_token(); }

    // max_length is a request, not a guarantee: it gets clamped to whatever the KV
    // cache can still hold for this prompt length.
    auto effective_max_length =
        m_model->validate_kv_cache(token_ids.size(), inference_param.max_length);
    m_inference_in_progress = true;
    std::println("token size: {}", token_ids.size());

    // Single prompt: id 0, KV slot 0, occupying the whole [0, size-1] token span.
    m_batch.add(
        configs::prompt_metadata::construct(
            0,
            token_ids.size(),
            token_ids.size() - 1,
            0,
            token_ids.size() - 1,
            0,
            effective_max_length));

    auto first_token_id = m_model->forward(token_ids, m_batch);

    m_session.push_back(
        response_session{ .id                   = 0,
                          .input_size           = token_ids.size(),
                          .num_tokens_generated = 1,
                          .max_tokens           = effective_max_length,
                          .eos_enabled          = inference_param.eos_enabled,
                          .last_token_id        = first_token_id });
    return m_session[0].last_token_id;
}

auto kai_runtime::start_inference_vision(
    const std::vector<float>& token_ids,
    const configs::inference_param& inference_param) -> configs::prediction
{
    if (!m_model_vision->validate_input_size(token_ids))
    {
        return configs::prediction{ .class_id = 0, .confidence = 0.0F };
    }
    m_inference_in_progress = true;
    std::println("token size: {}", token_ids.size());

    // Vision models classify in one pass: no KV cache, so no prompt_metadata and no
    // decode loop. The session exists only to carry the result back out.
    auto prediction = m_model_vision->forward(token_ids, m_batch);

    m_session.push_back(
        response_session{ .id                   = 0,
                          .input_size           = token_ids.size(),
                          .num_tokens_generated = 1,
                          .max_tokens           = inference_param.max_length,
                          .eos_enabled          = inference_param.eos_enabled,
                          .last_token_id        = prediction.class_id });
    return prediction;
}

auto kai_runtime::start_inference_mlp(
    const std::vector<std::size_t>& token_ids,
    const configs::inference_param& inference_param) -> configs::tokens
{
    if (!m_model_mlp->validate_input_size(token_ids)) { return {}; }
    m_inference_in_progress = true;
    std::println("token size: {}", token_ids.size());
    m_batch.add(
        configs::prompt_metadata::construct(
            0,
            token_ids.size(),
            token_ids.size() - 1,
            0,
            token_ids.size() - 1,
            0,
            inference_param.max_length));

    // Encoder-only: one pass yields every masked prediction, so there is no session
    // and no decode loop. Ownership of the copy transfers to the caller.
    const std::vector<std::size_t> masked_token_ids = m_model_mlp->forward(token_ids, m_batch);

    configs::tokens tokens_data{};
    tokens_data.data = new std::size_t[masked_token_ids.size()];
    std::ranges::copy(masked_token_ids, tokens_data.data);
    tokens_data.size = masked_token_ids.size();
    return tokens_data;
}

auto kai_runtime::start_inference_audio(
    const std::vector<float>& token_ids,
    const configs::inference_param& inference_param) -> std::size_t
{
    if (!m_model_audio->validate_input_size(token_ids)) { return m_model_audio->eos_token(); }

    auto effective_max_length = m_model_audio->validate_kv_cache(inference_param.max_length);
    m_inference_in_progress   = true;
    std::println("token size: {}", token_ids.size());

    auto token_id = m_model_audio->forward(token_ids, m_batch);

    m_session.push_back(
        response_session{ .id                   = 0,
                          .input_size           = token_ids.size(),
                          .num_tokens_generated = 1,
                          .max_tokens           = effective_max_length,
                          .eos_enabled          = inference_param.eos_enabled,
                          .last_token_id        = token_id });
    return m_session[0].last_token_id;
}

// ─────────────────────────────────────────────────────────────────────────────
// Single-prompt decode
// ─────────────────────────────────────────────────────────────────────────────

auto kai_runtime::has_next_token() -> bool
{
    if (!m_inference_in_progress) { return false; }
    // A session is erased the moment it is exhausted, so an empty vector means done.
    return !m_session.empty();
}

auto kai_runtime::p_session_has_next_token(response_session& r_session) -> bool
{
    if (!m_inference_in_progress) { return false; }

    if (r_session.num_tokens_generated >= r_session.max_tokens) { return false; }
    if (!r_session.eos_enabled) { return true; }

    if (m_model != nullptr) { return !m_model->is_eos(r_session.last_token_id); }
    if (m_model_audio != nullptr) { return !m_model_audio->is_eos(r_session.last_token_id); }

    // Non-generative modality: nothing to stop on.
    return true;
}

auto kai_runtime::generate_next_token() -> std::size_t
{
    if (!m_inference_in_progress) { return 0; }

    // Advance the sequence position before the pass: the model uses it to place this
    // token's K/V in the cache and to build the causal mask.
    m_batch.prompt_at(0).increment_sequence_number();

    std::size_t next_token_id = {};
    if (m_model != nullptr)
    {
        m_model->resize_for_next_token();
        next_token_id = m_model->forward_next(m_session[0].last_token_id, m_batch);
    }
    else if (m_model_audio != nullptr)
    {
        m_model_audio->resize_for_next_token();
        next_token_id = m_model_audio->forward_next(m_session[0].last_token_id, m_batch);
    }
    m_session[0].last_token_id = next_token_id;
    ++m_session[0].num_tokens_generated;

    // Drop the session once it is exhausted, so has_next_token reports completion.
    // This token is still returned -- it is the last one the caller gets.
    if (!p_session_has_next_token(m_session[0])) { m_session.erase(m_session.begin()); }

    return next_token_id;
}

auto kai_runtime::generate_next_token(std::size_t forced_token_id) -> std::size_t
{
    m_session[0].last_token_id = forced_token_id;
    return generate_next_token();
}

auto kai_runtime::p_store_logits(const basic::matrix<float, row_major>& logits) -> configs::logits
{
    const std::size_t rows = logits.rows();
    const std::size_t cols = logits.cols();
    const std::size_t len  = rows * cols;
    if (len == 0) { return {}; }

    // Grow-only reuse: past the buffer's high-water mark this never allocates.
    if (m_logit_buffer.size() < len) { m_logit_buffer.resize(len); }
    std::copy_n(logits.data_handle(), len, m_logit_buffer.data());

    return configs::logits{ .data = m_logit_buffer.data(), .rows = rows, .cols = cols };
}

auto kai_runtime::get_logits(const configs::prompt_batch& batch) -> configs::logits
{
    if (batch.count == 0) { return {}; }

    m_inference_in_progress = true;

    // Encoder-only models score the whole sequence in one pass: no packing, no
    // session, and the result carries seq_len rows instead of one per prompt.
    if (m_model_mlp != nullptr)
    {
        const configs::prompt& prompt = batch.prompts[0];
        const std::vector<std::size_t> token_ids(prompt.tokens, prompt.tokens + prompt.size);
        m_batch.add(
            configs::prompt_metadata::construct(
                prompt.prompt_id,
                prompt.size,
                prompt.size - 1,
                0,
                prompt.size - 1,
                0,
                1));
        return p_store_logits(m_model_mlp->get_logits(token_ids, m_batch));
    }

    if (m_model == nullptr) { return {}; }

    const std::size_t pad_multiple =
        std::max<std::size_t>(32, model_planner::partition::core_tiling::sz_cache_k_col_tile);
    constexpr std::size_t pad_token_id = 0;

    std::size_t total_tokens = 0;
    for (std::size_t i = 0; i < batch.count; ++i) { total_tokens += batch.prompts[i].size; }

    std::vector<std::size_t> padded_size(batch.count);
    std::vector<std::size_t> effective_max_length(batch.count);
    std::size_t total_padded = 0;
    m_prompt_ids.clear();
    for (std::size_t i = 0; i < batch.count; ++i)
    {
        const configs::prompt& prompt = batch.prompts[i];
        padded_size[i]                = ceil_divide(prompt.size, pad_multiple) * pad_multiple;
        total_padded += padded_size[i];
        effective_max_length[i] =
            m_model->validate_kv_cache(total_tokens, prompt.infer_params.max_length);

        m_batch.add(
            configs::prompt_metadata::construct(
                prompt.prompt_id,
                prompt.size,
                prompt.size - 1,
                0,
                prompt.size - 1,
                i, // KV-cache slot: fixed for this prompt's whole lifetime
                effective_max_length[i]));

        // The prefill row is the first "generated" position: the caller samples
        // token 1 from it and feeds it back through get_next_logits, so the
        // session starts exactly like start_inference_batch's (last_token_id is
        // unknown until the caller supplies it).
        m_session.push_back(
            response_session{ .id                   = prompt.prompt_id,
                              .input_size           = prompt.size,
                              .num_tokens_generated = 1,
                              .max_tokens           = effective_max_length[i],
                              .eos_enabled          = prompt.infer_params.eos_enabled,
                              .last_token_id        = 0 });
        m_prompt_ids.push_back(prompt.prompt_id);
    }

    std::vector<std::size_t> padded_tokens;
    padded_tokens.reserve(total_padded);
    utils::bitmask padding_mask(total_padded);
    auto prefill_batch = configs::batch_config::construct();

    std::size_t offset = 0;
    for (std::size_t i = 0; i < batch.count; ++i)
    {
        const configs::prompt& prompt = batch.prompts[i];
        padded_tokens.insert(padded_tokens.end(), prompt.tokens, prompt.tokens + prompt.size);
        padded_tokens.resize(offset + padded_size[i], pad_token_id);
        // Set bits mark real tokens; cleared bits are padding the model must ignore.
        for (std::size_t pos = offset; pos < offset + prompt.size; ++pos) { padding_mask.set(pos); }

        prefill_batch.add(
            configs::prompt_metadata::construct(
                prompt.prompt_id,
                prompt.size,
                prompt.size - 1,
                offset,
                offset + padded_size[i] - 1,
                i, // KV-cache slot (global, matches m_batch)
                effective_max_length[i]));
        offset += padded_size[i];
    }

    auto logits = m_model->get_logits_batch(padded_tokens, padding_mask, prefill_batch);

    // Account for the position the caller's first sampled token will occupy, so the
    // first get_next_logits step writes its K/V one past the prompt -- the same
    // bookkeeping start_inference_batch does after prefill.
    for (std::size_t i = 0; i < batch.count; ++i)
    {
        m_batch.prompt_at(i).increment_sequence_number();
    }

    auto result = p_store_logits(logits);
    // Row i scored prompt m_prompt_ids[i]; expose the mapping so batch callers can
    // keep rows attributed once sessions start draining.
    if (result.data != nullptr) { result.prompt_ids = m_prompt_ids.data(); }
    return result;
}

auto kai_runtime::get_next_logits(
    const std::vector<std::size_t>& prompt_ids,
    const std::vector<std::size_t>& last_token_ids) -> configs::logits
{
    if (!m_inference_in_progress || m_model == nullptr) { return {}; }
    if (prompt_ids.size() != last_token_ids.size() || prompt_ids.empty()) { return {}; }

    // The caller decides which prompts continue: whatever is listed gets scored,
    // in input order. Each prompt id selects its live m_batch entry, whose
    // partition_id addresses that prompt's KV-cache slot -- this is what lets a
    // caller step any subset of a batch. Nothing is drained here; a prompt ends
    // by simply never being listed again. Ids without a live entry (never
    // started, or past the KV budget reserved at get_logits time) are skipped.
    std::vector<std::size_t> selected; // index into m_session/m_batch, input order
    std::vector<std::size_t> tokens;
    m_prompt_ids.clear();
    for (std::size_t i = 0; i < prompt_ids.size(); ++i)
    {
        for (std::size_t j = 0; j < m_session.size(); ++j)
        {
            if (m_session[j].id != prompt_ids[i]) { continue; }
            // <= keeps the same one-extra-step grace the token flow allows at
            // the budget edge; beyond it the K/V write would overrun the cache.
            if (m_session[j].num_tokens_generated <= m_session[j].max_tokens)
            {
                selected.push_back(j);
                tokens.push_back(last_token_ids[i]);
                m_prompt_ids.push_back(prompt_ids[i]);
            }
            break;
        }
    }
    if (tokens.empty()) { return {}; }

    // Step batch: clones of the selected prompts' metadata, in input order, each
    // carrying its KV slot and sequence position. The persistent m_batch entries
    // are advanced afterwards, exactly once per stepped prompt.
    auto step_batch = configs::batch_config::construct();
    for (auto j : selected) { step_batch.add(m_batch.prompt_at(j).clone()); }

    // Same buffer shaping as generate_next_token_batch: batched decode pads the
    // GEMM row count to the tile height, a lone request takes the GEMV path.
    if (tokens.size() > 1)
    {
        auto rows = ceil_divide(tokens.size(), 16) * 16;
        m_model->resize_for_next_token(rows);
    }
    else
    {
        m_model->resize_for_next_token();
    }

    auto [rows, cols] = m_model->get_next_logits(tokens, step_batch, m_logit_buffer);
    if (rows == 0) { return {}; }

    for (std::size_t k = 0; k < selected.size(); ++k)
    {
        const auto j               = selected[k];
        m_session[j].last_token_id = tokens[k];
        ++m_session[j].num_tokens_generated;
        m_batch.prompt_at(j).increment_sequence_number();
    }

    return configs::logits{ .data       = m_logit_buffer.data(),
                            .prompt_ids = m_prompt_ids.data(),
                            .rows       = rows,
                            .cols       = cols };
}

// ─────────────────────────────────────────────────────────────────────────────
// Batched inference
// ─────────────────────────────────────────────────────────────────────────────

auto kai_runtime::start_inference_batch(const configs::prompt_batch& batch) -> configs::batch_result
{
    // Every prompt is padded up to a cache-tile boundary so each one starts on a tile
    // edge in the packed stream. Without this the attention tiles of adjacent prompts
    // would straddle each other and the causal tile-skip logic could not be applied
    // per prompt. 32 is the floor even if the tile constant is smaller.
    const std::size_t pad_multiple =
        std::max<std::size_t>(32, model_planner::partition::core_tiling::sz_cache_k_col_tile);
    constexpr std::size_t pad_token_id = 0;

    std::size_t total_tokens = 0;
    for (std::size_t i = 0; i < batch.count; ++i) { total_tokens += batch.prompts[i].size; }

    m_inference_in_progress = true;

    LOG_INFO("Batch size: {}", batch.count);

    // Pass 1: reserve a KV-cache slot per prompt in the long-lived m_batch (the one
    // decode will use) and clamp each prompt's max_length against the *combined*
    // token count, since all prompts share one cache.
    std::vector<std::size_t> padded_size(batch.count);
    std::unordered_map<std::size_t, const configs::prompt*> prompts_by_id;
    std::unordered_map<std::size_t, std::size_t> max_length_by_id;
    for (std::size_t i = 0; i < batch.count; ++i)
    {
        const configs::prompt& prompt = batch.prompts[i];
        const std::size_t input_size  = prompt.size;
        padded_size[i]                = ceil_divide(input_size, pad_multiple) * pad_multiple;

        auto effective_max_length =
            m_model->validate_kv_cache(total_tokens, prompt.infer_params.max_length);
        prompts_by_id.emplace(prompt.prompt_id, &prompt);
        max_length_by_id.emplace(prompt.prompt_id, effective_max_length);

        m_batch.add(
            configs::prompt_metadata::construct(
                prompt.prompt_id,
                input_size,
                input_size - 1,
                0,
                input_size - 1,
                i, // KV-cache slot: fixed for this prompt's whole lifetime
                effective_max_length));
    }

    std::size_t total_padded = 0;
    for (std::size_t i = 0; i < batch.count; ++i) { total_padded += padded_size[i]; }

    // Pass 2: pack the prompts back-to-back into one token stream and describe it in a
    // second, prefill-only batch_config. This one carries stream offsets ([start,end]
    // within padded_tokens); m_batch above carries per-prompt spans for decode. They
    // deliberately differ -- do not collapse them.
    std::vector<std::size_t> padded_tokens;
    padded_tokens.reserve(total_padded);
    utils::bitmask padding_mask(total_padded);
    auto prefill_batch = configs::batch_config::construct();

    std::size_t offset = 0;
    for (std::size_t i = 0; i < batch.count; ++i)
    {
        const configs::prompt& prompt = batch.prompts[i];
        const std::size_t input_size  = prompt.size;

        padded_tokens.insert(padded_tokens.end(), prompt.tokens, prompt.tokens + input_size);
        padded_tokens.resize(offset + padded_size[i], pad_token_id);
        // Set bits mark real tokens; cleared bits are padding the model must ignore.
        for (std::size_t pos = offset; pos < offset + input_size; ++pos) { padding_mask.set(pos); }

        prefill_batch.add(
            configs::prompt_metadata::construct(
                prompt.prompt_id,
                input_size,
                input_size - 1,
                offset,
                offset + padded_size[i] - 1,
                i, // KV-cache slot (global, matches m_batch)
                max_length_by_id.at(prompt.prompt_id)));
        offset += padded_size[i];
    }

    batch_tokens first_tokens;
    if (!padded_tokens.empty())
    {
        first_tokens = m_model->forward_batch(padded_tokens, padding_mask, prefill_batch);
    }

    const std::size_t count = first_tokens.tokens.size();
    auto* out_prompt_ids    = new std::size_t[count];
    auto* out_tokens        = new std::size_t[count];
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto prompt_id      = first_tokens.prompt_ids[i];
        const auto first_token_id = first_tokens.tokens[i];
        const auto& prompt        = *prompts_by_id.at(prompt_id);

        m_session.push_back(
            response_session{ .id                   = prompt_id,
                              .input_size           = prompt.size,
                              .num_tokens_generated = 1,
                              .max_tokens           = max_length_by_id.at(prompt_id),
                              .eos_enabled          = prompt.infer_params.eos_enabled,
                              .last_token_id        = first_token_id });
        out_prompt_ids[i] = prompt_id;
        out_tokens[i]     = first_token_id;

        // Account for the token prefill just produced, so the first decode step writes
        // its K/V one past the prompt.
        m_batch.prompt_at(i).increment_sequence_number();
    }

    return configs::batch_result{ .prompt_ids = out_prompt_ids,
                                  .tokens     = out_tokens,
                                  .count      = count };
}

auto kai_runtime::generate_next_token_batch() -> configs::batch_result
{
    if (!m_inference_in_progress)
    {
        return configs::batch_result{ .prompt_ids = nullptr, .tokens = nullptr, .count = 0 };
    }

    if (m_model != nullptr)
    {
        // Batched decode packs one row per active prompt into the GEMM, so the row
        // count is padded to the tile height (16). A lone session takes the dedicated
        // single-token kernel path instead -- the two are not interchangeable.
        if (m_session.size() > 1)
        {
            auto rows = ceil_divide(m_session.size(), 16) * 16;
            m_model->resize_for_next_token(rows);
        }
        else
        {
            m_model->resize_for_next_token();
        }

        std::vector<std::size_t> input_token_ids;
        input_token_ids.reserve(m_session.size());
        for (auto& session : m_session) { input_token_ids.emplace_back(session.last_token_id); }

        // Contract: forward_next_batch returns exactly one token per active session,
        // in session order -- so index i lines up with m_session[i] below.
        auto next_token_ids = m_model->forward_next_batch(input_token_ids, m_batch);

        const std::size_t count = next_token_ids.tokens.size();
        auto* out_prompt_ids    = new std::size_t[count];
        auto* out_tokens        = new std::size_t[count];
        for (std::size_t i = 0; i < count; ++i)
        {
            m_session[i].last_token_id = next_token_ids.tokens[i];
            ++m_session[i].num_tokens_generated;
            out_prompt_ids[i] = next_token_ids.prompt_ids[i];
            out_tokens[i]     = next_token_ids.tokens[i];
        }

        // Drain finished sessions. Erasing from both m_session and m_batch keeps the
        // two index-aligned, which the loop above relies on. Only advance i when the
        // session survives -- an erase shifts the next one into the current slot.
        std::size_t i = 0;
        while (i < m_session.size())
        {
            if (!p_session_has_next_token(m_session[i]))
            {
                m_batch.remove(m_session[i].id);
                m_session.erase(m_session.begin() + static_cast<std::ptrdiff_t>(i));
            }
            else
            {
                m_batch.prompt_at(i).increment_sequence_number();
                i++;
            }
        }

        return configs::batch_result{ .prompt_ids = out_prompt_ids,
                                      .tokens     = out_tokens,
                                      .count      = count };
    }

    if (m_model_audio != nullptr)
    {
        // Audio has no batched decode kernel; step the single session and report it
        // through the batch-shaped result so callers can share one drain loop.
        m_model_audio->resize_for_next_token();
        auto next_token_id = m_model_audio->forward_next(m_session[0].last_token_id, m_batch);
        m_session[0].last_token_id = next_token_id;
        ++m_session[0].num_tokens_generated;

        auto* out_prompt_ids = new std::size_t[1];
        auto* out_tokens     = new std::size_t[1];
        out_prompt_ids[0]    = m_session[0].id;
        out_tokens[0]        = next_token_id;
        return configs::batch_result{ .prompt_ids = out_prompt_ids,
                                      .tokens     = out_tokens,
                                      .count      = 1 };
    }

    // Vision/MLP have no decode step at all.
    return configs::batch_result{ .prompt_ids = nullptr, .tokens = nullptr, .count = 0 };
}

// ─────────────────────────────────────────────────────────────────────────────
// Teardown
// ─────────────────────────────────────────────────────────────────────────────

auto kai_runtime::end_inference() -> bool
{
    m_inference_in_progress = false;
    // Reset only clears per-prompt state; the weights stay resident so the next
    // prompt does not pay for load_model again.
    if (m_model != nullptr) { m_model->reset(); }
    if (m_model_vision != nullptr) { m_model_vision->reset(); }
    if (m_model_mlp != nullptr) { m_model_mlp->reset(); }
    if (m_model_audio != nullptr) { m_model_audio->reset(); }
    m_batch.reset();
    m_session.clear();
    return true;
}