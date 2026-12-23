#pragma once

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "inference_params.hpp"
#include "logits_params.hpp"
#include "model_interface.hpp"

#include "models/Flan_T5/hf_weight_loader.hpp"
#include "models/Flan_T5/transformer.hpp"
#include "models/Llama-3.1-8B/hf_weight_loader.hpp"
#include "models/Llama-3.1-8B/hf_weights.hpp"
#include "models/Llama-3.1-8B/transformer.hpp"

#include "models/Llama-3.2-3B/hf_weight_loader.hpp"
#include "models/Llama-3.2-3B/hf_weights.hpp"
#include "models/Llama-3.2-3B/transformer.hpp"

#include "models/bert_base/hf_weights.hpp"
#include "models/bert_base/hf_weights_loader.hpp"
#include "models/bert_base/transformer.hpp"

#include "models/falcon3_1B/hf_weight_loader.hpp"
#include "models/falcon3_1B/hf_weights.hpp"
#include "models/falcon3_1B/transformer.hpp"

#include "models/gemma2_2b_it/hf_weight_loader.hpp"
#include "models/gemma2_2b_it/hf_weights.hpp"
#include "models/gemma2_2b_it/transformer.hpp"

#include "models/gemma3-1B/hf_weight_loader.hpp"
#include "models/gemma3-1B/hf_weights.hpp"
#include "models/gemma3-1B/transformer.hpp"

#include "models/mistral-7b/hf_weight_loader.hpp"
#include "models/mistral-7b/hf_weights.hpp"
#include "models/mistral-7b/transformer.hpp"

#include "models/phi-4/decoder_weights.hpp"
#include "models/phi-4/hf_weight_loader.hpp"
#include "models/phi-4/hf_weights.hpp"
#include "models/phi-4/transformer.hpp"

#include "models/phi3_mini_128k_instruct/decoder_weights.hpp"
#include "models/phi3_mini_128k_instruct/hf_weight_loader.hpp"
#include "models/phi3_mini_128k_instruct/hf_weights.hpp"
#include "models/phi3_mini_128k_instruct/transformer.hpp"

#include "models/qwen2.5-1.5B/hf_weight_loader.hpp"
#include "models/qwen2.5-1.5B/hf_weights.hpp"
#include "models/qwen2.5-1.5B/transformer.hpp"
#include "models/qwen2.5-1.5B/transformer_repeat_penalty.hpp"

#include "models/qwen3/hf_weight_loader.hpp"
#include "models/qwen3/hf_weights.hpp"
#include "models/qwen3/transformer.hpp"

#include "models/smollm/hf_weight_loader.hpp"
#include "models/smollm/hf_weights.hpp"
#include "models/smollm/transformer.hpp"

#include "models/tinyllama-chat/hf_weight_loader.hpp"
#include "models/tinyllama-chat/hf_weights.hpp"
#include "models/tinyllama-chat/transformer.hpp"

#include "models/allMiniLM/hf_weights.hpp"
#include "models/allMiniLM/hf_weights_loader.hpp"
#include "models/allMiniLM/transformer.hpp"

#include "models/Llama-3.2-1B/hf_weight_loader.hpp"
#include "models/Llama-3.2-1B/hf_weights.hpp"
#include "models/Llama-3.2-1B/transformer.hpp"
#include "models/vit_base_patch_16_224/hf_weight_loader.hpp"
#include "models/vit_base_patch_16_224/hf_weights.hpp"
#include "models/vit_base_patch_16_224/transformer.hpp"
#include "models/vit_huge_patch_14_224/hf_weight_loader.hpp"
#include "models/vit_huge_patch_14_224/hf_weights.hpp"
#include "models/vit_huge_patch_14_224/transformer.hpp"
#include "models/whisper/hf_weight_loader.hpp"
#include "models/whisper/hf_weights.hpp"
#include "models/whisper/transformer.hpp"

#include <cstddef>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adapter_detail {

    using tensor_map_t = std::unordered_map<std::string, safe_tensor::tensor>;

    // ---- forward policies --------------------------------------------------
    struct forward_direct
    {
        template <typename T, typename... Args>
        static auto forward(T& t, Args&&... args) -> std::size_t
        {
            return t.forward(std::forward<Args>(args)...);
        }
        template <typename T, typename... Args>
        static auto forward_next(T& t, Args&&... args) -> std::size_t
        {
            return t.forward_next(std::forward<Args>(args)...);
        }
    };

    // Transformers whose forward()/forward_next() return std::expected.
    struct forward_expected
    {
        template <typename T, typename... Args>
        static auto forward(T& t, Args&&... args) -> std::size_t
        {
            return *t.forward(std::forward<Args>(args)...);
        }
        template <typename T, typename... Args>
        static auto forward_next(T& t, Args&&... args) -> std::size_t
        {
            return *t.forward_next(std::forward<Args>(args)...);
        }
    };

    // ---- EOS policies ------------------------------------------------------
    struct eos_from_transformer
    {
        template <typename T>
        static auto is_eos(T& t, const configs::model_config&, std::size_t token_id) -> bool
        {
            return t.is_eos(token_id);
        }
    };

    struct eos_from_config
    {
        template <typename T>
        static auto is_eos(T&, const configs::model_config& cfg, std::size_t token_id) -> bool
        {
            return cfg.eos_ids().contains(token_id);
        }
    };

    // ---- CRTP-style base ---------------------------------------------------
    template <
        typename Transformer,
        typename ForwardPolicy = forward_direct,
        typename EosPolicy     = eos_from_transformer>
    class model_adapter_base : public i_model
    {
    public:
        model_adapter_base(Transformer t, configs::model_config cfg)
            : m_transformer(std::move(t)), m_config(std::move(cfg))
        {
        }

        auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool override
        {
            return m_transformer.validate_input_size(token_ids);
        }

        auto validate_kv_cache(std::size_t prompt_size, std::size_t requested_max_length) const
            -> std::size_t override
        {
            return m_transformer.validate_kv_cache(prompt_size, requested_max_length);
        }

        auto forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
            -> std::size_t override
        {
            return ForwardPolicy::forward(m_transformer, tokens, batch);
        }

        auto forward_batch(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch) -> batch_tokens override
        {
            if constexpr (requires {
                              m_transformer.forward_batch(padded_tokens, padding_mask, batch);
                          })
            {
                batch_tokens result;
                for (const auto& token_result :
                     m_transformer.forward_batch(padded_tokens, padding_mask, batch))
                {
                    result.prompt_ids.push_back(token_result.prompt_id);
                    result.tokens.push_back(token_result.token);
                }
                return result;
            }
            else
            {
                // Transformer has no batched prefill yet: prefill each prompt's
                // unpadded slice independently.
                batch_tokens result;
                for (auto& prompt : batch.prompts())
                {
                    const std::vector<std::size_t> prompt_tokens(
                        padded_tokens.begin() + prompt.start_index(),
                        padded_tokens.begin() + prompt.start_index() + prompt.input_size());
                    result.tokens.push_back(
                        ForwardPolicy::forward(m_transformer, prompt_tokens, batch));
                    result.prompt_ids.push_back(prompt.prompt_id());
                }
                return result;
            }
        }

        auto forward_next(std::size_t token_id, configs::batch_config& batch)
            -> std::size_t override
        {
            return ForwardPolicy::forward_next(m_transformer, token_id, batch);
        }

        auto
        forward_next_batch(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
            -> batch_tokens override
        {
            if constexpr (requires { m_transformer.forward_next_batch(tokens, batch); })
            {
                batch_tokens result;
                for (const auto& token_result : m_transformer.forward_next_batch(tokens, batch))
                {
                    result.prompt_ids.push_back(token_result.prompt_id);
                    result.tokens.push_back(token_result.token);
                }
                return result;
            }
            else
            {
                // Transformer has no batched prefill yet: prefill each prompt's
                // unpadded slice independently.
                batch_tokens result;
                for (auto& prompt : batch.prompts())
                {
                    result.tokens.push_back(ForwardPolicy::forward(m_transformer, tokens, batch));
                    result.prompt_ids.push_back(prompt.prompt_id());
                }
                return result;
            }
        }

        void resize_for_next_token(std::size_t rows = 1) override
        {
            // Only batched-decode transformers honor a row count; the rest keep
            // their single-row resize.
            if constexpr (requires { m_transformer.resize_for_next_token(rows); })
            {
                m_transformer.resize_for_next_token(rows);
            }
            else
            {
                m_transformer.resize_for_next_token();
            }
        }

        auto is_eos(std::size_t token_id) -> bool override
        {
            return EosPolicy::is_eos(m_transformer, m_config, token_id);
        }

        auto eos_token() const -> std::size_t override { return m_transformer.eos_token(); }

        void reset() override { m_transformer.reset(); }

        auto get_logits(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
            -> basic::matrix<float, row_major> override
        {
            if constexpr (requires { m_transformer.get_logits(tokens, batch); })
            {
                return m_transformer.get_logits(tokens, batch);
            }
            else
            {
                // Transformer only has the batched scoring entry point; use
                // get_logits_batch instead.
                return std::move(
                    *basic::matrix<float, row_major>::construct_from(std::vector<float>{}, 0, 0));
            }
        }

        auto get_logits_batch(
            const std::vector<std::size_t>& padded_tokens,
            const utils::bitmask& padding_mask,
            configs::batch_config& batch) -> basic::matrix<float, row_major> override
        {
            if constexpr (requires {
                              m_transformer.get_logits(padded_tokens, padding_mask, batch);
                          })
            {
                return m_transformer.get_logits(padded_tokens, padding_mask, batch);
            }
            else
            {
                return i_model::get_logits_batch(padded_tokens, padding_mask, batch);
            }
        }

        auto get_next_logits(
            const std::vector<std::size_t>& tokens,
            configs::batch_config& batch,
            std::vector<float>& out) -> std::pair<std::size_t, std::size_t> override
        {
            if constexpr (requires { m_transformer.get_next_logits(tokens, batch, out); })
            {
                return m_transformer.get_next_logits(tokens, batch, out);
            }
            else
            {
                return { 0, 0 };
            }
        }

    protected:
        Transformer m_transformer;
        configs::model_config m_config;
    };

    template <typename Transformer>
    class model_adapter_vision : public i_model_vision
    {
    public:
        model_adapter_vision(Transformer t, configs::model_config cfg)
            : m_transformer(std::move(t)), m_config(std::move(cfg))
        {
        }
        auto validate_input_size(const std::vector<float>& token_ids) const -> bool override
        {
            return m_transformer.validate_input_size(token_ids);
        }
        auto forward(const std::vector<float>& tokens, configs::batch_config& batch)
            -> configs::prediction override
        {
            return m_transformer.forward(tokens, batch);
        }

        void reset() override { m_transformer.reset(); }

        auto get_logits(const std::vector<float>& tokens, configs::batch_config& batch)
            -> basic::matrix<float, row_major> override
        {
            return m_transformer.get_logits(tokens, batch);
        }

    protected:
        Transformer m_transformer;
        configs::model_config m_config;
    };

    template <typename Transformer>
    class model_adapter_base_mlp : public i_model_mlp
    {
    public:
        model_adapter_base_mlp(Transformer t, configs::model_config cfg)
            : m_transformer(std::move(t)), m_config(std::move(cfg))
        {
        }
        auto validate_input_size(const std::vector<std::size_t>& token_ids) const -> bool override
        {
            return m_transformer.validate_input_size(token_ids);
        }
        auto forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
            -> std::vector<std::size_t> override
        {
            return m_transformer.forward(tokens, batch);
        }

        auto get_logits(const std::vector<std::size_t>& tokens, configs::batch_config& batch)
            -> basic::matrix<float, row_major> override
        {
            return m_transformer.get_logits(tokens, batch);
        }

        void reset() override { m_transformer.reset(); }

    protected:
        Transformer m_transformer;
        configs::model_config m_config;
    };

    template <
        typename Transformer,
        typename ForwardPolicy = forward_direct,
        typename EosPolicy     = eos_from_transformer>
    class model_adapter_base_audio : public i_model_audio
    {
    public:
        model_adapter_base_audio(Transformer t, configs::model_config cfg)
            : m_transformer(std::move(t)), m_config(std::move(cfg))
        {
        }

        auto validate_input_size(const std::vector<float>& token_ids) const -> bool override
        {
            return m_transformer.validate_input_size(token_ids);
        }

        auto validate_kv_cache(std::size_t requested_max_length) const -> std::size_t override
        {
            return m_transformer.validate_kv_cache(requested_max_length);
        }
        auto forward(const std::vector<float>& tokens, configs::batch_config& batch)
            -> std::size_t override
        {
            return ForwardPolicy::forward(m_transformer, tokens, batch);
        }

        auto forward_next(std::size_t token_id, configs::batch_config& batch)
            -> std::size_t override
        {
            return ForwardPolicy::forward_next(m_transformer, token_id, batch);
        }

        void resize_for_next_token() override { m_transformer.resize_for_next_token(); }

        auto is_eos(std::size_t token_id) -> bool override
        {
            return EosPolicy::is_eos(m_transformer, m_config, token_id);
        }

        auto eos_token() const -> std::size_t override { return m_transformer.eos_token(); }

        void reset() override { m_transformer.reset(); }

        auto get_logits(const std::vector<float>& tokens, configs::batch_config& batch)
            -> basic::matrix<float, row_major> override
        {
            return m_transformer.get_logits(tokens, batch);
        }

    protected:
        Transformer m_transformer;
        configs::model_config m_config;
    };

    // ---- shared load helpers -----------------------------------------------
    // Standard load: load weights, validate, construct transformer, wrap.
    // `load_fn` is a closure that invokes the right hf_load_weights overload;
    // we use a closure instead of unqualified ADL because the loaders live in
    // inconsistent namespaces across the model headers.
    template <typename Adapter, typename Transformer, typename Weights, typename LoadFn>
    auto load_standard(configs::model_config& cfg, std::string_view name, LoadFn load_fn)
        -> std::unique_ptr<i_model>
    {
        Weights weights{};
        auto result = load_fn(weights);
        if (!result)
        {
            std::println("{} weight load failed: {}", name, result.error().message());
            return nullptr;
        }
        if (!weights.is_valid())
        {
            std::println("{} weights invalid", name);
            return nullptr;
        }
        std::println("{} safetensor loaded", name);
        std::println("Head dim {}", cfg.dk());
        auto t = Transformer::construct(cfg, std::move(weights));
        if (!t)
        {
            std::println("{} transformer construction failed: {}", name, t.error().message());
            return nullptr;
        }
        std::println("{} transformer constructed", name);
        return std::make_unique<Adapter>(std::move(*t), cfg.clone());
    }

    template <typename Adapter, typename Transformer, typename Weights, typename LoadFn>
    auto load_standard_vision(configs::model_config& cfg, std::string_view name, LoadFn load_fn)
        -> std::unique_ptr<i_model_vision>
    {
        Weights weights{};
        auto result = load_fn(weights);
        if (!result)
        {
            std::println("{} weight load failed: {}", name, result.error().message());
            return nullptr;
        }
        if (!weights.is_valid())
        {
            std::println("{} weights invalid", name);
            return nullptr;
        }
        std::println("{} safetensor loaded", name);
        std::println("Head dim {}", cfg.dk());
        auto t = Transformer::construct(cfg, std::move(weights));
        if (!t)
        {
            std::println("{} transformer construction failed: {}", name, t.error().message());
            return nullptr;
        }
        std::println("{} transformer constructed", name);
        return std::make_unique<Adapter>(std::move(*t), cfg.clone());
    }

    template <typename Adapter, typename Transformer, typename Weights, typename LoadFn>
    auto load_standard_mlp(configs::model_config& cfg, std::string_view name, LoadFn load_fn)
        -> std::unique_ptr<i_model_mlp>
    {
        Weights weights{};
        auto result = load_fn(weights);
        if (!result)
        {
            std::println("{} weight load failed: {}", name, result.error().message());
            return nullptr;
        }
        if (!weights.is_valid())
        {
            std::println("{} weights invalid", name);
            return nullptr;
        }
        std::println("{} safetensor loaded", name);
        std::println("Head dim {}", cfg.dk());
        auto t = Transformer::construct(cfg, std::move(weights));
        if (!t)
        {
            std::println("{} transformer construction failed: {}", name, t.error().message());
            return nullptr;
        }
        std::println("{} transformer constructed", name);
        return std::make_unique<Adapter>(std::move(*t), cfg.clone());
    }

    template <typename Adapter, typename Transformer, typename Weights, typename LoadFn>
    auto load_standard_audio(configs::model_config& cfg, std::string_view name, LoadFn load_fn)
        -> std::unique_ptr<i_model_audio>
    {
        Weights weights{};
        auto result = load_fn(weights);
        if (!result)
        {
            std::println("{} weight load failed: {}", name, result.error().message());
            return nullptr;
        }
        if (!weights.is_valid())
        {
            std::println("{} weights invalid", name);
            return nullptr;
        }
        std::println("{} safetensor loaded", name);
        std::println("Head dim {}", cfg.dk());
        auto t = Transformer::construct(cfg, std::move(weights));
        if (!t)
        {
            std::println("{} transformer construction failed: {}", name, t.error().message());
            return nullptr;
        }
        std::println("{} transformer constructed", name);
        auto adapter = std::make_unique<Adapter>(std::move(*t), cfg.clone());
        std::println("adapter constructed");
        return adapter;
    }

    // Phi-style load: weights are constructed sized by num_blocks, then an
    // intermediate decoder_weights step before the transformer.
    template <
        typename Adapter,
        typename Transformer,
        typename Weights,
        typename DecoderWeights,
        typename LoadFn>
    auto
    load_with_decoder_weights(configs::model_config& cfg, std::string_view name, LoadFn load_fn)
        -> std::unique_ptr<i_model>
    {
        Weights weights(cfg.num_blocks());
        auto result = load_fn(weights);
        if (!result)
        {
            std::println("{} weight load failed: {}", name, result.error().message());
            return nullptr;
        }
        if (!weights.is_valid())
        {
            std::println("{} weights invalid", name);
            return nullptr;
        }

        auto decoder = *DecoderWeights::construct(std::move(weights), cfg);
        auto t       = Transformer::construct(cfg, std::move(decoder));
        if (!t)
        {
            std::println("{} transformer construction failed: {}", name, t.error().message());
            return nullptr;
        }
        return std::make_unique<Adapter>(std::move(*t), cfg.clone());
    }

} // namespace adapter_detail

// ---------------------------------------------------------------------------
// Qwen 2.5
// ---------------------------------------------------------------------------
class qwen_adapter final : public adapter_detail::model_adapter_base<model::qwen::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::
            load_standard<qwen_adapter, model::qwen::transformer, model::qwen::hf_weights>(
                cfg,
                "Qwen",
                [&](auto& w)
                {
                    return hf_load_weights(tensors, w, num_layers);
                });
    }
};

// ---------------------------------------------------------------------------
// Qwen 2.5 with repetition penalty
// ---------------------------------------------------------------------------
class qwen_repeatition_penalty_adapter final
    : public adapter_detail::model_adapter_base<model::qwen::transformer_r_penalty>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            qwen_repeatition_penalty_adapter,
            model::qwen::transformer_r_penalty,
            model::qwen::hf_weights>(
            cfg,
            "Qwen (repetition penalty)",
            [&](auto& w)
            {
                return hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// Llama 3.1
// ---------------------------------------------------------------------------
class llama_adapter final : public adapter_detail::model_adapter_base<
                                model::llama::transformer,
                                adapter_detail::forward_direct,
                                adapter_detail::eos_from_config>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::
            load_standard<llama_adapter, model::llama::transformer, model::llama::hf_weights>(
                cfg,
                "Llama",
                [&](auto& w)
                {
                    return hf_load_weights(tensors, w, num_layers);
                });
    }
};

// ---------------------------------------------------------------------------
// SmolLM
// ---------------------------------------------------------------------------
class smollm_adapter final : public adapter_detail::model_adapter_base<model::smollm::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(configs::model_config& cfg, const adapter_detail::tensor_map_t& tensors)
        -> std::unique_ptr<i_model>
    {
        return adapter_detail::
            load_standard<smollm_adapter, model::smollm::transformer, model::smollm::hf_weights>(
                cfg,
                "Smollm",
                [&](auto& w)
                {
                    return load_weights(tensors, w);
                });
    }
};

// ---------------------------------------------------------------------------
// Falcon3 1B
// ---------------------------------------------------------------------------
class falcon3_adapter final : public adapter_detail::model_adapter_base<model::falcon3::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::
            load_standard<falcon3_adapter, model::falcon3::transformer, model::falcon3::hf_weights>(
                cfg,
                "Falcon3",
                [&](auto& w)
                {
                    return hf_load_weights(tensors, w, num_layers);
                });
    }
};

// ---------------------------------------------------------------------------
// Mistral 7B
// ---------------------------------------------------------------------------
class mistral_adapter final
    : public adapter_detail::model_adapter_base<model::mistral_7b::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            mistral_adapter,
            model::mistral_7b::transformer,
            model::mistral_7b::hf_weights>(
            cfg,
            "Mistral",
            [&](auto& w)
            {
                return mistral_7b::hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// Gemma2 2B IT
// ---------------------------------------------------------------------------
class gemma2_2b_it_adapter final
    : public adapter_detail::model_adapter_base<model::gemma2_2b_it::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            gemma2_2b_it_adapter,
            model::gemma2_2b_it::transformer,
            model::gemma2_2b_it::hf_weights>(
            cfg,
            "Gemma2-2B-IT",
            [&](auto& w)
            {
                return gemma2_2b_it::hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// TinyLlama chat
// ---------------------------------------------------------------------------
class tinyllama_adapter final
    : public adapter_detail::model_adapter_base<model::tinyllama_chat::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            tinyllama_adapter,
            model::tinyllama_chat::transformer,
            model::tinyllama_chat::hf_weights>(
            cfg,
            "Tinyllama",
            [&](auto& w)
            {
                return hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// Phi-3 mini 128k instruct
// ---------------------------------------------------------------------------
class phi3_adapter final : public adapter_detail::model_adapter_base<
                               model::phi3_mini_128k_instruct::transformer,
                               adapter_detail::forward_expected>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(configs::model_config& cfg, const adapter_detail::tensor_map_t& tensors)
        -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_with_decoder_weights<
            phi3_adapter,
            model::phi3_mini_128k_instruct::transformer,
            model::phi3_mini_128k_instruct::hf_weights,
            model::phi3_mini_128k_instruct::decoder_weights>(
            cfg,
            "Phi3",
            [&](auto& w)
            {
                return model::phi3_mini_128k_instruct::load_hf_weights(tensors, w);
            });
    }
};

// ---------------------------------------------------------------------------
// Phi-4 mini instruct
// ---------------------------------------------------------------------------
class phi4_adapter final
    : public adapter_detail::model_adapter_base<model::phi4_mini_instruct::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(configs::model_config& cfg, const adapter_detail::tensor_map_t& tensors)
        -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_with_decoder_weights<
            phi4_adapter,
            model::phi4_mini_instruct::transformer,
            model::phi4_mini_instruct::hf_weights,
            model::phi4_mini_instruct::decoder_weights>(
            cfg,
            "Phi4",
            [&](auto& w)
            {
                return model::phi4_mini_instruct::load_hf_weights(tensors, w);
            });
    }
};

// ---------------------------------------------------------------------------
// Gemma3 1B
// ---------------------------------------------------------------------------
class gemma3_adapter final
    : public adapter_detail::model_adapter_base<model::gemma3_1b_it::transformer>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            gemma3_adapter,
            model::gemma3_1b_it::transformer,
            model::gemma3_1b_it::hf_weights>(
            cfg,
            "Gemma3",
            [&](auto& w)
            {
                return hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// Qwen 3
// ---------------------------------------------------------------------------
class qwen3_adapter final : public adapter_detail::model_adapter_base<
                                model::qwen3::transformer,
                                adapter_detail::forward_direct,
                                adapter_detail::eos_from_config>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::
            load_standard<qwen3_adapter, model::qwen3::transformer, model::qwen3::hf_weights>(
                cfg,
                "Qwen3",
                [&](auto& w)
                {
                    return hf_load_weights(tensors, w, num_layers);
                });
    }
};

// ---------------------------------------------------------------------------
// Llama 3.2 3B
// ---------------------------------------------------------------------------
class llama_3_2_3B_adapter final : public adapter_detail::model_adapter_base<
                                       model::llama_3_2_3B::transformer,
                                       adapter_detail::forward_direct,
                                       adapter_detail::eos_from_config>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            llama_3_2_3B_adapter,
            model::llama_3_2_3B::transformer,
            model::llama_3_2_3B::hf_weights>(
            cfg,
            "Llama-3.2-3B",
            [&](auto& w)
            {
                return hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// Llama 3.2-1B adapter
// ---------------------------------------------------------------------------
class llama_3_2_1B_adapter final : public adapter_detail::model_adapter_base<
                                       model::llama3_2::transformer,
                                       adapter_detail::forward_direct,
                                       adapter_detail::eos_from_config>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::load_standard<
            llama_3_2_1B_adapter,
            model::llama3_2::transformer,
            model::llama3_2::hf_weights>(
            cfg,
            "Llama-3.2-1B",
            [&](auto& w)
            {
                return model::llama3_2::hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// Llama 3.2-1B adapter
// ---------------------------------------------------------------------------
class flan_t5_adapter final : public adapter_detail::model_adapter_base<
                                  model::Flan_T5::transformer,
                                  adapter_detail::forward_direct,
                                  adapter_detail::eos_from_config>
{
public:
    using model_adapter_base::model_adapter_base;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model>
    {
        return adapter_detail::
            load_standard<flan_t5_adapter, model::Flan_T5::transformer, model::Flan_T5::hf_weights>(
                cfg,
                "Flan_T5",
                [&](auto& w)
                {
                    return model::Flan_T5::hf_load_weights(tensors, w, cfg);
                });
    }
};

// ---------------------------------------------------------------------------
// VIT adapter
// ---------------------------------------------------------------------------
class VIT_adapter final : public adapter_detail::model_adapter_vision<model::vit_base::transformer>
{
public:
    using model_adapter_vision::model_adapter_vision;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model_vision>
    {
        return adapter_detail::load_standard_vision<
            VIT_adapter,
            model::vit_base::transformer,
            model::vit_base::hf_weights>(
            cfg,
            "VIT base",
            [&](auto& w)
            {
                return model::vit_base::hf_load_weights(tensors, w, num_layers);
            });
    }
};

class VIT_huge_adapter final
    : public adapter_detail::model_adapter_vision<model::vit_huge::transformer>
{
public:
    using model_adapter_vision::model_adapter_vision;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model_vision>
    {
        return adapter_detail::load_standard_vision<
            VIT_huge_adapter,
            model::vit_huge::transformer,
            model::vit_huge::hf_weights>(
            cfg,
            "VIT huge",
            [&](auto& w)
            {
                return model::vit_huge::hf_load_weights(tensors, w, num_layers);
            });
    }
};

// ---------------------------------------------------------------------------
// BERT base uncased
// ---------------------------------------------------------------------------
class bert_adapter final : public adapter_detail::model_adapter_base_mlp<model::bert::transformer>
{
public:
    using model_adapter_base_mlp::model_adapter_base_mlp;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model_mlp>
    {
        return adapter_detail::
            load_standard_mlp<bert_adapter, model::bert::transformer, model::bert::hf_weights>(
                cfg,
                "BERT",
                [&](auto& w)
                {
                    return hf_load_weights(tensors, w, num_layers);
                });
    }
};

// ---------------------------------------------------------------------------
// Whisper
// ---------------------------------------------------------------------------
class whisper_adapter final
    : public adapter_detail::model_adapter_base_audio<model::whisper::transformer>
{
public:
    using model_adapter_base_audio::model_adapter_base_audio;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model_audio>
    {
        return adapter_detail::load_standard_audio<
            whisper_adapter,
            model::whisper::transformer,
            model::whisper::hf_weights>(
            cfg,
            "Whisper",
            [&](auto& w)
            {
                return model::whisper::hf_load_weights(tensors, w, cfg);
            });
    }
};

// ---------------------------------------------------------------------------
// AllMiniLM
// ---------------------------------------------------------------------------
class allMiniLM_adapter final
    : public adapter_detail::model_adapter_base_mlp<model::allMiniLM::transformer>
{
public:
    using model_adapter_base_mlp::model_adapter_base_mlp;

    static auto load(
        configs::model_config& cfg,
        const adapter_detail::tensor_map_t& tensors,
        std::size_t num_layers) -> std::unique_ptr<i_model_mlp>
    {
        return adapter_detail::load_standard_mlp<
            allMiniLM_adapter,
            model::allMiniLM::transformer,
            model::allMiniLM::hf_weights>(
            cfg,
            "AllMiniLM",
            [&](auto& w)
            {
                return hf_load_weights(tensors, w, num_layers);
            });
    }
};
