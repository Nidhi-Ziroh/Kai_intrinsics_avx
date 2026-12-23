#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace configs {
    class rope_scaling
    {
    public:
        rope_scaling() noexcept = default;
        explicit rope_scaling(std::string rope_type) noexcept
            : m_rope_type(std::move(rope_type))
        {
        }

        virtual ~rope_scaling()                                  = default;
        rope_scaling(const rope_scaling&)                        = default;
        rope_scaling(rope_scaling&&) noexcept                    = default;
        auto operator=(const rope_scaling&) -> rope_scaling&     = default;
        auto operator=(rope_scaling&&) noexcept -> rope_scaling& = default;

        auto rope_type() const -> std::string { return m_rope_type; }

    private:
        std::string m_rope_type;
    };

    struct rope_scaling_llama3 : rope_scaling
    {
        float factor{};
        float low_freq_factor{};
        float high_freq_factor{};
        std::size_t original_max_position_embeddings{};
    };

    struct rope_scaling_long_rope : rope_scaling
    {
        std::unique_ptr<float> long_factor;
        std::unique_ptr<float> short_factor;
    };

    /**
     * @brief  Model parameters mapping from Hugging face.
     *
     */
    struct model_params
    {
        std::size_t context_length;
        const char* hidden_activation;
        std::size_t hidden_size;
        std::size_t intermediate_size;
        std::size_t max_position_embeddings;
        std::size_t original_max_position_embeddings;
        std::size_t num_attention_heads;
        bool attention_bias;
        std::size_t max_window_layers;
        std::size_t sliding_window;
        bool use_sliding_window;
        bool mlp_bias;
        std::size_t num_hidden_layers;
        std::size_t num_key_value_heads;
        std::size_t head_dim;
        float rms_norm_eps;
        std::unique_ptr<rope_scaling> rope_scaling;
        float rope_theta;
        const char* dtype;
        bool tie_word_embeddings;
        std::size_t vocab_size;
        float partial_rotary_factor;
        bool qk_layernorm;
        const char* model_name;
        std::int32_t bos_token_id;
        std::size_t* eos_token_ids;
        std::size_t eos_token_size;
        std::size_t image_size;
        std::size_t patch_size;
        std::size_t num_channels;
        std::size_t decoder_start_token_id;
        std::size_t num_mel_bins;
        std::size_t encoder_blocks;

        void clear()
        {
            delete[] eos_token_ids;
            eos_token_ids = nullptr;
        }
    };
} // namespace configs