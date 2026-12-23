#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

namespace configs {
    class model_config
    {
    public:
        ~model_config()                                              = default;
        model_config(model_config&& src) noexcept                    = default;
        auto operator=(model_config&& src) noexcept -> model_config& = default;

        static auto construct(
            std::size_t context_len,
            std::size_t vector_dim,
            std::size_t num_heads,
            std::size_t num_kv_heads,
            std::size_t head_dim,
            std::size_t decoder_blocks,
            float rms_norm_eps,
            float rope_theta,
            std::size_t inner_dim,
            std::size_t vocab_len,
            std::string model_name,
            std::unordered_set<std::size_t> eos_ids,
            std::optional<std::size_t> group_norm_groups      = std::nullopt,
            std::optional<float> partial_rotary_factor        = std::nullopt,
            std::optional<std::size_t> sliding_window_size    = std::nullopt,
            std::optional<std::size_t> image_size             = std::nullopt,
            std::optional<std::size_t> patch_size             = std::nullopt,
            std::optional<std::size_t> num_channels           = std::nullopt,
            std::optional<std::size_t> decoder_start_token_id = std::nullopt,
            std::optional<std::size_t> num_mel_bins           = std::nullopt,
            std::optional<std::size_t> encoder_blocks = std::nullopt) noexcept -> model_config;

        auto clone() const noexcept -> model_config;

        auto context_len() /***/ const noexcept -> std::size_t { return m_context_len; }
        auto vector_dim() /****/ const noexcept -> std::size_t { return m_vector_dim; }
        auto num_heads() /*****/ const noexcept -> std::size_t { return m_num_heads; }
        auto num_kv_heads() /**/ const noexcept -> std::size_t { return m_num_kv_heads; }
        auto num_blocks() /****/ const noexcept -> std::size_t { return m_num_blocks; }
        auto dk() /************/ const noexcept -> std::size_t { return m_dk; }
        auto set_dk(std::size_t dk) noexcept -> void { m_dk = dk; }
        auto rms_norm_eps() /*****/ const noexcept -> float { return m_rms_norm_eps; }
        auto rope_theta() /*****/ const noexcept -> float { return m_rope_theta; }
        auto inner_dim() /*****/ const noexcept -> std::size_t { return m_inner_dim; }
        auto vocab_len() /*****/ const noexcept -> std::size_t { return m_vocab_len; }
        auto model_name() /****/ const noexcept -> std::string { return m_model_name; }
        auto window_size() const noexcept -> std::size_t { return m_sliding_window_size.value(); }
        auto group_norm_groups() const noexcept -> std::optional<std::size_t>
        {
            return m_group_norm_groups;
        }

        auto eos_ids() const noexcept -> const std::unordered_set<std::size_t>&
        {
            return m_eos_ids;
        }

        auto rotary_dim() const noexcept -> std::size_t; // partial_rotary_factor

        auto image_size() const noexcept -> std::optional<std::size_t> { return m_image_size; }
        auto patch_size() const noexcept -> std::optional<std::size_t> { return m_patch_size; }
        auto num_channels() const noexcept -> std::optional<std::size_t> { return m_num_channels; }
        auto decoder_start_token_id() const noexcept -> std::optional<std::size_t>
        {
            return m_decoder_start_token_id;
        }
        auto num_mel_bins() const noexcept -> std::optional<std::size_t> { return m_num_mel_bins; }
        auto encoder_blocks() const noexcept -> std::optional<std::size_t>
        {
            return m_encoder_blocks;
        }

    private:
        model_config(
            std::size_t context_len,
            std::size_t vector_dim,
            std::size_t num_heads,
            std::size_t num_kv_heads,
            std::size_t head_dim,
            std::size_t decoder_blocks,
            float rms_norm_eps,
            float rope_theta,
            std::size_t inner_dim,
            std::size_t vocab_len,
            std::string model_name,
            std::unordered_set<std::size_t> eos_ids,
            std::optional<std::size_t> group_norm_groups,
            std::optional<float> partial_rotary_factor,
            std::optional<std::size_t> sliding_window_size,
            std::optional<std::size_t> image_size,
            std::optional<std::size_t> patch_size,
            std::optional<std::size_t> num_channels,
            std::optional<std::size_t> decoder_start_token_id,
            std::optional<std::size_t> num_mel_bins,
            std::optional<std::size_t> encoder_blocks) noexcept
            : m_context_len(context_len),
              m_vector_dim(vector_dim),
              m_num_heads(num_heads),
              m_num_kv_heads(num_kv_heads),
              m_num_blocks(decoder_blocks),
              m_dk(head_dim),
              m_rms_norm_eps(rms_norm_eps),
              m_rope_theta(rope_theta),
              m_inner_dim(inner_dim),
              m_vocab_len(vocab_len),
              m_model_name(std::move(model_name)),
              m_eos_ids(std::move(eos_ids)),
              m_group_norm_groups(group_norm_groups),
              m_partial_rotary_factor(partial_rotary_factor),
              m_sliding_window_size(sliding_window_size),
              m_image_size(image_size),
              m_patch_size(patch_size),
              m_num_channels(num_channels),
              m_decoder_start_token_id(decoder_start_token_id),
              m_num_mel_bins(num_mel_bins),
              m_encoder_blocks(encoder_blocks)
        {
        }

        model_config(const model_config& src) noexcept                    = default;
        auto operator=(const model_config& src) noexcept -> model_config& = default;

        std::size_t m_context_len;
        std::size_t m_vector_dim;
        std::size_t m_num_heads;
        std::size_t m_num_kv_heads;
        std::size_t m_num_blocks;
        std::size_t m_dk;
        float m_rms_norm_eps;
        float m_rope_theta;
        std::size_t m_inner_dim;
        std::size_t m_vocab_len;
        std::string m_model_name;
        std::unordered_set<std::size_t> m_eos_ids;
        std::optional<std::size_t> m_group_norm_groups;
        std::optional<float> m_partial_rotary_factor;
        std::optional<std::size_t> m_sliding_window_size;

        // for vision models
        std::optional<std::size_t> m_image_size;
        std::optional<std::size_t> m_patch_size;
        std::optional<std::size_t> m_num_channels;
        std::optional<std::size_t> m_decoder_start_token_id;
        std::optional<std::size_t> m_num_mel_bins;
        std::optional<std::size_t> m_encoder_blocks;
    };
} // namespace configs