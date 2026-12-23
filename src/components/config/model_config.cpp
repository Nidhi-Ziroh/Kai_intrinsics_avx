#include "model_config.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

auto configs::model_config::construct(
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
    std::optional<std::size_t> encoder_blocks) noexcept -> model_config
{
    return model_config{ context_len,
                         vector_dim,
                         num_heads,
                         num_kv_heads,
                         head_dim,
                         decoder_blocks,
                         rms_norm_eps,
                         rope_theta,
                         inner_dim,
                         vocab_len,
                         std::move(model_name),
                         std::move(eos_ids),
                         group_norm_groups,
                         partial_rotary_factor,
                         sliding_window_size,
                         image_size,
                         patch_size,
                         num_channels,
                         decoder_start_token_id,
                         num_mel_bins,
                         encoder_blocks };
}

auto configs::model_config::clone() const noexcept -> model_config
{
    return model_config{ m_context_len,
                         m_vector_dim,
                         m_num_heads,
                         m_num_kv_heads,
                         m_dk,
                         m_num_blocks,
                         m_rms_norm_eps,
                         m_rope_theta,
                         m_inner_dim,
                         m_vocab_len,
                         m_model_name,
                         m_eos_ids,
                         m_group_norm_groups,
                         m_partial_rotary_factor,
                         m_sliding_window_size,
                         m_image_size,
                         m_patch_size,
                         m_num_channels,
                         m_decoder_start_token_id,
                         m_num_mel_bins,
                         m_encoder_blocks };
}

auto configs::model_config::rotary_dim() const noexcept -> std::size_t // partial_rotary_factor
{
    const auto base_dk = m_dk;
    const auto factor  = m_partial_rotary_factor.value_or(1.0F);

    return static_cast<std::size_t>(base_dk * factor);
}
