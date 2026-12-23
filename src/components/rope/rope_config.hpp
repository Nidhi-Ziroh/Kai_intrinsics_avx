#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

enum class ropetype : std::uint8_t
{
    default_type,
    longrope,
    llama3,
    phi3_longrope,
    p_init_phi4_longrope,
    proportional
};

namespace configs {
    struct rope_config
    {
        ropetype rope_type = ropetype::default_type;
        float base         = 1000.0F;
        float proportional_rotary_factor = 1.0F; // for proportional RoPE

        // longrope
        std::vector<float> long_factor;
        std::vector<float> short_factor;
        std::size_t original_max_position_embeddings{};
        std::size_t max_position_embeddings{};

        // llama3
        float low_freq_factor;
        float high_freq_factor;
        float factor;
    };
}

template <typename RT>
concept rope_kind = requires(const RT& rt) {
    { rt.rope_t } -> std::convertible_to<ropetype>;
    { rt.base } -> std::convertible_to<float>;
};