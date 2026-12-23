#pragma once

#include <cstddef>

namespace model::gemma4_e4b_it::layout {

    inline constexpr std::size_t num_layers   = 42;
    inline constexpr std::size_t hidden       = 2560;
    inline constexpr std::size_t intermediate = 10240;
    inline constexpr std::size_t vocab        = 262144;

    inline constexpr std::size_t num_q_heads  = 8;
    inline constexpr std::size_t num_kv_heads = 2;

    inline constexpr std::size_t sliding_head_dim = 256;
    inline constexpr std::size_t full_head_dim    = 512;
    inline constexpr std::size_t sliding_window   = 512;

    inline constexpr float sliding_rope_theta = 10000.0F;
    inline constexpr float full_rope_theta    = 1000000.0F;
    inline constexpr std::size_t full_rope_pairs = 64; // of 256 pairs; rest get frequency 0

    inline constexpr std::size_t ple_dim = 256; // hidden_size_per_layer_input

    inline constexpr std::size_t num_kv_shared_layers = 18;
    inline constexpr std::size_t first_shared_layer   = num_layers - num_kv_shared_layers; // 24

    inline constexpr float rms_eps             = 1e-6F;
    inline constexpr float final_logit_softcap = 30.0F;

    enum class attn_kind { sliding, full };

    // layer_types in config.json repeats 5 sliding + 1 full.
    constexpr auto kind_of(std::size_t layer) noexcept -> attn_kind
    {
        return (layer % 6 == 5) ? attn_kind::full : attn_kind::sliding;
    }

    constexpr auto head_dim_of(std::size_t layer) noexcept -> std::size_t
    {
        return kind_of(layer) == attn_kind::full ? full_head_dim : sliding_head_dim;
    }

    constexpr auto is_kv_shared(std::size_t layer) noexcept -> bool
    {
        return layer >= first_shared_layer;
    }

    constexpr auto kv_producer_of(std::size_t layer) noexcept -> std::size_t
    {
        if (!is_kv_shared(layer)) { return layer; }
        for (std::size_t i = first_shared_layer; i-- > 0;)
        {
            if (kind_of(i) == kind_of(layer)) { return i; }
        }
        return layer;
    }

    static_assert(kind_of(5) == attn_kind::full);
    static_assert(kind_of(41) == attn_kind::full);
    static_assert(kv_producer_of(10) == 10);
    static_assert(kv_producer_of(30) == 22); // sliding -> 22
    static_assert(kv_producer_of(29) == 23); // full    -> 23
    static_assert(kv_producer_of(41) == 23);

} // namespace model::gemma4_e4b_it::layout