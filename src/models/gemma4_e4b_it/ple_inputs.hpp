#pragma once

// Gemma 4 E4B: Per-Layer Embedding (PLE) inputs — stages 1-2 of the PLE pipeline.
//
// Built once per forward pass, before layer 0. Row s of the result holds 42
// consecutive 256-wide slices; slice i is fed to decoder layer i.
//
//   ctx = per_layer_model_projection(embed) * 2560^-0.5      [S, 10752]
//   ctx = RMSNorm_256(ctx) per slice, weight ple_projection_norm
//   tok = embed_tokens_per_layer[token] * 16                  [S, 10752]
//   out = (ctx + tok) * 2^-0.5
//
// This is the correctness-first version: plain loops, float accumulation, bf16
// rounding at the same points as HF. Replace the projection with the tiled GEMM
// once it matches the reference.

#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "layout.hpp"

#include <cmath>
#include <cstddef>
#include <expected>
#include <string>
#include <vector>

namespace model::gemma4_e4b_it {

    // embeds: flat [S, 2560], the main embedding ALREADY multiplied by 50.5.
    // Returns flat [S, 42*256] bf16.
    inline auto compute_ple_inputs(
        const std::vector<std::size_t>& tokens,
        const std::vector<__bf16>& embeds,
        const basic::matrix<__bf16, row_major>& ple_embedding,        // [262144, 10752]
        const basic::matrix<__bf16, row_major>& ple_model_projection, // [2560, 10752], transposed
        const std::vector<__bf16>& ple_projection_norm)               // [256]
        -> std::expected<std::vector<__bf16>, std::string>
    {
        constexpr std::size_t H = layout::hidden;
        constexpr std::size_t P = layout::ple_dim;
        constexpr std::size_t L = layout::num_layers;
        constexpr std::size_t N = L * P; // 10752

        const std::size_t S = tokens.size();

        if (embeds.size() != S * H) { return std::unexpected("embeds size != S * 2560"); }
        if (ple_projection_norm.size() != P) { return std::unexpected("ple_projection_norm size != 256"); }
        for (auto t : tokens)
        {
            if (t >= layout::vocab) { return std::unexpected("token id out of range"); }
        }

        // ---- Context part: embed @ W, one 256-wide block (= one layer slice) per task ----
        std::vector<float> ctx(S * N, 0.0F);

#pragma omp parallel for schedule(static)
        for (std::size_t blk = 0; blk < L; ++blk)
        {
            const std::size_t n0 = blk * P;
            for (std::size_t s = 0; s < S; ++s)
            {
                float* acc = &ctx[s * N + n0];
                for (std::size_t k = 0; k < H; ++k)
                {
                    const float ek = static_cast<float>(embeds[s * H + k]);
                    for (std::size_t n = 0; n < P; ++n)
                    {
                        acc[n] += ek * static_cast<float>(ple_model_projection[k, n0 + n]);
                    }
                }
            }
        }

        // ---- Scale, per-slice RMSNorm, add token part, final scale ----
        const float proj_scale  = 1.0F / std::sqrt(static_cast<float>(H)); // 2560^-0.5
        const float input_scale = 1.0F / std::sqrt(2.0F);                  // 2^-0.5
        const float eps         = layout::rms_eps;

        std::vector<__bf16> out(S * N);

        for (std::size_t s = 0; s < S; ++s)
        {
            const std::size_t tok = tokens[s];
            for (std::size_t blk = 0; blk < L; ++blk)
            {
                const std::size_t base = s * N + blk * P;

                // HF: linear output is bf16, then * scale (bf16)
                float v[P];
                float ms = 0.0F;
                for (std::size_t j = 0; j < P; ++j)
                {
                    const float lin = static_cast<float>(static_cast<__bf16>(ctx[base + j]));
                    v[j] = static_cast<float>(static_cast<__bf16>(lin * proj_scale));
                    ms += v[j] * v[j];
                }
                const float inv_rms = 1.0F / std::sqrt(ms / static_cast<float>(P) + eps);

                for (std::size_t j = 0; j < P; ++j)
                {
                    const float c = static_cast<float>(static_cast<__bf16>(
                        v[j] * inv_rms * static_cast<float>(ple_projection_norm[j])));
                    const float t = static_cast<float>(ple_embedding[tok, blk * P + j]) * 16.0F;
                    const float sum = static_cast<float>(static_cast<__bf16>(c + t));
                    out[base + j] = static_cast<__bf16>(sum * input_scale);
                }
            }
        }

        return out;
    }

} // namespace model::gemma4_e4b_it