// Gemma 4 E4B — loader-only test.
//
// Loads the safetensors file, runs hf_load_weights, and checks that every tensor
// landed in the right place with the right shape. No forward pass.
//
// Usage:
//   ./build/tests/model_tests/gemma4_e4b_load_test [path/to/model.safetensors]

#include "components/loader/common/safe_tensor_loader.hpp"
#include "models/gemma4_e4b_it/hf_weight_loader.hpp"
#include "models/gemma4_e4b_it/hf_weights.hpp"
#include "models/gemma4_e4b_it/layout.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <print>
#include <string>
#include <utility>

namespace {

    namespace layout = model::gemma4_e4b_it::layout;

    constexpr const char* default_path = "/home/nidhi.cb/models/gemma-4-E4B-it/model.safetensors";

    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        if (!ok)
        {
            std::println("  FAIL: {}", what);
            ++failures;
        }
    }

    template <class M>
    void check_shape(const M& m, std::size_t rows, std::size_t cols, const std::string& what)
    {
        check(
            m.rows() == rows && m.cols() == cols,
            what + ": expected [" + std::to_string(rows) + ", " + std::to_string(cols) + "], got [" +
                std::to_string(m.rows()) + ", " + std::to_string(m.cols()) + "]");
    }

    // Values measured straight from the file with norm_check.py. Every element of
    // q_norm / k_norm is the same number, so element 0 is enough. A loader that
    // wrongly adds +1 would give ~1.98 / ~1.13 instead.
    void check_value(float got, float expected, const std::string& what)
    {
        check(
            std::fabs(got - expected) < 2e-3F,
            what + ": expected ~" + std::to_string(expected) + ", got " + std::to_string(got));
    }

} // namespace

auto main(int argc, char** argv) -> int
{
    const std::string path = argc > 1 ? argv[1] : default_path;
    std::println("Loading {}", path);

    const auto t0 = std::chrono::steady_clock::now();

    auto maybe_safetensor = safe_tensor_loader::load(path);
    if (!maybe_safetensor)
    {
        std::println("safetensor load failed");
        return 1;
    }
    auto safetensor = std::move(*maybe_safetensor);

    const auto t1 = std::chrono::steady_clock::now();
    std::println("safetensors read: {} tensors", safetensor.get_tensors().size());

    model::gemma4_e4b_it::hf_weights model{};
    auto result = hf_load_weights(safetensor.get_tensors(), model, layout::num_layers);

    const auto t2 = std::chrono::steady_clock::now();

    if (!result)
    {
        std::println("hf_load_weights failed: {}", result.error().message());
        return 1;
    }

    const auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::println("read {:.1f} s, convert {:.1f} s", secs(t0, t1), secs(t1, t2));

    constexpr auto H   = layout::hidden;
    constexpr auto V   = layout::vocab;
    constexpr auto I   = layout::intermediate;
    constexpr auto PLE = layout::ple_dim;

    // ---- Model-level tensors ----
    std::println("\nModel-level:");
    check(model.is_valid(), "model.is_valid()");
    check(model.decoders.size() == layout::num_layers, "decoders.size() == 42");
    check_shape(*model.lm_head, H, V, "lm_head (transposed)");
    check_shape(*model.ple_embedding, V, layout::num_layers * PLE, "ple_embedding");
    check_shape(*model.ple_model_projection, H, layout::num_layers * PLE, "ple_model_projection (transposed)");
    check(model.final_rmsnorm->size() == H, "final_rmsnorm size");
    check(model.ple_projection_norm->size() == PLE, "ple_projection_norm size");

    // ---- Per-layer tensors ----
    std::println("\n layer  kind     hd   own_kv  layer_scalar  q_norm[0]  k_norm[0]");
    for (std::size_t i = 0; i < layout::num_layers; ++i)
    {
        const auto tag = "layer " + std::to_string(i);
        if (!model.decoders[i])
        {
            check(false, tag + " missing");
            continue;
        }

        const auto& L    = model.decoders[i]->layer_wts;
        const auto hd    = layout::head_dim_of(i);
        const bool full  = layout::kind_of(i) == layout::attn_kind::full;
        const bool owns  = !layout::is_kv_shared(i);

        // Attention
        check_shape(L.attn.q, H, layout::num_q_heads * hd, tag + " q");
        check_shape(L.attn.o, layout::num_q_heads * hd, H, tag + " o");
        check(L.attn.q_norm.size() == hd, tag + " q_norm size");
        check(L.attn.computes_kv() == owns, tag + (owns ? " should own K/V" : " should NOT own K/V"));
        if (owns && L.attn.computes_kv())
        {
            check_shape(*L.attn.k, H, layout::num_kv_heads * hd, tag + " k");
            check_shape(*L.attn.v, H, layout::num_kv_heads * hd, tag + " v");
            check(L.attn.k_norm->size() == hd, tag + " k_norm size");
        }

        // MLP
        check_shape(L.mlp.gate, H, I, tag + " gate");
        check_shape(L.mlp.up, H, I, tag + " up");
        check_shape(L.mlp.down, I, H, tag + " down");

        // PLE
        check_shape(L.ple.input_gate, H, PLE, tag + " ple.input_gate");
        check_shape(L.ple.projection, PLE, H, tag + " ple.projection");
        check(L.ple.post_norm.size() == H, tag + " ple.post_norm size");

        // Norms
        check(L.input_rmsnorm.size() == H, tag + " input_rmsnorm size");
        check(L.post_attn_rmsnorm.size() == H, tag + " post_attn_rmsnorm size");
        check(L.pre_ffn_rmsnorm.size() == H, tag + " pre_ffn_rmsnorm size");
        check(L.post_ffn_rmsnorm.size() == H, tag + " post_ffn_rmsnorm size");

        const float qn0 = static_cast<float>(L.attn.q_norm[0]);
        const float kn0 = L.attn.k_norm ? static_cast<float>((*L.attn.k_norm)[0]) : NAN;

        std::println(
            " {:>5}  {:<7} {:>4}  {:<6}  {:>12.4f}  {:>9.4f}  {:>9.4f}",
            i,
            full ? "full" : "sliding",
            hd,
            owns ? "yes" : "-> " + std::to_string(layout::kv_producer_of(i)),
            L.layer_scalar,
            qn0,
            kn0);
    }

    // ---- Spot checks against values read from the file earlier ----
    std::println("\nSpot checks (no +1 applied):");
    const auto& L0 = model.decoders[0]->layer_wts;
    const auto& L5 = model.decoders[5]->layer_wts;
    check_value(L0.layer_scalar, 0.0610F, "layer 0 layer_scalar");
    check_value(L5.layer_scalar, 0.6055F, "layer 5 layer_scalar");
    check_value(static_cast<float>(L0.attn.q_norm[0]), 0.9844F, "layer 0 q_norm");
    check_value(static_cast<float>((*L0.attn.k_norm)[0]), 0.1270F, "layer 0 k_norm");
    check_value(static_cast<float>(L5.attn.q_norm[0]), 1.0234F, "layer 5 q_norm");
    check_value(static_cast<float>((*L5.attn.k_norm)[0]), 0.0610F, "layer 5 k_norm");

    std::println("\n{}", failures == 0 ? "ALL CHECKS PASSED" : std::to_string(failures) + " CHECK(S) FAILED");
    return failures == 0 ? 0 : 1;
}