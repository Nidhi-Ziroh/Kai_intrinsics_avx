#include "hf_weight_loader.hpp"

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"
#include "hf_weights.hpp"
#include "layout.hpp"

#include <cstddef>
#include <exception>
#include <expected>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

    namespace g4     = model::gemma4_e4b_it;
    namespace layout = model::gemma4_e4b_it::layout;

    using raw_map     = std::unordered_map<std::string, safe_tensor::tensor>;
    using bf16_matrix = basic::matrix<__bf16, row_major>;

    constexpr const char* text_prefix = "model.language_model.";


#define G4_TRY(var, expr)                                                                    \
    auto var = (expr);                                                                       \
    if (!var) { return std::unexpected(std::move(var).error()); }

auto make_error(const std::string& msg) -> status::error
{
    return status::error::construct(status::error_code::invalid_operation, msg).error();
}

    auto find_tensor(const raw_map& raw, const std::string& name)
        -> std::expected<const safe_tensor::tensor*, status::error>
    {
        const auto it = raw.find(name);
        if (it == raw.end()) { return std::unexpected(make_error("missing tensor: " + name)); }
        return &it->second;
    }

    auto load_vector(const raw_map& raw, const std::string& name, std::size_t expected_size)
        -> std::expected<std::vector<__bf16>, status::error>
    {
        G4_TRY(t, find_tensor(raw, name));
        G4_TRY(v, safe_tensor_loader::tensor_to_vector<__bf16>(**t));

        if (v->size() != expected_size)
        {
            return std::unexpected(make_error(
                name + ": expected " + std::to_string(expected_size) + " values, got " +
                std::to_string(v->size())));
        }
        return std::move(*v);
    }

    auto load_matrix(const raw_map& raw, const std::string& name, std::size_t rows, std::size_t cols)
        -> std::expected<bf16_matrix, status::error>
    {
        G4_TRY(t, find_tensor(raw, name));
        G4_TRY(m, (safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(**t)));

        if (m->rows() != rows || m->cols() != cols)
        {
            return std::unexpected(make_error(
                name + ": expected [" + std::to_string(rows) + ", " + std::to_string(cols) +
                "], got [" + std::to_string(m->rows()) + ", " + std::to_string(m->cols()) + "]"));
        }
        return std::move(*m);
    }

    auto load_linear(const raw_map& raw, const std::string& name, std::size_t in, std::size_t out)
        -> std::expected<bf16_matrix, status::error>
    {
        G4_TRY(m, load_matrix(raw, name, out, in));
        m->transpose();
        return std::move(*m);
    }

    auto load_layer(const raw_map& raw, std::size_t i)
        -> std::expected<g4::decoder_weights, status::error>
    {
        const auto p = std::string(text_prefix) + "layers." + std::to_string(i) + ".";

        constexpr auto H   = layout::hidden;
        constexpr auto I   = layout::intermediate;
        constexpr auto PLE = layout::ple_dim;

        const auto hd     = layout::head_dim_of(i); // 256 sliding, 512 full
        const auto q_dim  = layout::num_q_heads * hd;
        const auto kv_dim = layout::num_kv_heads * hd;

        // ---- Norms: stored as-is, no +1 ----
        G4_TRY(in_norm, load_vector(raw, p + "input_layernorm.weight", H));
        G4_TRY(post_attn_norm, load_vector(raw, p + "post_attention_layernorm.weight", H));
        G4_TRY(pre_ffn_norm, load_vector(raw, p + "pre_feedforward_layernorm.weight", H));
        G4_TRY(post_ffn_norm, load_vector(raw, p + "post_feedforward_layernorm.weight", H));

        // ---- Attention ----
        G4_TRY(q, load_linear(raw, p + "self_attn.q_proj.weight", H, q_dim));
        G4_TRY(o, load_linear(raw, p + "self_attn.o_proj.weight", q_dim, H));
        G4_TRY(q_norm, load_vector(raw, p + "self_attn.q_norm.weight", hd));

        std::optional<bf16_matrix> k;
        std::optional<bf16_matrix> v;
        std::optional<std::vector<__bf16>> k_norm;

        if (!layout::is_kv_shared(i))
        {
            G4_TRY(k_ld, load_linear(raw, p + "self_attn.k_proj.weight", H, kv_dim));
            G4_TRY(v_ld, load_linear(raw, p + "self_attn.v_proj.weight", H, kv_dim));
            G4_TRY(kn_ld, load_vector(raw, p + "self_attn.k_norm.weight", hd));
            k      = std::move(*k_ld);
            v      = std::move(*v_ld);
            k_norm = std::move(*kn_ld);
        }

        auto attn = g4::attention_weights::construct(
            std::move(*q),
            std::move(*o),
            std::move(*q_norm),
            std::move(k),
            std::move(v),
            std::move(k_norm));

        // ---- MLP (same as Gemma 3, bigger) ----
        G4_TRY(gate, load_linear(raw, p + "mlp.gate_proj.weight", H, I));
        G4_TRY(up, load_linear(raw, p + "mlp.up_proj.weight", H, I));
        G4_TRY(down, load_linear(raw, p + "mlp.down_proj.weight", I, H));

        auto mlp = g4::mlp_weights::construct(std::move(*gate), std::move(*up), std::move(*down));

        // ---- PLE mini-block (new) ----
        G4_TRY(ple_gate, load_linear(raw, p + "per_layer_input_gate.weight", H, PLE));
        G4_TRY(ple_proj, load_linear(raw, p + "per_layer_projection.weight", PLE, H));
        G4_TRY(ple_norm, load_vector(raw, p + "post_per_layer_input_norm.weight", H));

        auto ple = g4::ple_weights::construct(
            std::move(*ple_gate),
            std::move(*ple_proj),
            std::move(*ple_norm));

        G4_TRY(scalar, load_vector(raw, p + "layer_scalar", 1));
        const auto layer_scalar = static_cast<float>((*scalar)[0]);

        return g4::decoder_weights{ g4::block_layer_weights::construct(
            std::move(*in_norm),
            std::move(*post_attn_norm),
            std::move(*pre_ffn_norm),
            std::move(*post_ffn_norm),
            std::move(attn),
            std::move(mlp),
            std::move(ple),
            layer_scalar) };
    }

} // namespace

auto hf_load_weights(
    const std::unordered_map<std::string, safe_tensor::tensor>& raw,
    model::gemma4_e4b_it::hf_weights& model,
    const std::size_t num_layers) -> std::expected<void, status::error>
{
    if (num_layers != layout::num_layers)
    {
        return std::unexpected(make_error(
            "gemma4_e4b_it expects " + std::to_string(layout::num_layers) + " layers, got " +
            std::to_string(num_layers)));
    }

    const std::string p        = text_prefix;
    const std::string emb_name = p + "embed_tokens.weight";

    constexpr auto H         = layout::hidden;
    constexpr auto V         = layout::vocab;
    constexpr auto PLE_TOTAL = layout::num_layers * layout::ple_dim; // 42 * 256 = 10752

    {
        G4_TRY(emb, load_matrix(raw, emb_name, V, H));
        auto tiled_emb = tiled::matrix<__bf16, row_major, row_major>::construct_from(
            emb.value(),
            emb->rows(),
            emb->cols());
        model.token_embedding = std::move(*tiled_emb);
    }

    // ---- Final norm, no +1 ----
    {
        G4_TRY(norm, load_vector(raw, p + "norm.weight", H));
        model.final_rmsnorm = std::move(*norm);
    }

    {
        G4_TRY(lm, load_linear(raw, emb_name, H, V));
        model.lm_head = std::move(*lm);
    }

    // ---- PLE, model level (new) ----
    {
        // [262144, 10752], used only as a row lookup, so NOT transposed. ~5.6 GB.
        G4_TRY(ple_emb, load_matrix(raw, p + "embed_tokens_per_layer.weight", V, PLE_TOTAL));
        model.ple_embedding = std::move(*ple_emb);

        // Linear 2560 -> 10752, stored [10752, 2560], transposed to [2560, 10752].
        G4_TRY(ple_proj, load_linear(raw, p + "per_layer_model_projection.weight", H, PLE_TOTAL));
        model.ple_model_projection = std::move(*ple_proj);

        // [256], shared by all 42 slices.
        G4_TRY(ple_norm, load_vector(raw, p + "per_layer_projection_norm.weight", layout::ple_dim));
        model.ple_projection_norm = std::move(*ple_norm);
    }

    // ---- Decoder layers, loaded in parallel ----
    model.decoders.clear();
    model.decoders.resize(layout::num_layers);

    std::optional<status::error> first_error;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < layout::num_layers; ++i)
    {
        std::optional<status::error> err;

        try
        {
            auto layer = load_layer(raw, i);
            if (layer) { model.decoders[i] = std::move(*layer); }
            else { err = std::move(layer).error(); }
        }
        catch (const std::exception& e)
        {
            // Never let an exception escape the OpenMP region (that calls std::terminate).
            err = make_error("layer " + std::to_string(i) + ": " + e.what());
        }

        if (err)
        {
#pragma omp critical
            {
                if (!first_error) { first_error = std::move(err); }
            }
        }
    }

    if (first_error) { return std::unexpected(std::move(*first_error)); }
    if (!model.is_valid()) { return std::unexpected(make_error("gemma4_e4b_it: weights incomplete")); }

    return {};
}

#undef G4_TRY