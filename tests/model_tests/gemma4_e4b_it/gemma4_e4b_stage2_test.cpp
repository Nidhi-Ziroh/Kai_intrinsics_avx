// Gemma 4 E4B: end-to-end check against Hugging Face.
//
// Runs "<bos>The capital of France is" through all 42 layers, greedily decodes 7 more
// tokens, and compares all 8 with HF's output. Returns EXIT_FAILURE on any mismatch.
// With KAI_DUMP_DIR set, also dumps every layer's output as .npy for
// tools/gemma4/compare_ref.py.
//
// Usage:
//   set the env vars from the gemma4 block in run.sh, then
//   ./build/tests/model_tests/gemma4_e4b_stage2_test <path/to/model.safetensors>
//
// The expected token ids come from tools/gemma4/gemma4_reference_dump.py
// (meta.json, "generated"). Regenerate them with that script if the prompt changes.

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "models/gemma4_e4b_it/hf_weight_loader.hpp"
#include "models/gemma4_e4b_it/hf_weights.hpp"
#include "models/gemma4_e4b_it/layout.hpp"
#include "models/gemma4_e4b_it/transformer.hpp"
#include "runtime/inference_params.hpp"

#include <cstddef>
#include <iostream>
#include <optional>
#include <print>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace layout = model::gemma4_e4b_it::layout;

auto main(int argc, char** argv) -> int
{
    // after
    if (argc < 2)
    {
        std::println("usage: {} <path/to/model.safetensors>", argv[0]);
        return 1;
    }
    const std::string path = argv[1];

    model::gemma4_e4b_it::hf_weights w{};
    auto maybe_st = safe_tensor_loader::load(path);
    if (!maybe_st) { std::println("safetensor load failed"); return 1; }
    auto st = std::move(*maybe_st);
    if (auto r = hf_load_weights(st.get_tensors(), w, layout::num_layers); !r)
    {
        std::println("hf_load_weights failed: {}", r.error().message());
        return 1;
    }
    std::println("weights loaded");

    // "<bos>The capital of France is"
    std::vector<std::size_t> tokens{ 2, 818, 5279, 529, 7001, 563 };
    // HF greedy output for this prompt (from tools/gemma4/gemma4_reference_dump.py)
    const std::vector<std::size_t> expected{ 9079, 236761, 108, 1018, 14977, 53121, 2900, 563 };

    auto C = configs::model_config::construct(
        /*context_len=*/32768,
        /*vector_dim=*/layout::hidden,
        /*num_heads=*/layout::num_q_heads,
        /*num_kv_heads=*/layout::num_kv_heads,
        /*head_dim=*/layout::sliding_head_dim, // full layers get 512 inside the transformer
        /*num_blocks=*/layout::num_layers,
        /*rms_norm_eps=*/layout::rms_eps,
        /*rope_theta=*/layout::sliding_rope_theta,
        /*inner_dim=*/layout::intermediate,
        /*vocab_len=*/layout::vocab,
        "gemma-4-e4b-it",
        std::unordered_set<std::size_t>{ 1, 106 },
        std::nullopt,
        std::nullopt, // NOT partial_rotary_factor: proportional RoPE is set per layer
        layout::sliding_window);
    C.set_dk(layout::sliding_head_dim);

    auto T = model::gemma4_e4b_it::transformer::construct(C, std::move(w));
    if (auto err = status::check_error(T))
    {
        std::cout << err->message() << '\n';
        return 1;
    }
    std::println("transformer built");

    configs::inference_param params;
    params.max_length = 16;
    auto batch        = configs::batch_config::construct();
    batch.add(configs::prompt_metadata::construct(
        /*prompt_id=*/0,
        /*input_size=*/tokens.size(),
        /*sequence_number=*/tokens.size() - 1,
        /*start_index=*/0,
        /*end_index=*/tokens.size() - 1,
        /*partition_id=*/0,
        /*max_length=*/params.max_length));

    std::vector<std::size_t> generated;
    auto next = T->forward(tokens, batch);
    generated.push_back(next);
    std::println("next token: {}   (HF: {})", next, expected[0]);

    T->resize_for_next_token();
    for (int i = 0; i < 7; ++i)
    {
        batch.prompt_at(0).increment_sequence_number();
        next = T->forward_next(next, batch);
        generated.push_back(next);
        T->resize_for_next_token();
    }

    std::print("greedy:");
    for (auto g : generated) { std::print(" {}", g); }
    std::print("\nHF:    ");
    for (auto e : expected) { std::print(" {}", e); }
    std::println("");
    T->reset();
    if (generated != expected) { std::println("FAIL: differs from HF reference"); return 1; }
    std::println("PASS");
    return 0;

}