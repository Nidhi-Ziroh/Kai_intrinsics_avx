#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error.hpp"
#include "models/whisper/hf_weight_loader.hpp"
#include "models/whisper/hf_weights.hpp"
#include "models/whisper/transformer.hpp"
#include "runtime/inference_params.hpp"
#include <chrono>
#include <cstddef>
#include <expected>
#include <fstream>
#include <ios>
#include <iostream>
#include <optional>
#include <print>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

// TODO: - Different buffers in component not getting used should remove that.
// TODO: - The weight that we split across nodes , after loading weight from hf can be done during
// weight load.

namespace {

    auto load_binary_file(const std::string& file_path, std::size_t n_mels, std::size_t n_frames)
        -> std::expected<std::vector<float>, status::error>
    {
        std::vector<float> input(n_mels * n_frames);

        std::ifstream file_reader(file_path, std::ios::binary);
        if (!file_reader)
        {
            return status::error::construct(
                status::error_code::file_not_found,
                "Failed to open file");
        }
        file_reader.read(
            reinterpret_cast<char*>(input.data()),
            static_cast<std::streamsize>(input.size() * sizeof(float)));

        if (file_reader.gcount() != static_cast<std::streamsize>(input.size() * sizeof(float)))
        {
            return status::error::construct(
                status::error_code::parse_error,
                "File read incomplete or corrupted");
        }

        return input;
    }

    auto run_whisper_large_v3_turbo() -> std::expected<void, status::error>
    {
        // harvard.wav is preprocessed with python and stored in input.bin

        const std::size_t n_mels    = 128;
        const std::size_t n_frames  = 3000;
        const std::string file_path = "../../../tests/model_tests/whisper/turbo_harvard.bin";

        auto input = load_binary_file(file_path, n_mels, n_frames);
        if (!input) { return input.error().propagate(); }
        auto input_vec = std::move(*input);

        // Model Config ----------------------------------------
        const std::unordered_set<std::size_t> eos_id{ 50257 };

        auto model_config = configs::model_config::construct(
            1500,
            1280,
            20,
            20,
            64,
            4,
            1e-05F,
            0.0F,
            5120,
            51865,
            "openai/whisper-large-v3-turbo",
            eos_id,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            50258,
            128,
            32);

        // Load of weights -------------------------------------

        model::whisper::hf_weights model;
        auto loader_result = safe_tensor_loader::load("../../../whisper-large-v3-turbo");
        std::println("[Safetensor loaded!]");
        if (!loader_result) { return loader_result.error().propagate(); }
        auto weights_result = hf_load_weights(loader_result->get_tensors(), model, model_config);
        if (!weights_result) { return weights_result.error().propagate(); }
        std::println("[Weight loaded!]");

        if (!model.is_valid())
        {
            std::println("{} weights invalid", model_config.model_name());
            return {};
        }
        std::println("[{} weights valid]", model_config.model_name());

        // Transformer Construction -----------------------------------
        auto whisper_transformer =
            model::whisper::transformer::construct(model_config, std::move(model));
        if (!whisper_transformer) { return whisper_transformer.error().propagate(); }
        std::println("[Transformer Constructed!]");

        configs::inference_param params;
        params.max_length = 448;
        auto m_batch      = configs::batch_config::construct();
        m_batch.add(configs::prompt_metadata::construct(0, 1500, 0, params.max_length));

        auto start           = std::chrono::high_resolution_clock::now();
        auto generated_token = whisper_transformer->forward(input_vec, m_batch);

        std::print("Generated Token: {} ", generated_token);

        for (std::size_t i = 0; i < params.max_length; ++i)
        {
            m_batch.prompt_at(0).increment_sequence_number();
            generated_token = whisper_transformer->forward_next(generated_token, m_batch);
            if (eos_id.contains(generated_token)) { break; }
            std::print(", {}", generated_token);
        }
        std::println();
        auto end = std::chrono::high_resolution_clock::now();
        std::println(
            "Total time to compute: {}",
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());

        whisper_transformer->reset();
        return {};
    }
} // namespace

auto main() -> int
{
    auto model_result = run_whisper_large_v3_turbo();
    if (!model_result)
    {
        std::cout << "Model failed! Reason: " << model_result.error().message() << '\n';
    }
    else
    {
        std::println("Model Completed Successfully!");
    }
    return 0;
}