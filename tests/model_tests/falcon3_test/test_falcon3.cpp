#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/utils/timer.hpp"
#include "models/falcon3_1B/hf_weight_loader.hpp"
#include "models/falcon3_1B/hf_weights.hpp"
#include "models/falcon3_1B/transformer.hpp"

#include <cstddef>
#include <iostream>
#include <print>
#include <utility>
#include <vector>

inline void run_falcon3_model()
{
    // 1. Load safetensors
    model::falcon3::hf_weights model{};
    auto maybe_safetensorL = safe_tensor_loader::load(
        "/home/intel/ziroh/kanishka/kai_intrinsics/src/models/falcon3_1B/falcon3_1B_weights/"
        "model.safetensors");
    auto safetensorL = std::move(*maybe_safetensorL);
    auto result      = hf_load_weights(safetensorL.get_tensors(), model, 18);
    if (!result)
    {
        std::println("load failed: {}", result.error().message());
        return;
    }

    std::cout << "Safetensors loaded\n";

    auto C = configs::model_config::construct(
        128,
        32768,
        2048,
        8,
        4,
        18,
        1e-06F,
        1000042,
        8192,
        131072,
        "falcon3-1B",
        128,
        { 11 });

    std::cout << "Model config constructed\n";
    auto T = model::falcon3::transformer::construct(C, std::move(model));
    if (!T)
    {
        std::println("transformer construct failed: {}", T.error().message());
        return;
    }

    // input_size = 32
    // std::vector<std::size_t> tokens{ 10362, 2401,  8059, 2761, 23497, 9990,  2305, 11603,
    //                                  3248,  2834,  3842, 9531, 5119,  2361,  3994, 2463,
    //                                  3128,  7692,  2302, 3760, 2305,  3190,  2783, 2303,
    //                                  18491, 14058, 3191, 3139, 4917,  15762, 2847, 3066 };

    /**
     * @brief Expected output
     final rms result:
        -3.18750    3.34375   -2.04688  ...   -0.40625   -0.33203    0.13477
        -3.67188    1.15625   -0.24902  ...    0.65625    1.39062   -0.20410
        -3.50000   -0.10986    0.95312  ...   -0.08594   -0.03711   -0.52734
        ...
        -5.15625   -0.39844    0.15625  ...    0.74609    0.24121   -0.19043
        -3.21875   -0.63281   -0.80469  ...   -0.12793   -0.17969   -0.25195
        -4.00000   -0.41797    0.21875  ...    0.19531    0.82031   -0.39258

        Generated token: 2037, 12, 12, 30471, 2343, 2030, 2270, 5427, 2265, 3498, 2306, 6397, 2368,
     2456, 3501, 2037
     *
     */

    //  input_size = 128
    std::vector<std::size_t> input_ids{
        80697, 10886,  2340, 19965, 85340,  2761,  2401,  4180,  2035,  2677,
         2035,  2305,  9343,  2278,  4250,  2037,  5800, 15958, 11331,  2354,
        14005, 10390,  2302,  8109,  5312, 40270,  2361,  7787, 11743,  6533,
         2719,  4046,  2035, 13638,  5119,  2402,  7797, 15096,  2303, 10674,
         3166,  2037, 34848,  2793, 16131,  6826,  2302, 12863,  5887,  2035,
        20950, 22191,  2035,  2305,  8376,  5285,  7450,  2037, 38002, 12099,
         2354,  6330,  5309,  2302, 25107, 31957,  2303,  8493,  6804,  2035,
         7254,  4267,  2035,  2305,  4354, 16854,  2037, 11281,  2278,  3415,
         4936,  2306, 13638, 11718,  2453,  2799,  2303, 17800,  2035,  2538,
         2303, 10775,  2035,  2931, 10824,  2305,  9985, 13892,  3174,  2645,
         2369,  2106, 19172,  2037,  3314,  2867,  5119,  3563,  2581,  9960,
         2035, 18214,  3248,  2035, 19173,  2035,  2305,  6601, 15759,  4076,
         6546,  2037,  2427,  4250,  2484,  8883,  2302,  3096
    };
    // std::vector<std::size_t> input_ids{ 4042, 2340, 2278, 6445, 2306, 7909, 2054 };

    // auto generated = T->forward(tokens);
    // tokens.push_back(generated);

    // T->resize_for_next_roken();
    // std::println("Generated 1 Token: {}", generated);

    // for (int i = 0; i < 15; ++i)
    // {
    //     generated = T->forward_next(generated);
    //     tokens.push_back(generated);
    //     std::cout << "Generated " << i + 2 << " token: " << generated << "\n";
    //     T->resize_for_next_roken();
    // }
    for (int iterations = 0; iterations < 1; iterations++)
    {
        auto tokens    = input_ids;
        auto generated = T->forward(tokens);
        tokens.push_back(generated);

        std::println("Generated token: {}", generated);
        T->resize_for_next_token();
        auto watch = timer::construct();
        for (int i = 0; i < 15; ++i)
        {
            watch.reset();
            generated = T->forward_next(generated);
            // watch.print_elapsed_ms();
            std::println("Generated token: {}", generated);
            T->resize_for_next_token();
        }
        T->reset();
    }
}

auto main() -> int
{
    run_falcon3_model();
    {
        return 0;
    }
}