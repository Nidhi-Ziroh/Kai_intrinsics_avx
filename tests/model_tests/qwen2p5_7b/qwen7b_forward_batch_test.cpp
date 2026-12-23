#include "core/utils/timer.hpp"
#include "omp.h"
#include "runtime/inference_params.hpp"
#include "runtime/kai_runtime.hpp"
#include "runtime/model_params.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <vector>

namespace {

    auto check(bool condition, const char* what) -> bool
    {
        std::println("{}: {}", condition ? "PASS" : "FAIL", what);
        return condition;
    }

    auto make_qwen_params() -> configs::model_params
    {
        configs::model_params mp{};
        mp.context_length        = 152064;
        mp.hidden_size           = 3584;
        mp.num_attention_heads   = 28;
        mp.num_key_value_heads   = 4;
        mp.head_dim              = 128;
        mp.num_hidden_layers     = 28;
        mp.rms_norm_eps          = 1e-06F;
        mp.rope_theta            = 1000000.0F;
        mp.intermediate_size     = 18944;
        mp.vocab_size            = 152064;
        mp.partial_rotary_factor = 1.0F;
        mp.model_name            = "Qwen/Qwen2.5-7B-Instruct";
        mp.eos_token_ids         = new std::size_t[1]{ 2 };
        mp.eos_token_size        = 1;
        return mp;
    }

    auto run_qwen_forward_batch() -> int
    {
        setenv("KAI_MODEL", "Qwen/Qwen2.5-7B-Instruct", 1);

        auto model_params = make_qwen_params();

        kai_runtime runtime;
        // qwen_7b_instruct/ was removed to free disk (tarball kept); the coder
        // variant has identical architecture, so benchmarks use it for now.
        if (!runtime.load_model(model_params, "/home/igneta/ziroh/weights/qwen_7b_coder_instruct/"))
        {
            std::println("FAIL: load_model");
            model_params.clear();
            return 1;
        }
        std::println("PASS: load_model");

        // Two prompts of different lengths so each gets a different padded slot
        // (44 -> 64, 17 -> 32). Token ids are from the prompt used by qwen_test.cpp.
        const std::vector<std::size_t> long_prompt1{
            2753,  11,    279,   3283,  374,  537,  5488,  1052, 374,  264,  3072,
            32505, 38159, 13,    1096,  1841, 11,   3527,  3286, 311,  264,  25026,
            518,   264,   32505, 2498,  1101, 4889, 34090, 220,  19,   518,  23651,
            20691, 11,    374,   12596, 1172, 389,  24421, 323,  2337, 3625, 986
        };
        const std::vector<std::size_t> short_prompt1{ 2753,  11,   279,  3283, 374,  537,
                                                      5488,  1052, 374,  264,  3072, 32505,
                                                      38159, 13,   1096, 1841, 11 };

        std::vector<std::size_t> long_prompt_128{
            2753,  11,    279,  3283,  374,   537,  5488, 1052,  374,   264,   3072,  32505,
            38159, 13,    1096, 1841,  11,    3527, 3286, 311,   264,   25026, 518,   264,
            32505, 2498,  1101, 4889,  34090, 220,  19,   518,   23651, 20691, 11,    374,
            12596, 1172,  389,  24421, 323,   2337, 3625, 986,   9104,  13,    3197,  1251,
            1969,  3783,  5021, 1091,  220,   16,   20,   4420,  369,   264,   21516, 11,
            5776,  21914, 7337, 990,   279,   1841, 11,   892,   572,   2182,  705,   1537,
            10464, 11,    311,  8809,  6310,  323,  311,  13216, 10555, 19777, 315,   17903,
            624,   3983,  3425, 4325,  374,   518,  279,  16733, 476,   304,   28790, 11,
            305,   14277, 264,  13753, 21516, 8458, 264,  12610, 10552, 13,    576,   3283,
            594,   78275, 323,  13589, 782,   482,  9652, 2727,  279,   3491,  374,   537,
            264,   6853,  315,  13753, 272,   3435, 714,  4751
        };
        std::vector<std::size_t> small_prompt{
            151644, 8948, 198,   2610,   525,   1207,   16948, 11,     3465,  553,    54364, 14817,
            13,     1446, 525,   264,    10950, 17847,  13,    151645, 198,   151644, 872,   198,
            1986,   374,  264,   35972,  3491,  13,     63284, 419,    448,   32711,  323,   7565,
            7354,   13,   20678, 4396,   2550,  448,    3565,  13,     8056,  362,    518,   220,
            21,     15,   13136, 7530,   13,    13293,  5426,  10901,  8056,  425,    320,   18,
            15,     15,   13136, 3123,   8,     518,    220,   24,     15,    13136,  7530,  8841,
            362,    13,   2411,  279,    1852,  882,    11,    264,    11958, 37104,  1182,  323,
            13241,  1948, 279,   1378,   27688, 518,    220,   16,     17,    15,     13136, 7530,
            3080,   807,  3367,  13,     220,   3197,   653,   279,    27688, 3367,   4607,  220,
            2585,   3041, 1558,  279,    11958, 5821,   30,    840,    20772, 697,    32711, 3019,
            553,    3019, 659,   151645, 198,   151644, 77091, 198
        };

        std::size_t MAX_TOKENS = 16;
        std::size_t BATCH_SIZE = 1;
        if (const char* batch_env = std::getenv("KAI_TEST_BATCH"))
        {
            BATCH_SIZE = std::strtoul(batch_env, nullptr, 10);
        }
        configs::inference_param infer_params{ .temperature = 0.0F,
                                               .top_p       = 0.0F,
                                               .max_length  = MAX_TOKENS,
                                               .eos_enabled = false };
        // const std::vector<configs::prompt> prompts{
        //     configs::prompt{ .prompt_id    = 0,
        //                     .tokens       = long_prompt_128.data(),
        //                     .size         = long_prompt_128.size(),
        //                     .infer_params = infer_params },
        //     configs::prompt{ .prompt_id    = 1,
        //                     .tokens       = long_prompt_128.data(),
        //                     .size         = long_prompt_128.size(),
        //                     .infer_params = infer_params }
        // };
        // TEMPORARY (flash prefill A/B benchmark): KAI_BENCH_REPS x 128-token
        // prompt built by repeating long_prompt_128; restore after.
        std::size_t bench_reps = 32;
        if (const char* reps_env = std::getenv("KAI_BENCH_REPS"))
        {
            bench_reps = std::strtoul(reps_env, nullptr, 10);
        }
        std::vector<std::size_t> long_prompt_4096;
        long_prompt_4096.reserve(bench_reps * long_prompt_128.size());
        for (std::size_t rep = 0; rep < bench_reps; ++rep)
        {
            long_prompt_4096.insert(
                long_prompt_4096.end(),
                long_prompt_128.begin(),
                long_prompt_128.end());
        }
        std::vector<configs::prompt> prompts;
        prompts.reserve(BATCH_SIZE);
        for (std::size_t i = 0; i < BATCH_SIZE; i++)
        {
            prompts.emplace_back(
                configs::prompt{ .prompt_id    = i,
                                 .tokens       = long_prompt_4096.data(),
                                 .size         = long_prompt_4096.size(),
                                 .infer_params = infer_params });
        }
        const configs::prompt_batch batch{ .prompts = prompts.data(), .count = prompts.size() };
        bool ok                 = true;
        std::size_t bench_iters = 1;
        if (const char* iters_env = std::getenv("KAI_BENCH_ITERS"))
        {
            bench_iters = std::strtoul(iters_env, nullptr, 10);
        }
        for (std::size_t iterations = 0; iterations < bench_iters; iterations++)
        {
            auto watch  = timer::construct();
            auto result = runtime.start_inference_batch(batch);
            watch.print_elapsed_ms();
            // std::println("start_inference_batch returned {} results", result.count);
            for (std::size_t i = 0; i < result.count; ++i)
            {
                std::println(
                    "prompt_id: {} first token: {}",
                    result.prompt_ids[i],
                    result.tokens[i]);
            }

            auto decode_watch = timer::construct();
            for (std::size_t n = 0; n < MAX_TOKENS - 1; n++)
            {
                auto watch             = timer::construct();
                auto next_token_result = runtime.generate_next_token_batch();
                // watch.print_elapsed_ms();
                for (std::size_t i = 0; i < next_token_result.count; ++i)
                {
                    std::println(
                        "prompt_id: {} next_token_result : {}",
                        next_token_result.prompt_ids[i],
                        next_token_result.tokens[i]);
                }
            }
            decode_watch.print_elapsed_ms("decode");

            runtime.end_inference();
            // delete[] result.prompt_ids;
            // delete[] result.tokens;
        }
        model_params.clear();

        return ok ? 0 : 1;
    }

} // namespace

auto main() -> int { return run_qwen_forward_batch(); }
