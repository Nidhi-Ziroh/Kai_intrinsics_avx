#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/error/error_utils.hpp"
#include "core/utils/timer.hpp"
#include "models/mistral-7b/hf_weight_loader.hpp"
#include "models/mistral-7b/hf_weights.hpp"
#include "models/mistral-7b/transformer.hpp"

#include <cstddef>
#include <iostream>
#include <print>
#include <unordered_set>
#include <utility>
#include <vector>

inline auto run_mistral_batch() -> void
{
    model::mistral_7b::hf_weights model{};
    auto maybe_st = safe_tensor_loader::load("/home/intel/ziroh/debasis/kai_intrinsics/weights");

    auto safetensorL = std::move(*maybe_st);
    auto result      = mistral_7b::hf_load_weights(safetensorL.get_tensors(), model, 32);

    if (!result)
    {
        std::println("load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid()) { std::print("not loaded"); }
    else
    {
        std::println("loaded");
    }

    std::println("weights loaded");
    std::vector<std::vector<std::size_t>> input_ids;
    input_ids.push_back(
        { 263,   28725, 2779,  25562, 1168,  286,   28723, 1136,  630,   5610,  272,  5181,  28725,
          12607, 20197, 2701,  302,   5280,  1238,  28725, 10012, 14562, 28725, 304,  10475, 21532,
          1368,  1043,  28723, 1684,  272,   9614,  14500, 4776,  9551,  1006,  298,  1411,  28725,
          378,   7310,  559,   1141,  3519,  302,   264,   9442,  28723, 415,   8040, 2210,  4923,
          486,   3837,  28725, 24593, 11745, 28725, 17806, 28725, 304,   264,   1945, 630 });

    input_ids.push_back({ 1,     7337,  272,  907,   5835, 6792, 28725, 272,   5086,  2770, 737,
                          264,   13652, 9081, 28723, 384,  469,  18101, 286,   1059,  7098, 22950,
                          28725, 533,   7712, 6484,  286,  575,  302,   14012, 28725, 304 });
    input_ids.push_back({ 264,  2692, 8040, 2210,  10547, 10042, 272,  11984, 28723, 1471, 28708,
                          4253, 1024, 3095, 1267,  28725, 10214, 482,  2079,  272,   5498, 21720,
                          286,  559,  852,  28723, 415,   3736,  2382, 7000,  28725, 5883 });

    /**
     * @brief Expected output
      Final Norm 0:
  -2.06250    1.95312   -2.14062  ...   -0.11523   -2.28125    2.95312
  -1.89844    2.18750   -2.64062  ...   -3.06250    0.57422   -0.96094
  -0.17383   -1.36719   -2.85938  ...    0.14746   -0.55078   -4.90625
...
   2.54688   -1.28125   -0.25391  ...    7.93750   -3.34375    5.00000
  -0.99609   -1.81250    3.01562  ...    0.44336   -2.78125    0.51172
   0.56250   -1.33594    6.21875  ...   -4.34375    1.03125    4.09375

[64,4096]
Final Norm 1:
   0.52344    1.06250    0.24707  ...    3.32812   -1.48438    3.98438
  -0.39062   -1.84375    4.78125  ...   -1.06250   -3.32812   -1.06250
   5.62500    2.28125    1.96875  ...   -5.40625    3.98438   -2.40625
...
  -1.14062    4.65625    0.52344  ...   -6.71875   -0.31445    4.06250
  -4.78125    4.53125    1.89844  ...   -2.15625   -5.09375    3.60938
  -2.01562   -5.15625   -1.20312  ...   -3.35938   -8.43750    1.12500

[64,4096]

Generated token: 1539
, 28742, 28707, 11286, 28723, 13, 13, 1014, 5835, 5822, 778, 272, 5086, 28725, 264, 1043, 28725,
9746, 1201, 21557, 395, 1272, 15675, 2282, 28723, 1471, 28708, 9593, 5380, 272, 1253, 28725, 272

     *
     */

    auto C = configs::model_config::construct(
        128,
        32768,
        4096,
        32,
        8,
        32,
        1e-05F,
        10000.0F,
        14336,
        32000,
        "mistral-7b-v0.1",
        128,
        std::unordered_set<std::size_t>{ 2 });

    auto T = model::mistral_7b::transformer::construct(C, std::move(model));
    if (auto err = status::check_error(T))
    {
        std::cout << err->message() << '\n';
        return;
    }
    std::cout << "Transformer created";

    auto generated = T->forward_batch(input_ids);

    for (std::size_t tokens_generated = 0; tokens_generated < generated.size(); tokens_generated++)
    {
        input_ids[tokens_generated].push_back(generated[tokens_generated]);

        std::println("Generated token at {}: {}", tokens_generated, generated[tokens_generated]);
    }
    T->resize_for_next_token();
    auto watch = timer::construct();
    for (int i = 0; i < 32; ++i)
    {
        watch.reset();
        generated = T->forward_batch_next(generated);
        // watch.print_elapsed_ms();
        for (std::size_t tokens_generated = 0; tokens_generated < generated.size();
             tokens_generated++)
        {
            input_ids[tokens_generated].push_back(generated[tokens_generated]);

            std::println(
                "Generated token at {}: {}",
                tokens_generated,
                generated[tokens_generated]);
        }
        T->resize_for_next_token();
    }
    T->reset();
}

auto main() -> int
{
    run_mistral_batch();
    {
        return 0;
    }
}