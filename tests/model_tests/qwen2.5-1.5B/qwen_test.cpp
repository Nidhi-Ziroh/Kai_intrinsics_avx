#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/loader/common/safe_tensor_loader.hpp"
#include "core/utils/timer.hpp"
#include "models/qwen2.5-1.5B/hf_weight_loader.hpp"
#include "models/qwen2.5-1.5B/hf_weights.hpp"
#include "models/qwen2.5-1.5B/transformer.hpp"

#include <cstddef>
#include <cstdlib>
#include <print>
#include <stdlib.h>
#include <unordered_set>
#include <utility>
#include <vector>

inline void run_qwen_1_5B()
{
    model::qwen::hf_weights model{};

    auto maybe_safetensorL =
        safe_tensor_loader::load("/home/nidhi.cb/qwen_weights/model.safetensors");
    auto safetensorL = std::move(*maybe_safetensorL);
    auto result      = hf_load_weights(safetensorL.get_tensors(), model, 28);
    if (!result)
    {
        std::println("Safetensor load failed: {}", result.error().message());
        return;
    }

    if (!model.is_valid()) { std::print("not loaded"); }
    else
    {
        std::println("Safetensor loaded");
    }

    auto model_config = configs::model_config::construct(
        131072,
        1536,
        12,
        2,
        128,
        28,
        1e-06F,
        1000000.0F,
        8960,
        151936,
        "Qwen2.5-1.5B",
        std::unordered_set<std::size_t>{ 2 });

    auto T = model::qwen::transformer::construct(model_config, std::move(model));

    std::vector<std::size_t> input_ids{
        2753,  11,    279,   3283,  374,  537,   5488,  1052,  374,   264,   3072,  32505, 38159,
        13,    1096,  1841,  11,    3527, 3286,  311,   264,   25026, 518,   264,   32505, 2498,
        1101,  4889,  34090, 220,   19,   518,   23651, 20691, 11,    374,   12596, 1172,  389,
        24421, 323,   2337,  3625,  986,  9104,  13,    3197,  1251,  1969,  3783,  5021,  1091,
        220,   16,    20,    4420,  369,  264,   21516, 11,    5776,  21914, 7337,  990,   279,
        1841,  11,    892,   572,   2182, 705,   1537,  10464, 11,    311,   8809,  6310,  323,
        311,   13216, 10555, 19777, 315,  17903, 624,   3983,  3425,  4325,  374,   518,   279,
        16733, 476,   304,   28790, 11,   305,   14277, 264,   13753, 21516, 8458,  264,   12610,
        10552, 13,    576,   3283,  594,  78275, 323,   13589, 782,   482,   9652,  2727,  279,
        3491,  374,   537,   264,   6853, 315,   13753, 272,   3435,  714,   4751
    };

    /**
     * @brief Expected output
     final_rms_result:24c
   ------
final norm:
   1.76562   -1.48438   -1.24219  ...    1.86719    2.79688   -1.05469
   0.51953   -1.70312   -0.91406  ...    1.70312   -0.73047    0.87500
  -0.78516   -1.55469    0.41797  ...    1.11719   -1.21875   -0.13574
...
  -1.51562   -1.53125   -0.19922  ...    2.01562   -0.17188    0.47852
   1.21094   -0.12109    0.82812  ...    0.68359   -0.37305    0.16406
   0.31641   -0.62500    1.06250  ...    0.17871   -0.18066   -0.15625
------
-------
final norm: 96c
   1.76562   -1.48438   -1.24219  ...    1.86719    2.79688   -1.05469
   0.51953   -1.70312   -0.91406  ...    1.70312   -0.73047    0.87500
  -0.78516   -1.55469    0.41797  ...    1.11719   -1.21875   -0.13574
...
  -2.73438   -3.10938   -3.07812  ...    1.81250   -0.21387    1.92969
  -1.27344   -0.71094   -1.22656  ...    2.45312   -1.57031   -1.14844
  -0.40430   -1.18750   -1.93750  ...    0.05103   -0.74609   -0.30859

[64,1536]
final norm:
  -0.13477   -1.26562   -0.39453  ...    2.32812    0.34961   -0.32617
  -1.87500   -0.75000   -0.23438  ...    1.71094   -1.88281   -2.32812
  -1.89062   -2.07812   -2.25000  ...    3.28125   -2.26562   -0.22656
...
  -1.49219   -1.48438   -0.21680  ...    2.03125   -0.18359    0.43750
   1.21094   -0.10059    0.83984  ...    0.67188   -0.37305    0.11719
   0.31641   -0.58984    1.08594  ...    0.18457   -0.16016   -0.14160

[64,1536]
-------
-------
final_norm next:
------
   0.02417    0.29883   -0.63672  ...    0.83984    0.34375    0.37500
------


        Generated token:264,  6853,
          315, 11788,    13,   576, 12123,  2727,1052, 525,     220,    16,
           15,    11,    15,    15,16745,

           t17=
  11788,1091,1052,1265,387,11,323,429,279,5461,3783,882,369,264,21516,374
     *
     */
    /********** OPTL1 **********
         final norm 96c:
      -0.66406    0.80078   -0.24805  ...   -0.01508   -0.29492    0.06152
       0.56250   -1.64062   -0.34375  ...    1.18750   -0.98438    1.21875
      -0.96094   -1.85156    0.62109  ...    1.00781   -1.42188   -0.38672
    ...
      -2.51562   -3.07812   -3.25000  ...    1.65625   -0.36328    1.51562
      -1.28125   -0.56641   -0.93750  ...    2.42188   -1.74219   -1.40625
      -0.26172   -1.10938   -1.86719  ...   -0.38477   -0.75391   -0.36719

    [64,1536]
    final norm:
      -0.21582   -1.61719    0.09131  ...    2.50000    0.14160   -0.44141
      -1.57812   -1.11719   -0.17773  ...    1.82031   -1.94531   -2.46875
      -1.79688   -2.26562   -2.10938  ...    3.25000   -2.18750   -0.53906
    ...
      -1.36719   -2.25000   -0.24707  ...    1.96875   -0.12598    0.63281
       1.52344   -0.37305    0.82422  ...    0.48633   -0.45703    0.11523
       0.37695   -1.07812    0.91016  ...    0.19824   -0.13379   -0.21094

    [64,1536]
    final norm next:
  -0.46289    0.23047   -0.61328  ...    0.39844    0.76562    0.69922

[1,1536]
6853 ,
final norm next:
  -0.40820   -1.10156    1.63281  ...    1.89062    0.97656    0.31055

[1,1536]
315 ,
final norm next:
   0.42773   -1.36719   -1.28906  ...   -0.31445   -0.56250    0.22168

[1,1536]
11788
----------------
    First token q: 264
6853 ,
315 ,
11788 ,
13 ,
576 ,
3283 ,
594 ,
220 ,
16 ,
11 ,
220 ,
20 ,
15 ,
15 ,
13753 ,
272 ,
    */

    for (int iterations = 0; iterations < 1; iterations++)
    {
        auto tokens  = input_ids;
        auto m_batch = configs::batch_config::construct();
        m_batch.add(
            configs::prompt_metadata::construct(
                0,
                tokens.size(),
                tokens.size() - 1,
                0,
                tokens.size() - 1,
                0,
                32));
        auto watch     = timer::construct();
        auto generated = T->forward(tokens, m_batch);
        watch.print_elapsed_ms();
        tokens.push_back(generated);

        std::println("First token: {}", generated);
        T->resize_for_next_token();

        for (int i = 0; i < 32; ++i)
        {
            m_batch.prompt_at(0).increment_sequence_number();
            auto watch = timer::construct();
            generated  = T->forward_next(generated, m_batch);
            // watch.print_elapsed_ms();
            std::println("{} ,", generated);
            T->resize_for_next_token();
        }
        T->reset();
    }
}

auto main() -> int
{
    run_qwen_1_5B();
    {
        return 0;
    }
}
