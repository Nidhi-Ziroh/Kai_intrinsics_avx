#include "components/planner/model_planner/model_planner.hpp"
#include <iostream>

void inline model_planner_test()
{

    auto result = model_planner::get_rms_row_indices(17, 1);
    for (auto v : *result) { std::cout << v << " "; }
}