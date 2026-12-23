#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct safe_tensor
{
    struct tensor
    {
        std::string dtype;
        std::vector<std::int64_t> shape;
        std::vector<std::byte> data;
    };

    std::unordered_map<std::string, tensor> tensors;
};