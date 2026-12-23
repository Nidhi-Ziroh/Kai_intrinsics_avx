#pragma once

#include <cstddef>

namespace configs {
    /**
     * @brief Public structure for logits .
     * TODO: move to public folder
     *
     */
    struct logits
    {
        float* data;
        std::size_t* prompt_ids;
        std::size_t rows;
        std::size_t cols;
    };

    struct tokens
    {
        std::size_t* data;
        std::size_t size;
    };

    struct batch_result
    {
        std::size_t* prompt_ids;
        std::size_t* tokens;
        std::size_t count;
    };

    struct prediction
    {
        std::size_t class_id;
        float confidence;
    };
}