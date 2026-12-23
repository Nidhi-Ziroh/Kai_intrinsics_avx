#pragma once

#include <cstddef>

namespace configs {
    /**
     * @brief Public structure for inference configuration.
     * TODO: move to public folder
     *
     */
    struct inference_param
    {
        float temperature{};
        float top_p{};
        std::size_t max_length{};
        bool eos_enabled = true;
    };

    /**
     * @brief A single prompt in a batch request.
     *
     */
    struct prompt
    {
        std::size_t prompt_id{};
        const std::size_t* tokens{};
        std::size_t size{};
        inference_param infer_params{};
    };

    /**
     * @brief Public structure for a batch of prompts.
     *
     */
    struct prompt_batch
    {
        const prompt* prompts{};
        std::size_t count{};
    };
}