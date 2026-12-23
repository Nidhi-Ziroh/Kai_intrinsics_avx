#include "batch.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

auto configs::prompt_metadata::construct(
    std::size_t prompt_id,
    std::size_t input_size,
    std::size_t sequence_number,
    std::size_t start_index,
    std::size_t end_index,
    std::size_t partition_id,
    std::size_t max_length) noexcept -> prompt_metadata
{
    return prompt_metadata{ prompt_id, input_size,   sequence_number, start_index,
                            end_index, partition_id, max_length };
}

auto configs::prompt_metadata::clone() const noexcept -> prompt_metadata
{
    return prompt_metadata{ prompt_id(), input_size(),   sequence_number(), start_index(),
                            end_index(), partition_id(), max_length() };
}

auto configs::prompt_metadata::operator==(const prompt_metadata& rhs) const noexcept -> bool
{
    return m_prompt_id == rhs.m_prompt_id && m_input_size == rhs.m_input_size &&
           m_sequence_number == rhs.m_sequence_number &&
           m_start_index == rhs.m_start_index && m_end_index == rhs.m_end_index &&
           m_partition_id == rhs.m_partition_id && m_max_length == rhs.m_max_length;
}

auto configs::batch_config::remove(std::size_t session_id) noexcept -> bool
{
    auto it = std::ranges::find_if(
        m_prompts,
        [session_id](const prompt_metadata& s) noexcept -> bool
        {
            return s.prompt_id() == session_id;
        });

    if (it == m_prompts.end()) { return false; }

    m_prompts.erase(it);
    --m_count;
    return true;
}
