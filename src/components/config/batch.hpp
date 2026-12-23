#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace configs {
    class prompt_metadata
    {
    public:
        ~prompt_metadata()                                                 = default;
        prompt_metadata(prompt_metadata&& src) noexcept                    = default;
        auto operator=(prompt_metadata&& src) noexcept -> prompt_metadata& = default;

        static auto construct(
            std::size_t prompt_id,
            std::size_t input_size,
            std::size_t sequence_number,
            std::size_t start_index,
            std::size_t end_index,
            std::size_t partition_id,
            std::size_t max_length) noexcept -> prompt_metadata;

        auto clone() const noexcept -> prompt_metadata;

        auto prompt_id() /******/ const noexcept -> std::size_t { return m_prompt_id; }
        auto input_size() /***/ const noexcept -> std::size_t { return m_input_size; }
        auto sequence_number() /***/ const noexcept -> std::size_t { return m_sequence_number; }
        auto increment_sequence_number() noexcept -> void { ++m_sequence_number; }
        auto start_index() const noexcept -> std::size_t { return m_start_index; }
        auto end_index() /****/ const noexcept -> std::size_t { return m_end_index; }

        auto partition_id() /**/ const noexcept -> std::size_t { return m_partition_id; }
        auto max_length() /****/ const noexcept -> std::size_t { return m_max_length; }

        auto prefill_offset() const noexcept -> std::size_t { return m_prefill_offset; }
        auto set_prefill_offset(std::size_t offset) noexcept -> void { m_prefill_offset = offset; }

        auto operator==(const prompt_metadata& rhs) const noexcept -> bool;

        prompt_metadata(const prompt_metadata& src) noexcept                    = default;
        auto operator=(const prompt_metadata& src) noexcept -> prompt_metadata& = default;

    private:
        prompt_metadata(
            std::size_t prompt_id,
            std::size_t input_size,
            std::size_t sequence_number,
            std::size_t start_index,
            std::size_t end_index,
            std::size_t partition_id,
            std::size_t max_length) noexcept
            : m_prompt_id(prompt_id),
              m_input_size(input_size),
              m_sequence_number(sequence_number),
              m_start_index(start_index),
              m_end_index(end_index),
              m_partition_id(partition_id),
              m_max_length(max_length)
        {
        }

        std::size_t m_prompt_id;
        std::size_t m_input_size;
        std::size_t m_sequence_number;
        std::size_t m_start_index;
        std::size_t m_end_index;
        std::size_t m_partition_id;
        std::size_t m_max_length;
        std::size_t m_prefill_offset = 0;
    };
    class batch_config
    {
    public:
        ~batch_config()                                              = default;
        batch_config(batch_config&& src) noexcept                    = default;
        auto operator=(batch_config&& src) noexcept -> batch_config& = default;

        static auto construct() noexcept -> batch_config { return batch_config{}; }

        auto clone() const noexcept -> batch_config { return batch_config{ m_count, m_prompts }; }

        auto add(prompt_metadata s) noexcept -> void
        {
            m_prompts.push_back(std::move(s));
            ++m_count;
        }

        // Removes the session matching session_id, if present.
        // Returns true if a session was removed.
        auto remove(std::size_t session_id) noexcept -> bool;

        auto total_requests() /***/ const noexcept -> std::size_t { return m_count; }
        auto prompt_at(std::size_t index) -> prompt_metadata& { return m_prompts.at(index); }

        auto prompts() noexcept //
            -> std::vector<prompt_metadata>&
        {
            return m_prompts;
        }

        void reset() noexcept
        {
            m_prompts.clear();
            m_count = 0;
        }

        // Temperory fix
        batch_config() noexcept
            : m_count(0)
        {
        }

    private:
        batch_config(std::size_t count, std::vector<prompt_metadata> sessions) noexcept
            : m_count(count), m_prompts(std::move(sessions))
        {
        }

        batch_config(const batch_config& src) noexcept                    = default;
        auto operator=(const batch_config& src) noexcept -> batch_config& = default;

        std::size_t m_count;
        std::vector<prompt_metadata> m_prompts;
    };

} // namespace configs