#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Namespaced because libnuma's <numa.h> already defines a global `struct bitmask`.
namespace utils {

/**
 * @brief Packed bitmask: one bit per position, 64 positions per uint64_t word.
 *
 * All bits start cleared; callers mark positions with set(). words() exposes
 * the packed storage so kernels can scan 64 positions per load.
 */
class bitmask
{
public:
    bitmask() = default;

    explicit bitmask(std::size_t size)
        : m_size(size), m_words((size + bits_per_word - 1) / bits_per_word, 0)
    {
    }

    auto set(std::size_t pos) noexcept -> void
    {
        m_words[pos / bits_per_word] |= (std::uint64_t{ 1 } << (pos % bits_per_word));
    }

    auto clear(std::size_t pos) noexcept -> void
    {
        m_words[pos / bits_per_word] &= ~(std::uint64_t{ 1 } << (pos % bits_per_word));
    }

    [[nodiscard]] auto test(std::size_t pos) const noexcept -> bool
    {
        return ((m_words[pos / bits_per_word] >> (pos % bits_per_word)) & 1U) != 0;
    }

    [[nodiscard]] auto size() const noexcept -> std::size_t { return m_size; }

    [[nodiscard]] auto words() const noexcept -> const std::vector<std::uint64_t>&
    {
        return m_words;
    }

private:
    static constexpr std::size_t bits_per_word = 64;

    std::size_t m_size{};
    std::vector<std::uint64_t> m_words;
};

} // namespace utils
