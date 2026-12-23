#pragma once

#include <cstddef>
#include <numa.h>
#include <print>

template <typename T>
class numa_allocator
{
public:
    using value_type = T;
    int node{};

    numa_allocator() = default;

    explicit numa_allocator(int node_id)
        : node(node_id)
    {
    }

    [[nodiscard]]
    auto allocate(const std::size_t size) -> value_type*
    {
        node = -1;
        if (node == -1)
        {
            auto* ptr = (value_type*)numa_alloc_interleaved(size * sizeof(value_type));
            return ptr;
        }
        auto* ptr = (value_type*)numa_alloc_onnode(size * sizeof(value_type), node);
        return ptr;
    }

    void deallocate(value_type* ptr, std::size_t size) noexcept
    {
        // size is an element count (mirroring allocate); numa_free takes bytes.
        numa_free(ptr, size * sizeof(value_type));
    }

    // Required for C++ allocator compliance
    template <class U>
    struct rebind
    {
        using other = numa_allocator<U>;
    };

    // Equality operators
    auto operator==(const numa_allocator& other) const noexcept -> bool
    {
        return node == other.node;
    }
    auto operator!=(const numa_allocator& other) const noexcept -> bool
    {
        return !(*this == other);
    }
};