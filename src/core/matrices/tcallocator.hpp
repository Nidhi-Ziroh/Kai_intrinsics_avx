#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gperftools/tcmalloc.h>
#include <new>
#include <numa.h>

template <typename T>
class tc_allocator
{
public:
    using value_type = T;
    int node{};

    tc_allocator() = default;

    explicit tc_allocator(int node_id)
        : node(node_id)
    {
    }

    [[nodiscard]]
    auto allocate(const std::size_t n) -> value_type*
    {
        // if (node == -1)
        // {
        //     auto* ptr = (value_type*)numa_alloc_interleaved(size * sizeof(value_type));
        //     return ptr;
        // }
        // auto* ptr = (value_type*)numa_alloc_onnode(size * sizeof(value_type), node);
        // return ptr;

        if (n > SIZE_MAX / sizeof(T)) { throw std::bad_alloc(); }
        void* p = tc_malloc(n * sizeof(T));
        if (!p) { throw std::bad_alloc(); }
        return static_cast<T*>(p);
    }

    void deallocate(value_type* ptr, [[maybe_unused]] std::size_t size) noexcept { tc_free(ptr); }

    // Required for C++ allocator compliance
    template <class U>
    struct rebind
    {
        using other = tc_allocator<U>;
    };

    // Equality operators
    auto operator==(const tc_allocator& other) const noexcept -> bool { return node == other.node; }
    auto operator!=(const tc_allocator& other) const noexcept -> bool { return !(*this == other); }
};