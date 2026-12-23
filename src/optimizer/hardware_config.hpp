#pragma once

#include "omp.h"
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <print>
#include <set>
#include <string>
#include <system_error>
#include <utility>
namespace configs {

    class hardware_config
    {
    public:
        ~hardware_config()                                             = default;
        hardware_config(hardware_config&&) noexcept                    = default;
        auto operator=(hardware_config&&) noexcept -> hardware_config& = default;

        static auto construct() noexcept -> hardware_config { return detect_mock(); }

        auto clone() const noexcept -> hardware_config { return *this; }

        auto cores() const noexcept -> std::size_t { return m_cores; }
        auto sockets() const noexcept -> std::size_t { return m_sockets; }

        auto numa_nodes() const noexcept -> std::size_t { return m_numa_nodes; }
        auto cores_per_numa() const noexcept -> std::size_t { return m_cores_per_numa; }
        auto cores_per_socket() const noexcept -> std::size_t { return m_cores / m_sockets; }

        auto get_node_id(std::size_t tid) const noexcept -> std::size_t
        {
            return tid / m_cores_per_numa;
        }

        auto l1_kb() const noexcept -> std::size_t { return m_l1_kb; }
        auto l2_kb() const noexcept -> std::size_t { return m_l2_kb; }
        auto l3_kb() const noexcept -> std::size_t { return m_l3_kb; }

        auto ram_mb() const noexcept -> std::size_t { return m_ram_mb; }

    private:
        hardware_config(
            std::size_t cores,
            std::size_t sockets,
            std::size_t numa_nodes,
            std::size_t cores_per_numa,
            std::size_t l1_kb,
            std::size_t l2_kb,
            std::size_t l3_kb,
            std::size_t ram_mb) noexcept
            : m_cores(cores),
              m_sockets(sockets),
              m_numa_nodes(numa_nodes),
              m_cores_per_numa(cores_per_numa),
              m_l1_kb(l1_kb),
              m_l2_kb(l2_kb),
              m_l3_kb(l3_kb),
              m_ram_mb(ram_mb)
        {
        }

        static auto detect() noexcept -> hardware_config;

        static auto detect_mock() noexcept -> hardware_config;

        hardware_config(const hardware_config&) noexcept                    = default;
        auto operator=(const hardware_config&) noexcept -> hardware_config& = default;

        std::size_t m_cores{};
        std::size_t m_sockets{};

        std::size_t m_numa_nodes{};
        std::size_t m_cores_per_numa{};

        std::size_t m_l1_kb{};
        std::size_t m_l2_kb{};
        std::size_t m_l3_kb{};

        std::size_t m_ram_mb{};
    };

} // namespace configs
