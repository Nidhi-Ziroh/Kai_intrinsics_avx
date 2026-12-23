#include "hardware_config.hpp"

#include "omp.h"
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <system_error>
#include <utility>

namespace configs {

    auto hardware_config::detect() noexcept -> hardware_config
    {
        namespace fs = std::filesystem;

        const fs::path cpu_root{ "/sys/devices/system/cpu" };

        std::set<std::pair<int, int>> cores;
        std::set<int> sockets;

        for (const auto& entry : fs::directory_iterator(cpu_root))
        {
            const auto name = entry.path().filename().string();

            if (!name.starts_with("cpu")) { continue; }
            if (name.size() <= 3 || (std::isdigit(name[3]) == 0)) { continue; }

            int socket = 0;
            int core   = 0;

            std::ifstream pkg(entry.path() / "topology/physical_package_id");
            std::ifstream core_file(entry.path() / "topology/core_id");

            if (pkg >> socket && core_file >> core)
            {
                sockets.insert(socket);
                cores.insert({ socket, core });
            }
        }

        const std::size_t physical_cores = cores.size();
        const std::size_t socket_count   = sockets.size();

        std::size_t numa_nodes = 0;
        const fs::path numa_root{ "/sys/devices/system/node" };

        if (fs::exists(numa_root))
        {
            for (const auto& entry : fs::directory_iterator(numa_root))
            {
                const auto name = entry.path().filename().string();
                if (name.starts_with("node")) { ++numa_nodes; }
            }
        }

        const std::size_t cores_per_numa = (numa_nodes > 0) ? physical_cores / numa_nodes : 0;

        std::size_t l1_kb = 0;
        std::size_t l2_kb = 0;
        std::size_t l3_kb = 0;

        const fs::path cache_root{ "/sys/devices/system/cpu/cpu0/cache" };

        if (fs::exists(cache_root))
        {
            for (const auto& entry : fs::directory_iterator(cache_root))
            {
                std::ifstream level_file(entry.path() / "level");
                std::ifstream size_file(entry.path() / "size");

                int level = 0;
                std::string size_str;

                if (!(level_file >> level) || !(size_file >> size_str)) { continue; }

                const std::size_t size_kb = std::stoul(size_str.substr(0, size_str.size() - 1));

                if (level == 1) { l1_kb = size_kb; }
                else if (level == 2) { l2_kb = size_kb; }
                else if (level == 3) { l3_kb = size_kb; }
            }
        }

        std::size_t ram_mb = 0;

        std::ifstream meminfo("/proc/meminfo");
        std::string line;

        while (std::getline(meminfo, line))
        {
            if (line.starts_with("MemTotal"))
            {
                const auto pos = line.find(':');
                const auto kb  = std::stoul(line.substr(pos + 1));
                ram_mb         = kb / 1024;
                break;
            }
        }

        return hardware_config{ physical_cores, socket_count, numa_nodes, cores_per_numa,
                                l1_kb,          l2_kb,        l3_kb,      ram_mb };
    }

    auto hardware_config::detect_mock() noexcept -> hardware_config
    {
        auto max_threads = static_cast<std::size_t>(omp_get_max_threads());
        const char* val  = std::getenv("OMP_NUM_THREADS");
        if (val != nullptr && val[0] != '\0')
        {
            std::size_t n{};
            auto [ptr, ec] = std::from_chars(val, val + std::strlen(val), n);
            if (ec == std::errc{} && n > 0) { max_threads = n; }
        }

        // AMD EPYC 128c: 8 CCDs, taken as 4 sockets x 2 NUMA nodes of 16
        // cores, so cores_per_socket() == 32 spans one CCD pair.
        if (max_threads == 128) { return hardware_config{ 128, 4, 8, 16, 0, 0, 0, 0 }; }
        if (max_threads == 96) { return hardware_config{ 96, 2, 4, 24, 0, 0, 0, 0 }; }
        if (max_threads == 72) { return hardware_config{ 72, 1, 1, 72, 0, 0, 0, 0 }; }
        if (max_threads == 48) { return hardware_config{ 48, 1, 2, 24, 0, 0, 0, 0 }; }
        if (max_threads == 8) { return hardware_config{ 8, 1, 1, 8, 0, 0, 0, 0 }; }

        return hardware_config{ 24, 1, 1, 24, 0, 0, 0, 0 };
    }

} // namespace configs
