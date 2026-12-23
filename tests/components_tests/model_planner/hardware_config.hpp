#include "components/planner/model_planner/hardware_config.hpp"
#include <print>

inline void print_hardware_info()
{
    auto hw = configs::hardware_config::construct();

    std::println("   Hardware Configuration     ");
    std::println("Physical Cores  : {}", hw.cores());
    std::println("Sockets         : {}", hw.sockets());
    std::println("NUMA Nodes      : {}", hw.numa_nodes());
    std::println("Cores per NUMA  : {}", hw.cores_per_numa());
    std::println("L1 Cache (KB)   : {}", hw.l1_kb());
    std::println("L2 Cache (KB)   : {}", hw.l2_kb());
    std::println("L3 Cache (KB)   : {}", hw.l3_kb());
    std::println("RAM (MB)        : {}", hw.ram_mb());
}
