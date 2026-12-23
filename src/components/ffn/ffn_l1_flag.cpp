#include "ffn_l1_flag.hpp"

#include "optimizer/utils.hpp"

#include <print>

namespace component {

    auto ffn_l1_enabled() noexcept -> bool
    {
        static const bool enabled = []
        {
            const bool on = get_env_size("KAI_OPT_L1", 0).value_or(0) != 0;
            if (on) { std::println("[INFO] KAI_OPT_L1 active"); }
            return on;
        }();
        return enabled;
    }

} // namespace component
