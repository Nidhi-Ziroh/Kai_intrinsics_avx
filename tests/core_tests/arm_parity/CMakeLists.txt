# x86 <-> ARM bit-parity harness for the simd::dispatch surface.
#
# Deliberately does NOT link lib_kai_intrinsics_core: that library is compiled with
# ${KAI_INTEL_FLAGS} and will not build on ARM. The harness is header-only plus the
# two symbols it needs from src/optimizer/utils.cpp, so it builds on both machines.
#
#   cmake --build <build-dir> --target kernel_parity
#   ./kernel_parity emit  golden_x86.bin      # on the AMX machine
#   ./kernel_parity check golden_x86.bin      # on the SVE2 machine

add_executable(kernel_parity
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_parity.cpp
    ${CMAKE_SOURCE_DIR}/src/optimizer/utils.cpp)

target_include_directories(kernel_parity PRIVATE ${CMAKE_SOURCE_DIR}/src)

# ${KAI_PLATFORM_FLAGS} resolves to the Intel/AMD/ARM set chosen at the top level, so
# the same target builds on either machine. -fno-fast-math / -ffp-contract=off keep the
# harness's own double-precision reference IEEE-deterministic across architectures; the
# kernels under test are intrinsics and are unaffected.
target_compile_options(kernel_parity PRIVATE
    ${KAI_PLATFORM_FLAGS}
    ${KAI_OPT_FLAGS}
    -fno-fast-math
    -ffp-contract=off)

target_link_libraries(kernel_parity PRIVATE numa)

# `run` mode always exits 0; it is the smoke test. Parity itself is checked by
# `check <golden>` against a golden emitted on the other machine.
add_test(NAME kernel_parity COMMAND kernel_parity run)

# NOTE: model_planner's static initialiser logs "KAI_MODEL environment variable is not
# set" on stdout. It is harmless here (the planner is only consulted for num_threads
# inside the AMX packing loop) and the same lines appear on both machines. Do NOT set
# KAI_MODEL to silence it — that only makes the planner demand KAI_BUFFER_IN_SZ next.
