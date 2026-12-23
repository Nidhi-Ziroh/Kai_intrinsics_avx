cmake_minimum_required(VERSION 3.22.1)

set(CPU_TYPE)
if (UNIX)
    execute_process(
        COMMAND grep -m 1 "vendor_id" /proc/cpuinfo
        OUTPUT_VARIABLE CPU_VENDOR_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(CPU_VENDOR_OUTPUT MATCHES "AuthenticAMD")
        set(CPU_TYPE "AMD")
    elseif(CPU_VENDOR_OUTPUT MATCHES "GenuineIntel")
        set(CPU_TYPE "Intel")
    elseif (CPU_VENDOR_OUTPUT MATCHES "")
        set(CPU_TYPE "ARM")
        message(STATUS "Empty CPU Vendor ID defaults to ARM platform config!")
    endif()
endif()

if (CPU_TYPE STREQUAL "AMD")
    message(STATUS "Detected AMD CPU, using GCC with AMD-specific flags")

    find_program(KAI_CXX_DRIVER NAMES g++-15 g++-14 g++-13 g++ REQUIRED)
    find_program(KAI_C_DRIVER   NAMES gcc-15 gcc-14 gcc-13 gcc REQUIRED)
    set(CMAKE_CXX_COMPILER ${KAI_CXX_DRIVER})
    set(CMAKE_C_COMPILER ${KAI_C_DRIVER})
elseif (CPU_TYPE STREQUAL "Intel")
    message(STATUS "Detected Intel CPU, using icpx with Intel-specific flags")
    # Install Intel oneAPI DPC++/C++ Compiler and 
    # either: source setvars.sh in your shell before running CMake:
    # or
    # Install Intel oneAPI Toolkit VSCode Extension and initialize the default env
    set(CMAKE_CXX_COMPILER icpx)
    set(CMAKE_C_COMPILER icx)
elseif (CPU_TYPE STREQUAL "ARM")
    message(STATUS "Detected ARM CPU, using armclang with ARM-specific flags")
    # Add to ~/.bashrc:
    # module use /opt/arm/modulefiles (or <path_to_arm_compiler>/modulefiles)
    # module load acfl
    # then preferably, restart/logout-login when doing for the first time
    set(CMAKE_CXX_COMPILER armclang++)
    set(CMAKE_C_COMPILER armclang)
endif()

if(CPU_TYPE STREQUAL "AMD")
    set(_kai_parity_default OFF)
else()
    set(_kai_parity_default ON)
endif()
option(KAI_BUILD_PARITY_TESTS "Build the x86/ARM kernel parity harness" ${_kai_parity_default})

project(KAI_INTRINSICS LANGUAGES CXX)

if (CPU_TYPE STREQUAL "Intel")  
# Ensure the order, first oneAPI environment is sourced or loaded externally
# second CMAKE_CXX_COMPILER is set, then 
# third CMAKE project() call
# then fourth ie here, find_package
# otherwise, find_package will fail to find the correct compiler and environment
    # find_package(IntelSYCL REQUIRED) 
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED On)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set default build type to Debug if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose build type" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")


message(STATUS "C++ compiler set to: ${CMAKE_CXX_COMPILER}")

# Add OpenMP support if available
find_package(OpenMP)

if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    message(STATUS "OpenMP found at: ${OpenMP_CXX_LIBRARIES}")
else()
    message(STATUS "Cannot find OpenMP")
endif()


set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


# Add common compilation flags
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -Wall -Wconversion -Wpedantic -Wextra -Werror -DENABLE_LOGGING -DLOG_LEVEL=3 -fsanitize=address -g")
# For ARM systems, use -O3 instead of -Ofast due to SVE vector operation compiler issues
if (CPU_TYPE STREQUAL "ARM")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG -fomit-frame-pointer")
else()
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Ofast -DNDEBUG -fomit-frame-pointer")
endif()

# Option to build shared or static library
option(BUILD_SHARED_LIBS "Build kai_runtime as a shared library (.so) or only executable if OFF" OFF)



# Gather sources and headers for shared library (src_obfuscated)
file(GLOB_RECURSE KAI_OBFUSCATED_SOURCES "src/*.cpp")
list(FILTER KAI_OBFUSCATED_SOURCES EXCLUDE REGEX "models/qwen3-1\\.7B/")
file(GLOB_RECURSE KAI_OBFUSCATED_HEADERS "src/*.h" "src/*.hpp")
set(KAI_OBFUSCATED_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src")

foreach(header ${KAI_OBFUSCATED_HEADERS})
    get_filename_component(dir ${header} DIRECTORY)
    list(APPEND KAI_OBFUSCATED_INCLUDE_DIRS ${dir})
endforeach()

list(REMOVE_DUPLICATES KAI_OBFUSCATED_INCLUDE_DIRS)

# Gather sources and headers for executable/tests (src)
file(GLOB_RECURSE KAI_SOURCES "src/*.cpp")
file(GLOB_RECURSE KAI_HEADERS "src/*.h" "src/*.hpp")
set(KAI_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src")

foreach(header ${KAI_HEADERS})
    get_filename_component(dir ${header} DIRECTORY)
    list(APPEND KAI_INCLUDE_DIRS ${dir})
endforeach()

list(REMOVE_DUPLICATES KAI_INCLUDE_DIRS)

# Intel/AVX/AMX flags (as a list, not a single string)
set(KAI_INTEL_FLAGS
    -mavx512bf16
    -mavx512fp16
    -mamx-tile
    -mamx-int8
    -mamx-tile
    -mamx-bf16
    -mavx
    -mavx512fp16
    -mamx-tile
    -march=native
    -mtune=native
    -mavx512f
    -D_GNU_SOURCE
    # -limf
)

include(CheckCXXCompilerFlag)
set(KAI_AMD_ARCH "x86-64-v4")
foreach(zen_arch znver5 znver4 znver3)
    string(TOUPPER "KAI_HAS_ARCH_${zen_arch}" _zen_cache_var)
    check_cxx_compiler_flag("-march=${zen_arch}" ${_zen_cache_var})
    if(${_zen_cache_var})
        set(KAI_AMD_ARCH ${zen_arch})
        break()
    endif()
endforeach()
message(STATUS "AMD target architecture: ${KAI_AMD_ARCH}")

set(KAI_AMD_FLAGS
    -mavx512f
    -mavx512vl
    -mavx512bf16
    -mavx512bw
    -D_GNU_SOURCE
    -march=${KAI_AMD_ARCH}
    -mtune=${KAI_AMD_ARCH}
    # -limf
)
# KAI_ARM_NO_SVE builds the NEON-only backend (ops<neon_tag>) instead of SVE2.
# Without +sve the compiler rejects sve_ops.hpp outright, so dispatcher.hpp guards
# every SVE structure on __ARM_FEATURE_SVE and the aliases fall through to NEON.
option(KAI_ARM_NO_SVE "Build the ARM NEON backend instead of SVE2" ON)

if(KAI_ARM_NO_SVE)
    set(KAI_ARM_FLAGS
        -march=armv8.6-a+simd+bf16+i8mm
        -mcpu=neoverse-v2
    )
else()
    set(KAI_ARM_FLAGS
        -march=armv8.6-a+simd+sve+sve2+bf16+i8mm # When these options don't work, the compiler ususally crashes
        -mcpu=neoverse-v2
    )
endif()

set(KAI_OPT_FLAGS
    -Wall
    # -fopenmp
    # -qopenmp
    -fPIC
    -w
    -fvisibility=hidden
)

# Libraries common to every platform.
set(KAI_LINK_LIBS
    OpenMP::OpenMP_CXX
    -ltcmalloc
    -lnuma
)

# -limf (Intel Math Library) and -liomp5 (Intel OpenMP) ship with the Intel
# toolchain only; on ARM the Arm compiler supplies libm/libomp instead.
if(CPU_TYPE STREQUAL "Intel")
    list(APPEND KAI_LINK_LIBS -limf -liomp5)
else()
    list(APPEND KAI_LINK_LIBS -lm)
endif()

set(LIST KAI_PLATFORM_FLAGS "")
if(CPU_TYPE STREQUAL "AMD")
    list(APPEND KAI_PLATFORM_FLAGS ${KAI_AMD_FLAGS})
    add_definitions(-DAMD_PLATFORM)
elseif(CPU_TYPE STREQUAL "Intel")
    list(APPEND KAI_PLATFORM_FLAGS ${KAI_INTEL_FLAGS})
    add_definitions(-DINTEL_PLATFORM)
elseif (CPU_TYPE STREQUAL "ARM")
    list(APPEND KAI_PLATFORM_FLAGS ${KAI_ARM_FLAGS})
    add_definitions(-DARM_PLATFORM)
endif()

if(BUILD_SHARED_LIBS)
    add_library(transformer SHARED ${KAI_OBFUSCATED_SOURCES})
    set_target_properties(transformer PROPERTIES
        OUTPUT_NAME kai_runtime
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    )
    target_include_directories(transformer PRIVATE ${KAI_OBFUSCATED_INCLUDE_DIRS} ${MDSPAN_INCLUDE_DIR})
    target_compile_options(transformer PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS} )
    target_link_options(transformer PRIVATE -s)
    target_link_libraries(transformer PRIVATE ${KAI_LINK_LIBS})

    # Copy headers to include/ after build
    add_custom_command(TARGET transformer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/include
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${KAI_OBFUSCATED_HEADERS} ${CMAKE_BINARY_DIR}/include
        COMMENT "Copying header files to include directory"
    )
else()
    enable_testing()
    add_subdirectory(tests)
    # Create an executable for each test .cpp file in tests/
    file(GLOB TEST_SOURCES "tests/*.cpp")

    foreach(test_src ${TEST_SOURCES})
        get_filename_component(test_name ${test_src} NAME_WE)
        add_executable(${test_name} ${test_src} ${KAI_SOURCES})
        target_include_directories(${test_name} PRIVATE ${KAI_INCLUDE_DIRS} ${MDSPAN_INCLUDE_DIR})
        target_compile_options(${test_name} PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS} )
        target_link_options(${test_name} PRIVATE ${KAI_LINK_LIBS} -fsanitize=address)
    endforeach()
endif()

add_subdirectory(src)