cmake_minimum_required(VERSION 3.22.1)

# ---- CPU detection: ARM from the machine type, Intel/AMD from the vendor string.
# Override with -DCPU_TYPE=AMD|Intel|ARM (e.g. when cross-compiling).
if(NOT CPU_TYPE)
    execute_process(COMMAND uname -m OUTPUT_VARIABLE KAI_HOST_ARCH OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(KAI_HOST_ARCH MATCHES "^(aarch64|arm64|armv8)")
        set(CPU_TYPE "ARM")
    else()
        execute_process(
            COMMAND grep -m 1 "vendor_id" /proc/cpuinfo
            OUTPUT_VARIABLE CPU_VENDOR_OUTPUT
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(CPU_VENDOR_OUTPUT MATCHES "AuthenticAMD")
            set(CPU_TYPE "AMD")
        elseif(CPU_VENDOR_OUTPUT MATCHES "GenuineIntel")
            set(CPU_TYPE "Intel")
        endif()
    endif()
endif()
if(NOT CPU_TYPE MATCHES "^(AMD|Intel|ARM)$")
    message(FATAL_ERROR "Could not detect CPU type (got '${CPU_TYPE}'). Pass -DCPU_TYPE=AMD|Intel|ARM.")
endif()
set(CPU_TYPE "${CPU_TYPE}" CACHE STRING "Target CPU: AMD, Intel or ARM" FORCE)

if (CPU_TYPE STREQUAL "AMD")
    message(STATUS "Detected AMD CPU, using GCC with AMD-specific flags")
    set(CMAKE_CXX_COMPILER g++)
    set(CMAKE_C_COMPILER gcc)
elseif (CPU_TYPE STREQUAL "Intel")
    message(STATUS "Detected Intel CPU, using icpx with Intel-specific flags")
    # Needs Intel oneAPI: source setvars.sh (or the oneAPI VSCode extension) before running CMake.
    set(CMAKE_CXX_COMPILER icpx)
    set(CMAKE_C_COMPILER icx)
elseif (CPU_TYPE STREQUAL "ARM")
    message(STATUS "Detected ARM CPU, using armclang with ARM-specific flags")
    # Needs the Arm compiler: module use /opt/arm/modulefiles && module load acfl
    set(CMAKE_CXX_COMPILER armclang++)
    set(CMAKE_C_COMPILER armclang)
endif()

project(KAI_INTRINSICS LANGUAGES CXX)

if (CPU_TYPE STREQUAL "Intel")  
# Ensure the order, first oneAPI environment is sourced or loaded externally
# second CMAKE_CXX_COMPILER is set, then 
# third CMAKE project() call
# then fourth ie here, find_package
# otherwise, find_package will fail to find the correct compiler and environment
    find_package(IntelSYCL REQUIRED) 
endif()

if (CPU_TYPE STREQUAL "Intel")  
# Ensure the order, first oneAPI environment is sourced or loaded externally
# second CMAKE_CXX_COMPILER is set, then 
# third CMAKE project() call
# then fourth ie here, find_package
# otherwise, find_package will fail to find the correct compiler and environment
    find_package(IntelSYCL REQUIRED) 
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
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
    -march=native
    -mtune=native
    -mavx512f
    -D_GNU_SOURCE
    # -limf
)
set(KAI_AMD_FLAGS    
    -mavx512f 
    -mavx512vl 
    -mavx512bf16 
    -mavx512bw
    -D_GNU_SOURCE
    -march=znver5 # If doesn't work, try "znver4" 
    -mtune=znver5 
    -mno-avx512fp16
    -mno-amx-tile
    -mno-amx-int8
    -mno-amx-bf16
    -mno-amx-fp16
    -lstdc++
    -lm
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

set(KAI_AVX2_FLAGS
-mavx2
    -mfma
    -mavx
    -mavx2
    -mno-avx512f
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512vl
    -mno-avx512cd
    -mno-avx512bf16
    -mno-avx512ifma
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-avx512vnni
    -mno-avx512bitalg
    -mno-avx512vpopcntdq
    -mno-avx512vp2intersect
    -mtune=znver5
    -D_GNU_SOURCE
)

set(KAI_AVX128_FLAGS
    -msse4.1
    -mfma
    -mavx
    -mno-avx2
    -mno-avx512f
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512vl
    -mno-avx512cd
    -mno-avx512bf16
    -mno-avx512ifma
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-avx512vnni
    -mno-avx512bitalg
    -mno-avx512vpopcntdq
    -mno-avx512vp2intersect
    -mtune=znver5
    -D_GNU_SOURCE
)



set(KAI_OPT_FLAGS
    -Wall
    # -fopenmp
    # -qopenmp
    -fPIC
    -w
    -fvisibility=hidden
)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(KAI_LINK_LIBS
        OpenMP::OpenMP_CXX
        -lnuma
        # no tcmalloc in debug
    )
else()
    set(KAI_LINK_LIBS
        OpenMP::OpenMP_CXX
        -ltcmalloc
        -lnuma
    )
endif()
# ---- x86 SIMD level, picked from /proc/cpuinfo unless -DUSE_AVX2 / -DUSE_AVX128 are given.
if(CPU_TYPE STREQUAL "AMD" OR CPU_TYPE STREQUAL "Intel")
    file(STRINGS /proc/cpuinfo KAI_CPU_FLAGS REGEX "^flags" LIMIT_COUNT 1)
    set(KAI_CPU_FLAGS "${KAI_CPU_FLAGS} ")
endif()
if(CPU_TYPE STREQUAL "AMD" AND NOT DEFINED USE_AVX2 AND NOT DEFINED USE_AVX128)
    if(KAI_CPU_FLAGS MATCHES " avx512f ")
        message(STATUS "CPU has AVX-512F: using the AVX-512 path")
    elseif(KAI_CPU_FLAGS MATCHES " avx2 " AND KAI_CPU_FLAGS MATCHES " fma ")
        message(STATUS "CPU has no AVX-512F: using the AVX2 path")
        set(USE_AVX2 ON CACHE BOOL "Build with AVX2 instead of AVX-512")
    elseif(KAI_CPU_FLAGS MATCHES " sse4_1 " AND KAI_CPU_FLAGS MATCHES " fma ")
        message(STATUS "CPU has no AVX2: using the AVX128 (SSE4.1+FMA) path")
        set(USE_AVX128 ON CACHE BOOL "Build with AVX128 (SSE4.1+FMA) instead of AVX2/AVX-512")
    else()
        message(FATAL_ERROR "CPU supports none of AVX-512F, AVX2+FMA or SSE4.1+FMA")
    endif()
endif()
if(CPU_TYPE STREQUAL "Intel" AND NOT KAI_CPU_FLAGS MATCHES " avx512f ")
    message(WARNING "Intel CPU without AVX-512F: the Intel build assumes AVX-512 and will crash at runtime.")
endif()

option(USE_AVX2 "Build with AVX2 instead of AVX-512" OFF)
option(USE_AVX128 "Build with AVX128 (SSE4.1+FMA) narrow fallback path instead of AVX2/AVX-512" OFF)

if(USE_AVX128 AND USE_AVX2)
    message(WARNING "Both USE_AVX128 and USE_AVX2 are ON; USE_AVX2 takes priority")
endif()

set(KAI_PLATFORM_FLAGS "")
if(CPU_TYPE STREQUAL "AMD")
    if(USE_AVX2)
        message(STATUS "AMD build: using AVX2 fallback path")
        list(APPEND KAI_PLATFORM_FLAGS ${KAI_AVX2_FLAGS})
        add_definitions(-DAVX2_PLATFORM)
    elseif(USE_AVX128)
        message(STATUS "AMD build: using AVX128 (SSE4.1+FMA) fallback path")
        list(APPEND KAI_PLATFORM_FLAGS ${KAI_AVX128_FLAGS})
        add_definitions(-DAVX128_PLATFORM)
    else()
        message(STATUS "AMD build: using AVX512F path")
        list(APPEND KAI_PLATFORM_FLAGS ${KAI_AMD_FLAGS})
        add_definitions(-DAMD_PLATFORM)
    endif()
    list(APPEND KAI_LINK_LIBS -lm -lstdc++)
elseif(CPU_TYPE STREQUAL "Intel")
    list(APPEND KAI_PLATFORM_FLAGS ${KAI_INTEL_FLAGS})
    list(APPEND KAI_LINK_LIBS -limf -liomp5)
    add_definitions(-DINTEL_PLATFORM)
elseif(CPU_TYPE STREQUAL "ARM")
    list(APPEND KAI_PLATFORM_FLAGS ${KAI_ARM_FLAGS})
    list(APPEND KAI_LINK_LIBS -lm)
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
    target_compile_options(transformer PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})
    target_include_directories(transformer PRIVATE ${KAI_OBFUSCATED_INCLUDE_DIRS} ${MDSPAN_INCLUDE_DIR})
    target_compile_options(transformer PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})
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

    if(CPU_TYPE STREQUAL "AMD")
    file(GLOB AMX_TEST_SOURCES 
        "tests/core_tests/amx/*.cpp"
    )
    list(REMOVE_ITEM TEST_SOURCES ${AMX_TEST_SOURCES})
    message(STATUS "AMD build: excluding AMX-specific tests")
    endif()


    foreach(test_src ${TEST_SOURCES})
        get_filename_component(test_name ${test_src} NAME_WE)
        add_executable(${test_name} ${test_src} ${KAI_SOURCES})
        target_include_directories(${test_name} PRIVATE ${KAI_INCLUDE_DIRS} ${MDSPAN_INCLUDE_DIR})
        target_compile_options(${test_name} PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS} -fsanitize=address)
        target_link_options(${test_name} PRIVATE -fsanitize=address)
        target_link_libraries(${test_name} PRIVATE ${KAI_LINK_LIBS})
    endforeach()
endif()


option(KAI_BUILD_PARITY_TESTS "Build the x86/ARM kernel parity harness (kernel_parity.cpp is not in the repo yet)" OFF)

set(KAI_PLATFORM_FLAGS ${KAI_PLATFORM_FLAGS} CACHE INTERNAL "Platform compile flags")
add_subdirectory(src)
