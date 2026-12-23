file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(lib_kai_intrinsics_core ${SRC_FILES})
target_link_libraries(lib_kai_intrinsics_core  PRIVATE  lib_kai_intrinsics_optimizer PUBLIC numa)
target_compile_options(lib_kai_intrinsics_core PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})
