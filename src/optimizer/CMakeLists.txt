file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(lib_kai_intrinsics_optimizer ${SRC_FILES})
target_compile_options(lib_kai_intrinsics_optimizer PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})