file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(lib_kai_intrinsics_components ${SRC_FILES})
target_link_libraries(lib_kai_intrinsics_components PRIVATE lib_kai_intrinsics_core lib_kai_intrinsics_optimizer)
target_compile_options(lib_kai_intrinsics_components PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})