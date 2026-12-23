file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(lib_kai_intrinsics_runtime ${SRC_FILES})
target_link_libraries(lib_kai_intrinsics_runtime PRIVATE lib_kai_intrinsics_components lib_kai_intrinsics_models)
target_compile_options(lib_kai_intrinsics_runtime PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})
