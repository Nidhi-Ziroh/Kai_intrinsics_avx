add_subdirectory(core)
add_subdirectory(components)
add_subdirectory(optimizer)
add_subdirectory(models)
add_subdirectory(runtime)

# Headers are included both path-qualified ("core/kernel/elementwise.hpp") and
# by bare name ("matrix.hpp"), so these targets need the same flattened header
# search path that the top-level kai_runtime target uses.
target_include_directories(lib_kai_intrinsics_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${KAI_INCLUDE_DIRS})
target_include_directories(lib_kai_intrinsics_components PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${KAI_INCLUDE_DIRS})
target_include_directories(lib_kai_intrinsics_optimizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${KAI_INCLUDE_DIRS})
target_include_directories(lib_kai_intrinsics_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${KAI_INCLUDE_DIRS})
target_include_directories(lib_kai_intrinsics_models ${KAI_MODELS_SCOPE} ${CMAKE_CURRENT_SOURCE_DIR} ${KAI_INCLUDE_DIRS})