file(GLOB MODEL_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

foreach(test_src ${MODEL_TEST_SOURCES})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} ${test_src})
    # core and components reference each other (core's gemm_parallel calls
    # operations::rope), so a single pass over the archives leaves undefined
    # symbols - RESCAN makes the linker revisit them until it converges.
    target_link_libraries(${test_name} PRIVATE
        "$<LINK_GROUP:RESCAN,lib_kai_intrinsics_components,lib_kai_intrinsics_core,lib_kai_intrinsics_optimizer>")
    target_compile_options(${test_name} PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})
    target_compile_definitions(${test_name} PRIVATE TEST_DATA_DIR="$CMAKE_CURRENT_SOURCE_DIR}/data")
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()