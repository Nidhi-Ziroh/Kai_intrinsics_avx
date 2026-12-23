file(GLOB CONFIG_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

foreach(test_src ${CONFIG_TEST_SOURCES})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE lib_kai_intrinsics_components)
    target_compile_options(${test_name} PRIVATE ${KAI_PLATFORM_FLAGS} ${KAI_OPT_FLAGS})
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
