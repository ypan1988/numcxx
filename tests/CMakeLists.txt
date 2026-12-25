include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

set(TEST_TARGETS
    test_error_handling
    test_slice
    test_slice_normalize
    test_slicing
    test_basic
    test_iterator
    test_expression_construction
    test_reduction
    test_storage
    test_ndarray_fixed
    test_assign
    test_element_access
    test_ndarray_nested_init
    test_ndarray_unary
    test_ndarray_compound
    test_mask_view
    test_et
    test_et_binary_op
    test_et_binary_fn
    test_et_unary_op
    test_et_layout
    test_indirect_view_ix
    test_native_selectors
    test_indirect_descriptor
    test_view_materialization
)

foreach(TEST_TARGET IN LISTS TEST_TARGETS)
    add_executable(${TEST_TARGET} ${TEST_TARGET}.cpp)

    target_link_libraries(${TEST_TARGET}
        PRIVATE
            numcxx::numcxx
            GTest::gtest_main
    )

    include(GoogleTest)
    gtest_discover_tests(${TEST_TARGET} DISCOVERY_TIMEOUT 30)
endforeach()

# Public input validation must not disappear when internal assertions are disabled.
add_executable(test_error_handling_no_debug test_error_handling.cpp)
target_compile_definitions(test_error_handling_no_debug PRIVATE NUMCXX_NO_DEBUG)
target_link_libraries(test_error_handling_no_debug
    PRIVATE
        numcxx::numcxx
        GTest::gtest_main
)
include(GoogleTest)
gtest_discover_tests(test_error_handling_no_debug
    DISCOVERY_TIMEOUT 30
    TEST_PREFIX "NoDebug."
)
