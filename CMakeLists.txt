cmake_minimum_required (VERSION 3.21)

# ------------------------------------------------------------
# MSVC hot reload support
# ------------------------------------------------------------
if (POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<AND:$<C_COMPILER_ID:MSVC>,$<CXX_COMPILER_ID:MSVC>>,$<$<CONFIG:Debug,RelWithDebInfo>:EditAndContinue>,$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>>")
endif()


# ------------------------------------------------------------
# Project
# ------------------------------------------------------------
project (
    "numcxx"
    VERSION 0.0.0
    LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# ------------------------------------------------------------
# Options
# ------------------------------------------------------------

option(NUMCXX_ENABLE_TESTS      "Enable tests."              Off)
if (PROJECT_IS_TOP_LEVEL)
  set(NUMCXX_ENABLE_EXAMPLES_DEFAULT ON)
else()
  set(NUMCXX_ENABLE_EXAMPLES_DEFAULT OFF)
endif()
option(NUMCXX_ENABLE_EXAMPLES   "Build examples."            ${NUMCXX_ENABLE_EXAMPLES_DEFAULT})
option(NUMCXX_ENABLE_BENCHMARKS "Build benchmarks."          Off)
option(NUMCXX_ENABLE_CLANG_TIDY "Enable clang-tidy analysis" Off)
option(NUMCXX_DEFAULT_LAYOUT_LEFT "Use column-major layout as the default layout." Off)
option(NUMCXX_ENABLE_COVERAGE   "Enable code coverage"       Off)

if (NUMCXX_ENABLE_CLANG_TIDY)
  find_program(CLANG_TIDY_EXE NAMES clang-tidy)

  if (CLANG_TIDY_EXE)
    message(STATUS "clang-tidy enabled: ${CLANG_TIDY_EXE}")
    set(CLANG_TIDY_COMMAND
      ${CLANG_TIDY_EXE}
      -checks=bugprone-*,performance-*,modernize-*,readability-*
      -warnings-as-errors=*
    )
  else()
    message(WARNING "NUMCXX_ENABLE_CLANG_TIDY is ON but clang-tidy was not found")
  endif()
endif()

if (NUMCXX_ENABLE_COVERAGE)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(--coverage -O0)
    add_link_options(--coverage)
    message(STATUS "Code coverage enabled for ${CMAKE_CXX_COMPILER_ID}")
  else()
    message(WARNING, "Code coverage is only supported with GCC or Clang.")
  endif()
endif()

# ------------------------------------------------------------
# Header-only library
# ------------------------------------------------------------

add_library(numcxx INTERFACE)
add_library(numcxx::numcxx ALIAS numcxx)

target_include_directories(numcxx
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/numcxx_deps/mdspan>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/numcxx_deps/mdspan>
)

target_compile_features(numcxx INTERFACE cxx_std_20)

if (NUMCXX_DEFAULT_LAYOUT_LEFT)
  target_compile_definitions(numcxx INTERFACE NUMCXX_DEFAULT_LAYOUT_LEFT)
endif()

install(
    DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(TARGETS numcxx
    EXPORT numcxxTargets
)

install(EXPORT numcxxTargets
    FILE numcxxTargets.cmake
    NAMESPACE numcxx::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numcxx
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/numcxxConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/numcxxConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numcxx
)

# Version 0.0.0 has no declared compatibility range, so require exact matches.
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/numcxxConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/numcxxConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/numcxxConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numcxx
)

# ------------------------------------------------------------
# Example executable
# ------------------------------------------------------------
if (NUMCXX_ENABLE_EXAMPLES)
  add_executable(example examples/example.cpp)
  target_link_libraries(example PRIVATE numcxx::numcxx)
endif()

# ------------------------------------------------------------
# Testing
# ------------------------------------------------------------
if (NUMCXX_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if (NUMCXX_ENABLE_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
