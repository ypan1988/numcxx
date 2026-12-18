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
option(NUMCXX_ENABLE_EXAMPLES   "Build examples."            Off)
option(NUMCXX_ENABLE_BENCHMARKS "Build benchmarks."          Off)
option(NUMCXX_ENABLE_CLANG_TIDY "Enable clang-tidy analysis" Off)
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
# Find OpenBLAS - cross-platform support
# ------------------------------------------------------------
if(WIN32)
    # Windows uses precompiled OpenBLAS
    set(OPENBLAS_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/openblas)
    set(OPENBLAS_INCLUDE_DIR ${OPENBLAS_ROOT}/include)
    set(OPENBLAS_LIBRARY_DIR ${OPENBLAS_ROOT}/lib)
    set(OPENBLAS_BIN_DIR ${OPENBLAS_ROOT}/bin)
    if(MSVC)
        set(OPENBLAS_IMPLIB ${OPENBLAS_LIBRARY_DIR}/libopenblas.lib)
    else()
        set(OPENBLAS_IMPLIB ${OPENBLAS_LIBRARY_DIR}/libopenblas.dll.a)
    endif()

    add_library(numcxx::blas SHARED IMPORTED)
    set_target_properties(numcxx::blas PROPERTIES
        IMPORTED_IMPLIB   "${OPENBLAS_IMPLIB}"
        IMPORTED_LOCATION  "${OPENBLAS_BIN_DIR}/libopenblas.dll"
        INTERFACE_INCLUDE_DIRECTORIES "${OPENBLAS_INCLUDE_DIR}"
    )
elseif(APPLE)
    # macOS uses Accelerate framework
    find_library(ACCELERATE_LIBRARY Accelerate REQUIRED)
    message(STATUS "Found Accelerate: ${ACCELERATE_LIBRARY}")

    add_library(numcxx::blas INTERFACE IMPORTED)
    target_link_libraries(numcxx::blas INTERFACE ${ACCELERATE_LIBRARY})
else()
    # Linux uses pkg-config to find OpenBLAS
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(OPENBLAS REQUIRED openblas)

    add_library(numcxx::blas INTERFACE IMPORTED)
    target_include_directories(numcxx::blas INTERFACE ${OPENBLAS_INCLUDE_DIRS})
    target_link_libraries(numcxx::blas INTERFACE ${OPENBLAS_LINK_LIBRARIES})
endif()

# Copy runtime DLLs from linked targets (Windows specific).
function(copy_runtime_dlls target_name)
    if(WIN32)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:${target_name}>
                "$<TARGET_FILE_DIR:${target_name}>"
            COMMAND_EXPAND_LISTS
            COMMENT "Copying runtime DLLs for ${target_name}"
        )
    endif()
endfunction()

# ------------------------------------------------------------
# Header-only library
# ------------------------------------------------------------

add_library(numcxx INTERFACE)
add_library(numcxx::numcxx ALIAS numcxx)

target_include_directories(numcxx
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/numcxx_deps/mdspan>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/numcxx_deps/stdblas>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/numcxx_deps/stdblas/experimental>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/numcxx_deps/mdspan>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/numcxx_deps/stdblas>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/numcxx_deps/stdblas/experimental>
)

target_compile_features(numcxx INTERFACE cxx_std_20)
target_link_libraries(numcxx INTERFACE numcxx::blas)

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

if(WIN32)
    install(
        DIRECTORY "${OPENBLAS_INCLUDE_DIR}/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/numcxx_deps/openblas"
    )
    install(
        FILES
            "${OPENBLAS_LIBRARY_DIR}/libopenblas.lib"
            "${OPENBLAS_LIBRARY_DIR}/libopenblas.dll.a"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    install(
        FILES "${OPENBLAS_BIN_DIR}/libopenblas.dll"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/numcxxConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/numcxxConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numcxx
    PATH_VARS CMAKE_INSTALL_BINDIR CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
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
# Demo executable
# ------------------------------------------------------------
add_executable(demo src/demo.cpp)
target_link_libraries(demo PRIVATE numcxx::numcxx)
copy_runtime_dlls(demo)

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
