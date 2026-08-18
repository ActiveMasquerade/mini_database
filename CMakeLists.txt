cmake_minimum_required(VERSION 3.25)

project(
  VectorLite
  VERSION 0.1.0
  DESCRIPTION "Embedded relational database engine with native vector search"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VECTORLITE_BUILD_TESTS "Build the GoogleTest suites" OFF)
option(VECTORLITE_BUILD_BENCHMARKS "Build the Google Benchmark suite" OFF)
option(VECTORLITE_WERROR "Treat warnings as errors" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()

# Always emit compile_commands.json; clang-tidy in CI consumes it (SPEC 22.1).
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(vectorlite_warnings INTERFACE)
target_compile_options(
  vectorlite_warnings
  INTERFACE -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wnon-virtual-dtor
            -Wcast-align
            -Wunused
            -Woverloaded-virtual
            -Wconversion
            -Wsign-conversion
            -Wdouble-promotion)
if(VECTORLITE_WERROR)
  target_compile_options(vectorlite_warnings INTERFACE -Werror)
endif()

# The single engine library. Subsystems register their sources via
# target_sources() from src/<subsystem>/CMakeLists.txt so the dependency rules
# in SPEC 4.1 stay a source-tree property rather than a link-graph one.
add_library(vectorlite)
add_library(VectorLite::vectorlite ALIAS vectorlite)
target_include_directories(
  vectorlite PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_link_libraries(vectorlite PRIVATE vectorlite_warnings)

add_subdirectory(src)

if(VECTORLITE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(VECTORLITE_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()
