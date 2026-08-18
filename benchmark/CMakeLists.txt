# benchmark/main.cpp is written against the M6+ public surface
# (storage/database.hpp, execution/, vector/). Until those headers exist the
# target cannot compile, so it stays disabled rather than breaking configure
# for everyone who passes -DVECTORLITE_BUILD_BENCHMARKS=ON. It enables itself
# as soon as the header lands.
if(NOT EXISTS ${PROJECT_SOURCE_DIR}/include/storage/database.hpp)
  message(
    STATUS
      "VectorLite: benchmark target disabled until include/storage/database.hpp exists (SPEC M6)"
  )
  return()
endif()

include(FetchContent)

FetchContent_Declare(
  benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.9.1
  GIT_SHALLOW TRUE)
set(BENCHMARK_ENABLE_TESTING
    OFF
    CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL
    OFF
    CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

add_executable(vectorlite_benchmark main.cpp)
target_link_libraries(vectorlite_benchmark PRIVATE vectorlite
                                                   benchmark::benchmark)

add_executable(report_writer report_writer.cpp report_writer_main.cpp)
target_link_libraries(report_writer PRIVATE vectorlite_warnings)
