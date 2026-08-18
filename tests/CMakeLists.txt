include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE)
set(INSTALL_GTEST
    OFF
    CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

# One test target per subsystem (SPEC 18). Binaries land in
# build/tests/<subsystem>/<name>, which is the path CI invokes directly for the
# B+Tree property fuzzer.
function(vectorlite_add_test subsystem name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE vectorlite vectorlite_warnings
                                        GTest::gtest_main)
  # So a subsystem's tests can share a fixture header with each other, and
  # every suite can reach tests/support/ for the shared temp-database fixture.
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                             ${CMAKE_SOURCE_DIR}/tests)
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                           ${CMAKE_CURRENT_BINARY_DIR})
  gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
endfunction()

# Same, but the test provides its own main() — used where a target needs its
# own command-line flags, as the B+Tree fuzzer does for --fuzz-iterations
# (SPEC 22.1 invokes it that way).
function(vectorlite_add_test_custom_main subsystem name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE vectorlite vectorlite_warnings
                                        GTest::gtest)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                             ${CMAKE_SOURCE_DIR}/tests)
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                           ${CMAKE_CURRENT_BINARY_DIR})
  gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
endfunction()

add_subdirectory(common)
add_subdirectory(util)
add_subdirectory(storage)
add_subdirectory(pager)
add_subdirectory(btree)
add_subdirectory(catalog)
add_subdirectory(parser)
add_subdirectory(planner)
add_subdirectory(execution)
add_subdirectory(transaction)
add_subdirectory(vector)
add_subdirectory(benchmark)
