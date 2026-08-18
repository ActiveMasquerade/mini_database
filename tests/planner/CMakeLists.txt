vectorlite_add_test(planner planner_test planner_test.cpp)

# The golden plans live next to the test rather than being embedded in it, so a
# deliberate plan change is a reviewable diff of expected output (SPEC 18).
target_compile_definitions(
  planner_test PRIVATE
  VECTORLITE_PLANNER_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
