# The report writer does not link the engine — it translates one JSON shape into
# another — so its test compiles the source directly rather than depending on
# the benchmark target, which needs Google Benchmark and is opt-in.
vectorlite_add_test(benchmark report_writer_test report_writer_test.cpp
                    ${CMAKE_SOURCE_DIR}/benchmark/report_writer.cpp)
target_include_directories(report_writer_test
                           PRIVATE ${CMAKE_SOURCE_DIR}/benchmark)
