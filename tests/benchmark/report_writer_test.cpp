// tests/benchmark/report_writer_test.cpp
//
// The report writer is on the Definition of Done (SPEC 21.2: "benchmark suite
// runs green and publishes to benchmark-history.json"), and it contains the one
// piece of hand-rolled parsing in the project. A malformed conversion here does
// not fail a build — it publishes wrong numbers to a dashboard, which is far
// harder to notice — so the JSON reader is tested against output in the shape
// Google Benchmark actually emits.

#include "report_writer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "support/temp_database.hpp"

namespace vectorlite::bench {
namespace {

using MapEntry = std::pair<std::string, MetricMapping>;

// A cut-down but structurally faithful copy of --benchmark_format=json output:
// a context object that must be skipped, string and numeric fields, and
// counters alongside the built-in timings.
constexpr const char* kRawJson = R"({
  "context": {
    "date": "2026-08-11T09:00:00+00:00",
    "host_name": "runner",
    "num_cpus": 8,
    "library_build_type": "release",
    "caches": [
      { "type": "Data", "level": 1, "size": 32768 }
    ]
  },
  "benchmarks": [
    {
      "name": "BM_ParseRepresentativeSelect",
      "family_index": 0,
      "run_type": "iteration",
      "iterations": 400000,
      "real_time": 1.4623999999999999e+00,
      "cpu_time": 1.4600000000000000e+00,
      "time_unit": "us"
    },
    {
      "name": "BM_InsertLatency",
      "family_index": 1,
      "run_type": "iteration",
      "iterations": 8000,
      "real_time": 6.5328356713338025e+01,
      "time_unit": "us",
      "p50_us": 6.1254000000000000e+01,
      "p99_us": 1.2544100000000000e+02
    },
    {
      "name": "BM_SomethingUnmapped",
      "family_index": 2,
      "run_type": "iteration",
      "iterations": 10,
      "real_time": 5.0,
      "time_unit": "ms"
    }
  ]
})";

class ReportWriterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = testing_support::TempDirForCurrentTest("report_writer");
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    raw_ = (dir_ / "raw.json").string();
    out_ = (dir_ / "result.json").string();
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void WriteRaw(const std::string& text) {
    std::ofstream file(raw_, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(file);
    file << text;
  }

  [[nodiscard]] std::string ReadOut() {
    std::ifstream file(out_, std::ios::binary);
    EXPECT_TRUE(file);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
  }

  static std::vector<MapEntry> Mapping() {
    return {
        {"BM_ParseRepresentativeSelect", {"parse_time_us", "us", false, ""}},
        {"BM_InsertLatency", {"insert_latency_p50_us", "us", false, "p50_us"}},
        {"BM_InsertLatency", {"insert_latency_p99_us", "us", false, "p99_us"}},
    };
  }

  std::filesystem::path dir_;
  std::string raw_;
  std::string out_;
};

TEST_F(ReportWriterTest, ReadsTimingsAndCounters) {
  WriteRaw(kRawJson);
  auto result = BuildRunResult(raw_, "vectorlite", "abc123", "main",
                               "https://ci/run/1", Mapping());
  ASSERT_TRUE(result.has_value());

  EXPECT_EQ(result->project, "vectorlite");
  EXPECT_EQ(result->commit, "abc123");
  EXPECT_EQ(result->branch, "main");
  EXPECT_EQ(result->ci_run_url, "https://ci/run/1");
  EXPECT_EQ(result->build_type, "Release");
  EXPECT_FALSE(result->timestamp.empty());

  ASSERT_EQ(result->metrics.size(), 3U);
  // A metric with no counter reads the benchmark's own wall time...
  EXPECT_EQ(result->metrics[0].name, "parse_time_us");
  EXPECT_NEAR(result->metrics[0].value, 1.4624, 1e-6);
  EXPECT_FALSE(result->metrics[0].higher_is_better);
  // ...and one with a counter reads that instead, which is how a single
  // benchmark feeds two schema metrics.
  EXPECT_EQ(result->metrics[1].name, "insert_latency_p50_us");
  EXPECT_NEAR(result->metrics[1].value, 61.254, 1e-6);
  EXPECT_EQ(result->metrics[2].name, "insert_latency_p99_us");
  EXPECT_NEAR(result->metrics[2].value, 125.441, 1e-6);
}

// SPEC 23: an unmapped benchmark warns rather than failing, so adding a
// BENCHMARK() never breaks CI — it just does not reach the dashboard.
TEST_F(ReportWriterTest, SkipsAnUnmappedBenchmarkWithoutFailing) {
  WriteRaw(kRawJson);
  auto result =
      BuildRunResult(raw_, "vectorlite", "abc", "main", "", Mapping());
  ASSERT_TRUE(result.has_value());
  for (const Metric& metric : result->metrics) {
    EXPECT_NE(metric.name, "BM_SomethingUnmapped");
  }
}

TEST_F(ReportWriterTest, HandlesARunWithNoBenchmarks) {
  WriteRaw(R"({"context": {"num_cpus": 4}, "benchmarks": []})");
  auto result =
      BuildRunResult(raw_, "vectorlite", "abc", "main", "", Mapping());
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->metrics.empty());
}

TEST_F(ReportWriterTest, ReportsAMissingFile) {
  auto result = BuildRunResult((dir_ / "absent.json").string(), "vectorlite",
                               "abc", "main", "", Mapping());
  EXPECT_FALSE(result.has_value());
}

TEST_F(ReportWriterTest, ReportsOutputWithNoBenchmarksArray) {
  WriteRaw(R"({"context": {"num_cpus": 4}})");
  auto result =
      BuildRunResult(raw_, "vectorlite", "abc", "main", "", Mapping());
  EXPECT_FALSE(result.has_value());
}

TEST_F(ReportWriterTest, AppendsPeakResidentMemory) {
  RunResult result;
  AppendPeakRssMetric(result);
  ASSERT_EQ(result.metrics.size(), 1U);
  EXPECT_EQ(result.metrics.front().name, "rss_peak_mb");
  EXPECT_EQ(result.metrics.front().unit, "MB");
  EXPECT_FALSE(result.metrics.front().higher_is_better);
  EXPECT_GT(result.metrics.front().value, 0.0);
}

// The output is the shared contract in docs/BENCHMARK_SCHEMA.md, so the shape
// is asserted rather than just the parse.
TEST_F(ReportWriterTest, WritesTheSharedSchemaShape) {
  WriteRaw(kRawJson);
  auto result = BuildRunResult(raw_, "vectorlite", "deadbeef", "main",
                               "https://ci/run/9", Mapping());
  ASSERT_TRUE(result.has_value());
  ASSERT_TRUE(WriteRunResult(*result, out_));

  const std::string json = ReadOut();
  EXPECT_NE(json.find("\"project\": \"vectorlite\""), std::string::npos)
      << json;
  EXPECT_NE(json.find("\"commit\": \"deadbeef\""), std::string::npos) << json;
  EXPECT_NE(json.find("\"branch\": \"main\""), std::string::npos) << json;
  EXPECT_NE(json.find("\"build_type\": \"Release\""), std::string::npos)
      << json;
  EXPECT_NE(json.find("\"metrics\": ["), std::string::npos) << json;
  EXPECT_NE(json.find("\"name\": \"parse_time_us\""), std::string::npos)
      << json;
  EXPECT_NE(json.find("\"higher_is_better\": false"), std::string::npos)
      << json;
  // Balanced braces is a cheap proxy for "this parses", and the dashboard is
  // the only other thing that would ever notice.
  EXPECT_EQ(std::count(json.begin(), json.end(), '{'),
            std::count(json.begin(), json.end(), '}'))
      << json;
}

TEST_F(ReportWriterTest, EscapesQuotesInSuppliedStrings) {
  WriteRaw(kRawJson);
  auto result =
      BuildRunResult(raw_, "vectorlite", "a\"b", "main", "", Mapping());
  ASSERT_TRUE(result.has_value());
  ASSERT_TRUE(WriteRunResult(*result, out_));
  EXPECT_NE(ReadOut().find("\"commit\": \"a\\\"b\""), std::string::npos);
}

}  // namespace
}  // namespace vectorlite::bench
