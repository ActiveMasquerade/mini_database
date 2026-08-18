// benchmark/report_writer.hpp
//
// Converts raw Google Benchmark JSON output (--benchmark_format=json) plus a
// peak-RSS sample into a single benchmark-result.json conforming to
// shared/BENCHMARK_SCHEMA.md. Built as a small standalone CLI
// (benchmark/report_writer_main.cpp) so CI can invoke it without linking
// the whole emulator. Identical structure is reused (with different metric
// mapping) by Chip8++'s report_writer.
//
// Usage:
//   report_writer --project vectorlite --commit <sha> --branch <name>
//                  --ci-run-url <url> --in raw_bench.json --out result.json
//
// Peak RSS is sampled via getrusage(RUSAGE_SELF, ...).ru_maxrss (Linux:
// kilobytes; macOS: bytes — normalized to MB in the implementation) rather
// than parsed from Google Benchmark output, since GB does not report memory.

#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vectorlite::bench {

struct Metric {
  std::string name;
  double value = 0.0;
  std::string unit;
  bool higher_is_better = true;
};

struct RunResult {
  std::string project;
  std::string commit;
  std::string branch;
  std::string timestamp;  // ISO 8601 UTC, filled at write time
  std::string ci_run_url;
  std::string compiler;
  std::string build_type = "Release";
  std::vector<Metric> metrics;
};

// Reads Google Benchmark's native JSON and maps each `name` -> a Metric
// using `name_map` (GB benchmark name -> {schema metric name, unit,
// higher_is_better}). Unmapped benchmarks are skipped with a warning to
// stderr rather than failing the run, so adding a new BENCHMARK() doesn't
// silently break CI until the mapping is updated.
struct MetricMapping {
  std::string schema_name;
  std::string unit;
  bool higher_is_better = true;
  // When set, the value comes from a Google Benchmark counter of this name
  // rather than from the benchmark's wall time. Google Benchmark reports means
  // and medians across repetitions but no percentiles, so a p99 has to be
  // computed inside the benchmark and published as a counter; the same name may
  // therefore appear in the map more than once, once per metric it feeds.
  std::string counter;
};

[[nodiscard]] std::optional<RunResult> BuildRunResult(
    const std::string& raw_google_benchmark_json_path,
    const std::string& project, const std::string& commit,
    const std::string& branch, const std::string& ci_run_url,
    const std::vector<std::pair<std::string, MetricMapping>>& name_map);

// Appends the process's current peak RSS as an "rss_peak_mb" metric.
void AppendPeakRssMetric(RunResult& result);

// Serializes to shared/BENCHMARK_SCHEMA.md's single-run JSON shape.
[[nodiscard]] bool WriteRunResult(const RunResult& result,
                                  const std::string& out_path);

}  // namespace vectorlite::bench
