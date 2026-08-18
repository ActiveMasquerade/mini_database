// benchmark/report_writer_main.cpp
//
// CLI wrapper around report_writer.cpp (SPEC 23.1). Kept separate from the
// conversion logic so the logic can be unit-tested without spawning a process.
//
//   report_writer --project vectorlite --commit <sha> --branch <name>
//                 --ci-run-url <url> --in raw_bench.json --out result.json
//
// The benchmark-name → schema-name mapping lives here rather than in the
// benchmark binary: `metrics[].name` is the contract shared with Chip8++'s
// dashboard (docs/BENCHMARK_SCHEMA.md), so the translation belongs with the
// thing that emits the schema, and a benchmark can be renamed without breaking
// a history line.

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "report_writer.hpp"

namespace {

using vectorlite::bench::MetricMapping;

std::vector<std::pair<std::string, MetricMapping>> SchemaMapping() {
  // Latency benchmarks publish their own percentiles as counters; throughput
  // and one-shot timings come straight from Google Benchmark's own numbers.
  return {
      {"BM_ParseRepresentativeSelect",
       {"parse_time_us", "us", /*higher_is_better=*/false, ""}},

      {"BM_InsertLatency", {"insert_latency_p50_us", "us", false, "p50_us"}},
      {"BM_InsertLatency", {"insert_latency_p99_us", "us", false, "p99_us"}},

      {"BM_PointLookupLatency",
       {"query_latency_p50_us", "us", false, "p50_us"}},
      {"BM_PointLookupLatency",
       {"query_latency_p99_us", "us", false, "p99_us"}},

      {"BM_RangeScanThroughput",
       {"range_scan_throughput_rows_sec", "rows/sec", true, "rows_per_second"}},

      {"BM_VectorSearchExact",
       {"vector_search_latency_p50_ms", "ms", false, "p50_ms"}},
      {"BM_VectorSearchExact",
       {"vector_search_latency_p99_ms", "ms", false, "p99_ms"}},

      {"BM_VectorSearchHnsw",
       {"vector_search_hnsw_latency_p50_ms", "ms", false, "p50_ms"}},
      {"BM_VectorSearchHnsw",
       {"vector_search_hnsw_latency_p99_ms", "ms", false, "p99_ms"}},
      {"BM_VectorSearchHnsw",
       {"vector_search_recall_at_10", "ratio", true, "recall_at_10"}},

      {"BM_WalCommitLatency",
       {"wal_commit_latency_p99_us", "us", false, "p99_us"}},
  };
}

std::string Argument(int argc, char** argv, std::string_view flag,
                     std::string fallback = {}) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (flag == argv[i]) {
      return argv[i + 1];
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string in = Argument(argc, argv, "--in");
  const std::string out =
      Argument(argc, argv, "--out", "benchmark-result.json");
  if (in.empty()) {
    std::cerr << "usage: report_writer --project <name> --commit <sha> "
                 "--branch <name> [--ci-run-url <url>] --in <raw.json> "
                 "--out <result.json>\n";
    return 2;
  }

  auto result = vectorlite::bench::BuildRunResult(
      in, Argument(argc, argv, "--project", "vectorlite"),
      Argument(argc, argv, "--commit", "local"),
      Argument(argc, argv, "--branch", "local"),
      Argument(argc, argv, "--ci-run-url"), SchemaMapping());
  if (!result.has_value()) {
    return 1;
  }

  // Sampled here rather than in the benchmark binary because this process is
  // the one SPEC 23 names; it is a floor on the run's footprint, not the
  // benchmark's own peak, and the schema treats it as a trend line.
  vectorlite::bench::AppendPeakRssMetric(*result);
  return vectorlite::bench::WriteRunResult(*result, out) ? 0 : 1;
}
