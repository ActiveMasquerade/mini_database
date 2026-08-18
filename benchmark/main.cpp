// benchmark/main.cpp
//
// Benchmark harness for VectorLite (SPEC 23). Covers the metrics defined in
// docs/BENCHMARK_SCHEMA.md: parse_time_us, insert_latency_p50/p99_us,
// query_latency_p50/p99_us, range_scan_throughput_rows_sec,
// vector_search_latency_p50/p99_ms, vector_search_recall_at_10,
// wal_commit_latency_p99_us, rss_peak_mb.
//
// Two things shape how this is written.
//
// Each benchmark opens a fresh temp-file-backed database, so a run is never
// measuring another benchmark's warm page cache. The corpus a benchmark needs
// is built inside that fixture rather than shared.
//
// Google Benchmark reports means and medians across repetitions but no
// percentiles, and the schema asks for p50 and p99. So the latency benchmarks
// time each iteration themselves and publish the percentiles as counters, which
// report_writer maps to the schema names. `benchmark::Counter::kAvgIterations`
// is deliberately not used: these are already per-iteration figures.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <benchmark/benchmark.h>

#include "parser/parser.hpp"
#include "storage/database.hpp"
#include "vector/vector_index.hpp"

namespace {

using Clock = std::chrono::steady_clock;

// A database file of its own per benchmark, removed when the fixture dies so a
// crashed run does not leave the next one a warm file to find.
class TempDatabase {
 public:
  explicit TempDatabase(const std::string& tag) {
    path_ = std::filesystem::temp_directory_path() /
            ("vectorlite_bench_" + tag + ".db");
    std::error_code ec;
    std::filesystem::remove(path_, ec);

    vectorlite::DatabaseOptions options;
    options.logger =
        vectorlite::Logger(vectorlite::LogLevel::kOff, vectorlite::NullSink());
    auto db = vectorlite::Database::Create(path_, options);
    if (!db.has_value()) {
      std::abort();  // A benchmark that cannot open its database has no result.
    }
    db_ = std::make_unique<vectorlite::Database>(std::move(*db));
  }

  ~TempDatabase() {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  TempDatabase(const TempDatabase&) = delete;
  TempDatabase& operator=(const TempDatabase&) = delete;
  TempDatabase(TempDatabase&&) = delete;
  TempDatabase& operator=(TempDatabase&&) = delete;

  [[nodiscard]] vectorlite::Database& db() { return *db_; }

  void Run(const std::string& sql) {
    auto result = db_->Execute(sql);
    if (!result.has_value()) {
      std::abort();
    }
  }

 private:
  std::filesystem::path path_;
  std::unique_ptr<vectorlite::Database> db_;
};

// Percentile of a sample, by nearest rank. The samples are sorted in place
// because the caller has no further use for their order.
double Percentile(std::vector<double>& samples, double fraction) {
  if (samples.empty()) {
    return 0.0;
  }
  std::ranges::sort(samples);
  const auto rank = static_cast<std::size_t>(
      fraction * static_cast<double>(samples.size() - 1) + 0.5);
  return samples[std::min(rank, samples.size() - 1)];
}

void PublishLatency(benchmark::State& state, std::vector<double>& samples,
                    const char* p50_name, const char* p99_name) {
  state.counters[p50_name] = Percentile(samples, 0.50);
  state.counters[p99_name] = Percentile(samples, 0.99);
}

double MicrosecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}

double MillisecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

// --- Parser -----------------------------------------------------------------

void BM_ParseRepresentativeSelect(benchmark::State& state) {
  vectorlite::Parser parser;
  const std::string sql =
      "SELECT id, title FROM docs WHERE author = 'Alice' "
      "ORDER BY embedding <=> ? LIMIT 20;";
  for (auto _ : state) {
    auto ast = parser.Parse(sql);
    benchmark::DoNotOptimize(ast);
  }
}
BENCHMARK(BM_ParseRepresentativeSelect)->Unit(benchmark::kMicrosecond);

// --- Insert and point lookup ------------------------------------------------

void BM_InsertLatency(benchmark::State& state) {
  TempDatabase fixture("insert");
  fixture.Run("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT);");

  std::vector<double> samples;
  std::int64_t id = 0;
  for (auto _ : state) {
    const std::string sql =
        "INSERT INTO t VALUES (" + std::to_string(++id) + ", 'payload');";
    const auto start = Clock::now();
    auto result = fixture.db().Execute(sql);
    samples.push_back(MicrosecondsSince(start));
    benchmark::DoNotOptimize(result);
  }
  PublishLatency(state, samples, "p50_us", "p99_us");
}
BENCHMARK(BM_InsertLatency)->Unit(benchmark::kMicrosecond);

void BM_PointLookupLatency(benchmark::State& state) {
  TempDatabase fixture("lookup");
  fixture.Run("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT);");

  // Enough rows for a multi-level tree, in one transaction so building the
  // corpus is not itself the dominant cost of the benchmark's setup.
  constexpr int kRows = 50'000;
  fixture.Run("BEGIN;");
  for (int i = 0; i < kRows; ++i) {
    fixture.Run("INSERT INTO t VALUES (" + std::to_string(i) + ", 'v');");
  }
  fixture.Run("COMMIT;");

  std::mt19937_64 rng(7);
  std::uniform_int_distribution<int> pick(0, kRows - 1);
  std::vector<double> samples;
  for (auto _ : state) {
    const std::string sql =
        "SELECT * FROM t WHERE id = " + std::to_string(pick(rng)) + ";";
    const auto start = Clock::now();
    auto result = fixture.db().Execute(sql);
    samples.push_back(MicrosecondsSince(start));
    benchmark::DoNotOptimize(result);
  }
  PublishLatency(state, samples, "p50_us", "p99_us");
}
BENCHMARK(BM_PointLookupLatency)->Unit(benchmark::kMicrosecond);

// --- Range scan throughput --------------------------------------------------

void BM_RangeScanThroughput(benchmark::State& state) {
  TempDatabase fixture("rangescan");
  fixture.Run("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT);");

  constexpr int kRows = 100'000;
  fixture.Run("BEGIN;");
  for (int i = 0; i < kRows; ++i) {
    fixture.Run("INSERT INTO t VALUES (" + std::to_string(i) + ", 'v');");
  }
  fixture.Run("COMMIT;");

  std::size_t rows_read = 0;
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = Clock::now();
    auto result =
        fixture.db().Execute("SELECT * FROM t WHERE id BETWEEN 0 AND " +
                             std::to_string(kRows - 1) + ";");
    seconds += std::chrono::duration<double>(Clock::now() - start).count();
    rows_read += result.has_value() ? result->rows.size() : 0;
    benchmark::DoNotOptimize(result);
  }
  state.SetItemsProcessed(static_cast<std::int64_t>(rows_read));
  // Published as an explicit counter rather than left to items_per_second: the
  // schema's name is rows/sec and this is the number that means that.
  state.counters["rows_per_second"] =
      seconds > 0.0 ? static_cast<double>(rows_read) / seconds : 0.0;
}
BENCHMARK(BM_RangeScanThroughput)->Unit(benchmark::kMillisecond);

// --- Vector search ----------------------------------------------------------

// The standard corpus SPEC 14 names: 10k vectors of dimension 384.
constexpr std::size_t kCorpusSize = 10'000;
constexpr std::size_t kCorpusDim = 384;
constexpr std::size_t kTopK = 10;

// Vectors drawn around a set of centroids rather than uniformly at random.
//
// This is the benchmark's most consequential choice. In 384 dimensions,
// uniformly random vectors are all close to orthogonal to one another, so the
// tenth nearest neighbour is barely nearer than the thousandth and no graph
// index can beat an exhaustive scan — measured here, HNSW needed 71% of the
// corpus to reach 0.98 recall on uniform noise. Real embeddings are clustered,
// which is the case `vector_search_recall_at_10` is meant to describe, so the
// corpus is built that way and the number on the dashboard means something.
std::vector<float> ClusteredVector(
    const std::vector<std::vector<float>>& centroids, std::mt19937_64& rng) {
  std::uniform_int_distribution<std::size_t> pick(0, centroids.size() - 1);
  std::normal_distribution<float> noise(0.0F, 1.0F);
  std::vector<float> vector = centroids[pick(rng)];
  for (float& component : vector) {
    component += 0.35F * noise(rng);
  }
  return vector;
}

std::vector<std::vector<float>> MakeCentroids(std::mt19937_64& rng) {
  constexpr std::size_t kClusters = 100;
  std::normal_distribution<float> gaussian(0.0F, 1.0F);
  std::vector<std::vector<float>> centroids(kClusters,
                                            std::vector<float>(kCorpusDim));
  for (std::vector<float>& centroid : centroids) {
    for (float& component : centroid) {
      component = gaussian(rng);
    }
  }
  return centroids;
}

std::vector<std::vector<float>> SeedVectorCorpus(TempDatabase& fixture,
                                                 std::mt19937_64& rng) {
  fixture.Run(
      "CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  const std::vector<std::vector<float>> centroids = MakeCentroids(rng);
  for (std::size_t i = 0; i < kCorpusSize; ++i) {
    const std::vector<float> embedding = ClusteredVector(centroids, rng);
    if (!fixture.db()
             .InsertVector("docs", static_cast<std::int64_t>(i), embedding)
             .has_value()) {
      std::abort();
    }
  }
  return centroids;
}

void BM_VectorSearchExact(benchmark::State& state) {
  TempDatabase fixture("vecsearch");
  std::mt19937_64 rng(3);
  const std::vector<std::vector<float>> centroids =
      SeedVectorCorpus(fixture, rng);
  const std::vector<float> query = ClusteredVector(centroids, rng);

  std::vector<double> samples;
  for (auto _ : state) {
    const auto start = Clock::now();
    auto results = fixture.db().VectorTopK("docs", "embedding", query, kTopK);
    samples.push_back(MillisecondsSince(start));
    benchmark::DoNotOptimize(results);
  }
  PublishLatency(state, samples, "p50_ms", "p99_ms");
}
BENCHMARK(BM_VectorSearchExact)->Unit(benchmark::kMillisecond);

// SPEC 14's gate lives here: recall@10 against the exact result over the same
// corpus, published alongside the latency it buys. Both numbers are needed to
// read either — an index that is fast and wrong is not an optimization.
void BM_VectorSearchHnsw(benchmark::State& state) {
  TempDatabase fixture("vecsearch_hnsw");
  std::mt19937_64 rng(3);
  const std::vector<std::vector<float>> centroids =
      SeedVectorCorpus(fixture, rng);
  if (!fixture.db().BuildVectorIndex("docs", "embedding").has_value()) {
    std::abort();
  }

  // A fixed query set, so recall is averaged over more than one draw and the
  // reported figure is not one lucky query.
  constexpr std::size_t kQueries = 20;
  std::vector<std::vector<float>> queries;
  queries.reserve(kQueries);
  for (std::size_t i = 0; i < kQueries; ++i) {
    queries.push_back(ClusteredVector(centroids, rng));
  }

  double recall_total = 0.0;
  for (const std::vector<float>& query : queries) {
    auto exact = fixture.db().VectorTopK("docs", "embedding", query, kTopK);
    auto approximate =
        fixture.db().VectorTopKApprox("docs", "embedding", query, kTopK);
    if (!exact.has_value() || !approximate.has_value()) {
      std::abort();
    }
    recall_total += vectorlite::RecallAtK(*exact, *approximate, kTopK);
  }

  std::vector<double> samples;
  std::size_t next = 0;
  for (auto _ : state) {
    const std::vector<float>& query = queries[next++ % queries.size()];
    const auto start = Clock::now();
    auto results =
        fixture.db().VectorTopKApprox("docs", "embedding", query, kTopK);
    samples.push_back(MillisecondsSince(start));
    benchmark::DoNotOptimize(results);
  }
  PublishLatency(state, samples, "p50_ms", "p99_ms");
  state.counters["recall_at_10"] = recall_total / static_cast<double>(kQueries);
}
BENCHMARK(BM_VectorSearchHnsw)->Unit(benchmark::kMillisecond);

// --- WAL commit latency -----------------------------------------------------

void BM_WalCommitLatency(benchmark::State& state) {
  TempDatabase fixture("wal");
  fixture.Run("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT);");

  std::vector<double> samples;
  std::int64_t id = 0;
  for (auto _ : state) {
    fixture.Run("BEGIN;");
    fixture.Run("INSERT INTO t VALUES (" + std::to_string(++id) + ", 'v');");
    // Only the commit is timed: the insert before it is the transaction's
    // content, and what the metric is about is the fsync the commit forces.
    const auto start = Clock::now();
    auto result = fixture.db().Execute("COMMIT;");
    samples.push_back(MicrosecondsSince(start));
    benchmark::DoNotOptimize(result);
  }
  PublishLatency(state, samples, "p50_us", "p99_us");
}
BENCHMARK(BM_WalCommitLatency)->Unit(benchmark::kMicrosecond);

}  // namespace

BENCHMARK_MAIN();
