// include/storage/database.hpp
//
// The embedding application's entry point: open a file, run SQL, get rows.
//
// Everything below — pager, B+Trees, catalog, parser, execution — is reachable
// on its own for testing (SPEC 1: "every subsystem independently testable"), so
// this deliberately adds no behaviour of its own beyond wiring those together
// and owning their lifetimes in the right order.
//
// A note on where this lives. Despite the path, this is not a storage-engine
// component: it is the topmost layer, and it is the one header under storage/
// that depends upward, on parser/ and execution/. The path is fixed by the
// benchmark harness in SPEC 23, which includes "storage/database.hpp"; the
// alternative was a forwarding header, which hides the same fact behind an
// indirection. Nothing else in storage/ includes this, so the inversion stays
// contained to this file and does not put parser/ or execution/ on the include
// path of the record codec, the page format, or the key encoding.

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "catalog/catalog.hpp"
#include "common/result.hpp"
#include "common/value.hpp"
#include "execution/execution_engine.hpp"
#include "execution/table.hpp"
#include "pager/pager.hpp"
#include "parser/parser.hpp"
#include "transaction/transaction_manager.hpp"
#include "vector/hnsw.hpp"
#include "vector/vector_index.hpp"

namespace vectorlite {

struct DatabaseOptions {
  std::size_t buffer_pool_pages = BufferPool::kDefaultCapacityPages;
  Logger logger{};
};

class Database {
 public:
  // Opens `path`, creating it if it does not exist.
  [[nodiscard]] static Result<Database> Create(
      const std::filesystem::path& path, DatabaseOptions options = {});

  // Opens an existing database, failing if there is none at `path`.
  [[nodiscard]] static Result<Database> Open(const std::filesystem::path& path,
                                             DatabaseOptions options = {});

  ~Database();

  Database(const Database&) = delete;
  Database& operator=(const Database&) = delete;
  Database(Database&&) noexcept;
  Database& operator=(Database&&) noexcept;

  // Parses and runs one statement.
  [[nodiscard]] Result<ResultSet> Execute(
      std::string_view sql, std::span<const Value> parameters = {});

  // The plan a statement would run, without running it.
  [[nodiscard]] Result<std::string> Explain(std::string_view sql);

  // --- Vector convenience API (SPEC 14) ------------------------------------
  //
  // These do through one call what `INSERT` and a hybrid `SELECT` do through
  // SQL. They exist because the benchmark harness in SPEC 23 measures the
  // vector path without a parser in the way, so a regression in
  // vector_search_latency is attributable to the search rather than to
  // statement overhead.

  // Inserts a row holding just a primary key and one vector column; every other
  // column is left NULL.
  [[nodiscard]] Status InsertVector(std::string_view table, std::int64_t id,
                                    std::span<const float> embedding);

  // Exact cosine top-K over every row of `table` (SPEC 14 phase 1). This is
  // the baseline: always correct, always linear in the corpus, and the answer
  // the approximate path's recall is measured against.
  [[nodiscard]] Result<std::vector<ScoredRow>> VectorTopK(
      std::string_view table, std::string_view column,
      std::span<const float> query, std::size_t k);

  // Builds an in-memory HNSW index over one vector column (SPEC 14 phase 2,
  // RFC 0007) by scanning the table once. Rebuilding replaces any existing
  // index for that column.
  //
  // Explicit rather than automatic, and not consulted by VectorTopK: SPEC 14
  // permits approximate search to become the default only once
  // `vector_search_recall_at_10` clears 0.95 against the exact baseline on the
  // benchmark corpus, and that is a per-corpus fact the engine cannot check for
  // a user's data. Until it can, the caller chooses.
  [[nodiscard]] Status BuildVectorIndex(std::string_view table,
                                        std::string_view column,
                                        HnswParameters parameters = {});

  // Approximate cosine top-K through the index built by BuildVectorIndex.
  // Fails with kIndexNotFound if there is none, rather than silently falling
  // back to an exact scan that would be orders of magnitude slower than the
  // caller is expecting.
  [[nodiscard]] Result<std::vector<ScoredRow>> VectorTopKApprox(
      std::string_view table, std::string_view column,
      std::span<const float> query, std::size_t k, std::size_t ef = 0);

  // Whether BuildVectorIndex has been called for this column since the
  // database was opened (indexes are in-memory only; see RFC 0007).
  [[nodiscard]] bool has_vector_index(std::string_view table,
                                      std::string_view column) const;

  // True between BEGIN and COMMIT/ROLLBACK.
  [[nodiscard]] bool in_transaction() const noexcept;

  // What recovery did when this database was opened. Empty-valued when the log
  // was clean, which is the ordinary case.
  [[nodiscard]] const RecoveryReport& recovery_report() const noexcept;

  // Test seam for the crash-recovery harness; see
  // TransactionManager::CrashPoint.
  void set_crash_point(TransactionManager::CrashPoint point) noexcept;

  // Writes every dirty page and fsyncs.
  [[nodiscard]] Status Flush();
  [[nodiscard]] Status Close();

  [[nodiscard]] Pager& pager();
  [[nodiscard]] Catalog& catalog();

 private:
  // The members are wired to each other by pointer, so they live in a heap
  // block that a move leaves in place; moving the Database moves one pointer
  // and never invalidates the engine's view of the pager or catalog.
  struct Impl;
  explicit Database(std::unique_ptr<Impl> impl);

  // Resolves a vector column's index and dimension, checking the query against
  // it. Shared by the exact and approximate paths so they cannot disagree about
  // what counts as a valid search.
  [[nodiscard]] Result<std::pair<std::uint16_t, std::uint32_t>>
  ResolveVectorColumn(const Table& handle, std::string_view column,
                      std::size_t query_dimension) const;

  [[nodiscard]] static Result<Database> OpenInternal(
      const std::filesystem::path& path, const DatabaseOptions& options,
      bool create_if_missing);

  std::unique_ptr<Impl> impl_;
};

}  // namespace vectorlite
