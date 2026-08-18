# VectorLite

An embedded relational database engine written from scratch in C++23, with
native vector similarity search alongside standard SQL. Think SQLite's
embedding model — a single library, a database file, no server — combined
with a purpose-built vector index, so relational filters and nearest-neighbor
search compose in one query instead of living in two separate systems.

```sql
CREATE TABLE docs (
  id INTEGER PRIMARY KEY,
  author TEXT,
  title TEXT,
  embedding VECTOR(384)
);

SELECT id, title
FROM docs
WHERE author = 'Alice'
ORDER BY embedding <=> ?
LIMIT 20;
```

That query plans as an index/filter scan over `author` first, then ranks only
the surviving candidates by vector distance — relational predicates always
bound the set the expensive distance computation runs over.

## Why

Bolting a vector index onto a general-purpose database, or bolting SQL onto a
vector store, both mean fighting someone else's storage engine. VectorLite
builds both from the same B+Tree/pager foundation on purpose: one write path,
one crash-recovery story, one file format, whether the column holds an
integer or a 1536-dimensional embedding.

## Features

- **SQL**: `CREATE TABLE`, `CREATE INDEX`, `INSERT`, `UPDATE`, `DELETE`,
  `SELECT` (projections, `WHERE` with `AND`/`OR`/`BETWEEN`/`IS [NOT] NULL`,
  `ORDER BY`, `LIMIT`/`OFFSET`, parameterized queries), `BEGIN`/`COMMIT`/
  `ROLLBACK`, `EXPLAIN`.
- **Storage**: a real B+Tree — internal/leaf nodes, linked leaves for range
  scans, full split/merge/redistribution/root-collapse deletion — on top of
  fixed 4096-byte pages with an LRU buffer pool. Pages are read through
  `std::span` views, never copied on the hot path.
- **Transactions**: `BEGIN`/`COMMIT`/`ROLLBACK` with a write-ahead log
  (modify page → write WAL → flush WAL → commit → flush data pages) and
  redo/undo crash recovery, embedded directly in the database file.
- **Vector search**: `VECTOR(384|768|1536)` columns stored as contiguous
  `float32` arrays. Exact cosine top-K is the always-correct baseline; an
  HNSW index gives approximate search that's built to only ship as the
  default once its recall is verified against that baseline (see
  [Benchmarks](#benchmarks)).
- **Hybrid queries**: the `<=>` distance operator in `ORDER BY` composes with
  ordinary relational filters in the same statement, and the planner always
  filters before it computes distances.
- **Result<T> everywhere**: every public API returns a `std::expected`-based
  `Result<T>`. No exceptions cross a module boundary, including for fatal
  errors like a checksum mismatch or a broken B+Tree invariant — those still
  come back as a `Result<T>`, not an abort.

## Building

Requires CMake ≥ 3.25 and a C++23 compiler (Clang 18+ or GCC 14+).

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVECTORLITE_BUILD_TESTS=ON
cmake --build build --parallel
```

GoogleTest is fetched automatically via CMake `FetchContent`; there are no
other required dependencies.

## Testing

```sh
ctest --test-dir build --output-on-failure
```

Runs the full suite — one GoogleTest binary per subsystem (parser, catalog,
planner, execution, storage, pager, transaction, btree, vector, util) —
including property-based fuzzing of B+Tree invariants after randomized
insert/delete sequences:

```sh
./build/tests/btree/btree_property_test --fuzz-iterations=20000
```

## Using it as a library

```cpp
#include "storage/database.hpp"

using namespace vectorlite;

auto db = Database::Create("docs.db");
if (!db) { /* db.error() */ }

db->Execute(
    "CREATE TABLE docs (id INTEGER PRIMARY KEY, author TEXT, "
    "title TEXT, embedding VECTOR(384));");

// Relational rows go through SQL...
db->Execute(
    "INSERT INTO docs (id, author, title) VALUES (1, 'Alice', 'Notes');");

// ...vectors go through a dedicated call, so the benchmark for the vector
// path measures the index, not statement parsing.
std::vector<float> embedding = Embed("some document text");
db->InsertVector("docs", /*id=*/1, embedding);

// Exact top-K — always correct, linear in table size.
auto exact = db->VectorTopK("docs", "embedding", query_embedding, /*k=*/10);

// Build an approximate index once, then query it repeatedly.
db->BuildVectorIndex("docs", "embedding");
auto approx = db->VectorTopKApprox("docs", "embedding", query_embedding, 10);

// Or drive everything through SQL, including hybrid relational + vector
// queries:
auto rows = db->Execute(
    "SELECT * FROM docs WHERE author = 'Alice' "
    "ORDER BY embedding <=> ? LIMIT 20;",
    std::array{Value::Vector(query_embedding)});
```

## Benchmarks

```sh
cmake -B build -DVECTORLITE_BUILD_BENCHMARKS=ON
cmake --build build --target vectorlite_benchmark
./build/benchmark/vectorlite_benchmark --benchmark_format=json --benchmark_out=raw.json
```

Each benchmark opens a fresh temp-file-backed database, so runs never share a
warmed page cache. On a 10k×384 corpus, a local run measured HNSW cutting p50
vector search latency from ~89ms (exact scan) to ~0.3ms, at recall@10 = 1.00
— HNSW only becomes the default search path once its recall clears a fixed
threshold against the exact baseline on that corpus. `report_writer` converts
Google Benchmark's JSON output into a small shared schema so results can be
tracked over time.

## Project layout

```
include/{common,parser,planner,execution,catalog,storage,pager,btree,wal,transaction,vector,util}/
src/               (mirrors include/, one CMake target per subsystem)
tests/             (mirrors include/, one GoogleTest binary per subsystem)
benchmark/         (Google Benchmark target + report generator)
docs/rfcs/         (design decisions recorded as they were made)
```

Each subsystem owns its public interface under `include/<subsystem>/` and
never reaches into another subsystem's private headers. The pager is the only
module that touches the filesystem — nothing else performs disk I/O, directly
or indirectly.

## Non-goals

Networking, client/server architecture, replication, sharding, distributed
transactions, stored procedures, full SQL standard compliance, MVCC, query
parallelization. This is a single-process embedded engine, not a server.
