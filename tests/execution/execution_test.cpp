// tests/execution/execution_test.cpp
//
// SPEC 18 asks for "end-to-end query correctness against expected result sets",
// and M6's exit criterion is exactly that. These tests drive the public
// Database API — SQL text in, rows out — so they exercise the whole stack:
// parser, catalog, execution, B+Tree, pager.

#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "storage/database.hpp"
#include "support/temp_database.hpp"

namespace vectorlite {
namespace {

class ExecutionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = testing_support::TempDirForCurrentTest("execution");
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "vectorlite.db";
    OpenDatabase();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void OpenDatabase() {
    db_.reset();
    DatabaseOptions options;
    options.logger = Logger(LogLevel::kOff, NullSink());
    auto db = Database::Create(path_, options);
    ASSERT_TRUE(db.has_value()) << db.error().ToString();
    db_ = std::make_unique<Database>(std::move(*db));
  }

  // Runs a statement that must succeed.
  ResultSet Run(const std::string& sql,
                std::span<const Value> parameters = {}) {
    auto result = db_->Execute(sql, parameters);
    EXPECT_TRUE(result.has_value())
        << sql << "\n  -> "
        << (result.has_value() ? "" : result.error().ToString());
    return result.value_or(ResultSet{});
  }

  // Runs a statement that must fail, returning the error.
  Error RunExpectingError(const std::string& sql) {
    auto result = db_->Execute(sql);
    EXPECT_FALSE(result.has_value()) << "expected a failure: " << sql;
    return result.has_value() ? Error(ErrorCode::kOk, "no error")
                              : result.error();
  }

  // Flattens a result set into "a|b|c" lines, which makes an expected result
  // set a readable literal rather than a nest of Value comparisons.
  static std::vector<std::string> Lines(const ResultSet& result) {
    std::vector<std::string> lines;
    lines.reserve(result.rows.size());
    for (const Row& row : result.rows) {
      std::string line;
      for (std::size_t i = 0; i < row.size(); ++i) {
        if (i > 0) {
          line += "|";
        }
        line += row[i].ToString();
      }
      lines.push_back(std::move(line));
    }
    return lines;
  }

  void CreateDocs() {
    Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, author TEXT, views "
        "INTEGER);");
  }

  void SeedDocs() {
    CreateDocs();
    Run("INSERT INTO docs VALUES (1, 'Alice', 10), (2, 'Bob', 20), "
        "(3, 'Alice', 30), (4, 'Carol', 40);");
  }

  std::filesystem::path dir_;
  std::filesystem::path path_;
  std::unique_ptr<Database> db_;
};

// --- CREATE TABLE / INSERT / SELECT ------------------------------------------

TEST_F(ExecutionTest, CreatesATableAndInsertsRows) {
  CreateDocs();
  const ResultSet inserted =
      Run("INSERT INTO docs VALUES (1, 'Alice', 10), (2, 'Bob', 20);");
  EXPECT_EQ(inserted.rows_affected(), 2);

  const ResultSet all = Run("SELECT * FROM docs;");
  EXPECT_EQ(Lines(all),
            (std::vector<std::string>{"1|'Alice'|10", "2|'Bob'|20"}));
}

TEST_F(ExecutionTest, SelectStarNamesTheTablesColumns) {
  SeedDocs();
  const ResultSet all = Run("SELECT * FROM docs;");
  EXPECT_EQ(all.column_names,
            (std::vector<std::string>{"id", "author", "views"}));
}

TEST_F(ExecutionTest, RowsComeBackInPrimaryKeyOrder) {
  CreateDocs();
  Run("INSERT INTO docs VALUES (5, 'E', 1), (1, 'A', 2), (3, 'C', 3);");
  const ResultSet all = Run("SELECT id FROM docs;");
  EXPECT_EQ(Lines(all), (std::vector<std::string>{"1", "3", "5"}));
}

TEST_F(ExecutionTest, InsertsIntoNamedColumnsAndDefaultsTheRest) {
  CreateDocs();
  Run("INSERT INTO docs (id, author) VALUES (1, 'Alice');");
  const ResultSet all = Run("SELECT * FROM docs;");
  EXPECT_EQ(Lines(all), (std::vector<std::string>{"1|'Alice'|NULL"}));
}

TEST_F(ExecutionTest, ProjectsASubsetOfColumnsWithAliases) {
  SeedDocs();
  const ResultSet result =
      Run("SELECT author AS who, views FROM docs WHERE id = 2;");
  EXPECT_EQ(result.column_names, (std::vector<std::string>{"who", "views"}));
  EXPECT_EQ(Lines(result), (std::vector<std::string>{"'Bob'|20"}));
}

TEST_F(ExecutionTest, EvaluatesArithmeticInTheSelectList) {
  SeedDocs();
  const ResultSet result = Run("SELECT id, views * 2 FROM docs WHERE id = 3;");
  EXPECT_EQ(Lines(result), (std::vector<std::string>{"3|60"}));
}

// --- WHERE -------------------------------------------------------------------

TEST_F(ExecutionTest, FiltersOnEquality) {
  SeedDocs();
  const ResultSet result = Run("SELECT id FROM docs WHERE author = 'Alice';");
  EXPECT_EQ(Lines(result), (std::vector<std::string>{"1", "3"}));
}

TEST_F(ExecutionTest, FiltersOnRangesAndConjunctions) {
  SeedDocs();
  EXPECT_EQ(Lines(Run("SELECT id FROM docs WHERE views > 15 AND views < 40;")),
            (std::vector<std::string>{"2", "3"}));
  EXPECT_EQ(Lines(Run("SELECT id FROM docs WHERE views BETWEEN 20 AND 30;")),
            (std::vector<std::string>{"2", "3"}));
  EXPECT_EQ(
      Lines(Run("SELECT id FROM docs WHERE author = 'Bob' OR views >= 40;")),
      (std::vector<std::string>{"2", "4"}));
}

TEST_F(ExecutionTest, FiltersOnIsNull) {
  CreateDocs();
  Run("INSERT INTO docs (id, author) VALUES (1, 'Alice'), (2, 'Bob');");
  Run("INSERT INTO docs VALUES (3, 'Carol', 5);");
  EXPECT_EQ(Lines(Run("SELECT id FROM docs WHERE views IS NULL;")),
            (std::vector<std::string>{"1", "2"}));
  EXPECT_EQ(Lines(Run("SELECT id FROM docs WHERE views IS NOT NULL;")),
            (std::vector<std::string>{"3"}));
}

// A comparison against NULL is unknown, never true — the reason IS NULL exists.
TEST_F(ExecutionTest, ComparisonWithNullMatchesNothing) {
  CreateDocs();
  Run("INSERT INTO docs (id, author) VALUES (1, 'Alice');");
  EXPECT_TRUE(Run("SELECT id FROM docs WHERE views = NULL;").rows.empty());
  EXPECT_TRUE(Run("SELECT id FROM docs WHERE views <> NULL;").rows.empty());
}

TEST_F(ExecutionTest, BindsPositionalParameters) {
  SeedDocs();
  const std::vector<Value> parameters = {Value::Text("Alice"),
                                         Value::Integer(20)};
  const ResultSet result =
      Run("SELECT id FROM docs WHERE author = ? OR views = ?;", parameters);
  EXPECT_EQ(Lines(result), (std::vector<std::string>{"1", "2", "3"}));
}

// --- ORDER BY / LIMIT --------------------------------------------------------

TEST_F(ExecutionTest, SortsAscendingAndDescending) {
  SeedDocs();
  EXPECT_EQ(Lines(Run("SELECT id FROM docs ORDER BY views DESC;")),
            (std::vector<std::string>{"4", "3", "2", "1"}));
  EXPECT_EQ(Lines(Run("SELECT id FROM docs ORDER BY author, views DESC;")),
            (std::vector<std::string>{"3", "1", "2", "4"}));
}

TEST_F(ExecutionTest, AppliesLimitAndOffset) {
  SeedDocs();
  EXPECT_EQ(Lines(Run("SELECT id FROM docs LIMIT 2;")),
            (std::vector<std::string>{"1", "2"}));
  EXPECT_EQ(Lines(Run("SELECT id FROM docs LIMIT 2 OFFSET 2;")),
            (std::vector<std::string>{"3", "4"}));
  EXPECT_EQ(Lines(Run("SELECT id FROM docs ORDER BY views DESC LIMIT 1;")),
            (std::vector<std::string>{"4"}));
}

TEST_F(ExecutionTest, LimitPastTheEndReturnsWhatThereIs) {
  SeedDocs();
  EXPECT_EQ(Run("SELECT id FROM docs LIMIT 100;").rows.size(), 4U);
  EXPECT_TRUE(Run("SELECT id FROM docs LIMIT 5 OFFSET 100;").rows.empty());
}

// --- UPDATE ------------------------------------------------------------------

TEST_F(ExecutionTest, UpdatesMatchingRows) {
  SeedDocs();
  const ResultSet updated =
      Run("UPDATE docs SET views = 99 WHERE author = 'Alice';");
  EXPECT_EQ(updated.rows_affected(), 2);
  EXPECT_EQ(Lines(Run("SELECT id, views FROM docs;")),
            (std::vector<std::string>{"1|99", "2|20", "3|99", "4|40"}));
}

TEST_F(ExecutionTest, UpdateWithoutWhereTouchesEveryRow) {
  SeedDocs();
  EXPECT_EQ(Run("UPDATE docs SET views = 0;").rows_affected(), 4);
  EXPECT_EQ(Lines(Run("SELECT views FROM docs;")),
            (std::vector<std::string>{"0", "0", "0", "0"}));
}

TEST_F(ExecutionTest, UpdateReadsOriginalValuesSoAssignmentsDoNotCascade) {
  CreateDocs();
  Run("INSERT INTO docs VALUES (1, 'A', 5);");
  Run("UPDATE docs SET views = views + 1, id = views;");
  // `id = views` must see the original 5, not the just-assigned 6.
  EXPECT_EQ(Lines(Run("SELECT id, views FROM docs;")),
            (std::vector<std::string>{"5|6"}));
}

// An update that moves a row forward in key order must not be met again by the
// same scan (the Halloween problem, RFC 0004).
TEST_F(ExecutionTest, UpdateThatMovesRowsForwardTerminates) {
  CreateDocs();
  Run("INSERT INTO docs VALUES (1, 'A', 1), (2, 'B', 2), (3, 'C', 3);");
  const ResultSet updated = Run("UPDATE docs SET id = id + 10;");
  EXPECT_EQ(updated.rows_affected(), 3);
  EXPECT_EQ(Lines(Run("SELECT id FROM docs;")),
            (std::vector<std::string>{"11", "12", "13"}));
}

// --- DELETE ------------------------------------------------------------------

TEST_F(ExecutionTest, DeletesMatchingRows) {
  SeedDocs();
  EXPECT_EQ(Run("DELETE FROM docs WHERE author = 'Alice';").rows_affected(), 2);
  EXPECT_EQ(Lines(Run("SELECT id FROM docs;")),
            (std::vector<std::string>{"2", "4"}));
}

TEST_F(ExecutionTest, DeleteWithoutWhereEmptiesTheTable) {
  SeedDocs();
  EXPECT_EQ(Run("DELETE FROM docs;").rows_affected(), 4);
  EXPECT_TRUE(Run("SELECT * FROM docs;").rows.empty());
}

TEST_F(ExecutionTest, DeleteMatchingNothingAffectsNothing) {
  SeedDocs();
  EXPECT_EQ(Run("DELETE FROM docs WHERE id = 999;").rows_affected(), 0);
  EXPECT_EQ(Run("SELECT * FROM docs;").rows.size(), 4U);
}

// --- Constraints -------------------------------------------------------------

TEST_F(ExecutionTest, RejectsDuplicatePrimaryKeys) {
  CreateDocs();
  Run("INSERT INTO docs VALUES (1, 'A', 1);");
  const Error error = RunExpectingError("INSERT INTO docs VALUES (1, 'B', 2);");
  EXPECT_EQ(error.code(), ErrorCode::kConstraintViolation);
  EXPECT_FALSE(error.is_fatal());
}

TEST_F(ExecutionTest, RejectsNullInANotNullColumn) {
  Run("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT NOT NULL);");
  const Error error = RunExpectingError("INSERT INTO t VALUES (1, NULL);");
  EXPECT_EQ(error.code(), ErrorCode::kConstraintViolation);
}

TEST_F(ExecutionTest, RejectsAWrongTypedValue) {
  CreateDocs();
  const Error error =
      RunExpectingError("INSERT INTO docs VALUES ('not a number', 'A', 1);");
  EXPECT_EQ(error.code(), ErrorCode::kTypeMismatch);
}

TEST_F(ExecutionTest, RejectsAnArityMismatch) {
  CreateDocs();
  const Error error = RunExpectingError("INSERT INTO docs VALUES (1, 'A');");
  EXPECT_EQ(error.code(), ErrorCode::kConstraintViolation);
}

TEST_F(ExecutionTest, ReportsMissingTablesAndColumns) {
  SeedDocs();
  EXPECT_EQ(RunExpectingError("SELECT * FROM nope;").code(),
            ErrorCode::kTableNotFound);
  EXPECT_EQ(RunExpectingError("SELECT nope FROM docs;").code(),
            ErrorCode::kColumnNotFound);
  EXPECT_EQ(RunExpectingError("SELECT * FROM docs WHERE nope = 1;").code(),
            ErrorCode::kColumnNotFound);
  EXPECT_EQ(RunExpectingError("UPDATE docs SET nope = 1;").code(),
            ErrorCode::kColumnNotFound);
}

TEST_F(ExecutionTest, RejectsANonEncodablePrimaryKey) {
  const Error error =
      RunExpectingError("CREATE TABLE t (score REAL PRIMARY KEY);");
  EXPECT_EQ(error.code(), ErrorCode::kUnsupportedSyntax);
}

TEST_F(ExecutionTest, RejectsARedefinedTable) {
  CreateDocs();
  EXPECT_EQ(RunExpectingError("CREATE TABLE docs (id INTEGER);").code(),
            ErrorCode::kTableAlreadyExists);
  // IF NOT EXISTS makes it a no-op instead.
  EXPECT_EQ(
      Run("CREATE TABLE IF NOT EXISTS docs (id INTEGER);").rows_affected(), 0);
}

// --- Rowid tables (RFC 0004) -------------------------------------------------

TEST_F(ExecutionTest, TablesWithoutAPrimaryKeyGetImplicitRowids) {
  Run("CREATE TABLE t (name TEXT, n INTEGER);");
  Run("INSERT INTO t VALUES ('a', 1), ('b', 2), ('c', 3);");
  // The rowid is storage identity, not a column: SELECT * shows two columns.
  const ResultSet all = Run("SELECT * FROM t;");
  EXPECT_EQ(all.column_names, (std::vector<std::string>{"name", "n"}));
  EXPECT_EQ(Lines(all), (std::vector<std::string>{"'a'|1", "'b'|2", "'c'|3"}));
}

TEST_F(ExecutionTest, RowidTablesSupportUpdateAndDelete) {
  Run("CREATE TABLE t (name TEXT, n INTEGER);");
  Run("INSERT INTO t VALUES ('a', 1), ('b', 2), ('c', 3);");
  EXPECT_EQ(Run("UPDATE t SET n = n * 10 WHERE name = 'b';").rows_affected(),
            1);
  EXPECT_EQ(Run("DELETE FROM t WHERE name = 'a';").rows_affected(), 1);
  EXPECT_EQ(Lines(Run("SELECT name, n FROM t;")),
            (std::vector<std::string>{"'b'|20", "'c'|3"}));
}

TEST_F(ExecutionTest, RowidTablesAcceptDuplicateColumnValues) {
  Run("CREATE TABLE t (name TEXT);");
  Run("INSERT INTO t VALUES ('same'), ('same'), ('same');");
  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(), 3U);
}

// --- Indexes -----------------------------------------------------------------

TEST_F(ExecutionTest, CreateIndexBackfillsExistingRows) {
  SeedDocs();
  Run("CREATE INDEX docs_author ON docs (author);");
  // The index is not yet consulted by the planner (M9), but it must be
  // populated and consistent, which the queries below would break if it were
  // not: every write now maintains it.
  EXPECT_EQ(Run("DELETE FROM docs WHERE id = 1;").rows_affected(), 1);
  EXPECT_EQ(
      Run("UPDATE docs SET author = 'Dave' WHERE id = 2;").rows_affected(), 1);
  EXPECT_EQ(Lines(Run("SELECT id, author FROM docs;")),
            (std::vector<std::string>{"2|'Dave'", "3|'Alice'", "4|'Carol'"}));
}

TEST_F(ExecutionTest, UniqueIndexRejectsADuplicate) {
  SeedDocs();
  Run("CREATE UNIQUE INDEX docs_views ON docs (views);");
  const Error error =
      RunExpectingError("INSERT INTO docs VALUES (5, 'Eve', 10);");
  EXPECT_EQ(error.code(), ErrorCode::kConstraintViolation);
}

TEST_F(ExecutionTest, UniqueIndexAllowsManyNulls) {
  // Rows with a NULL in the indexed column are absent from the index
  // (RFC 0004), so several of them coexist.
  Run("CREATE TABLE t (id INTEGER PRIMARY KEY, code TEXT);");
  Run("CREATE UNIQUE INDEX t_code ON t (code);");
  Run("INSERT INTO t (id) VALUES (1), (2), (3);");
  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(), 3U);
}

TEST_F(ExecutionTest, CreatingAUniqueIndexOverDuplicatesFails) {
  SeedDocs();  // two rows have author 'Alice'
  const Error error =
      RunExpectingError("CREATE UNIQUE INDEX docs_author ON docs (author);");
  EXPECT_EQ(error.code(), ErrorCode::kConstraintViolation);
}

TEST_F(ExecutionTest, NonUniqueIndexAcceptsRepeatedValues) {
  SeedDocs();
  Run("CREATE INDEX docs_author ON docs (author);");
  Run("INSERT INTO docs VALUES (5, 'Alice', 50);");
  EXPECT_EQ(Lines(Run("SELECT id FROM docs WHERE author = 'Alice';")),
            (std::vector<std::string>{"1", "3", "5"}));
}

// --- Persistence -------------------------------------------------------------

TEST_F(ExecutionTest, DataAndSchemaSurviveReopen) {
  SeedDocs();
  Run("CREATE INDEX docs_author ON docs (author);");
  ASSERT_TRUE(db_->Flush().has_value());
  ASSERT_TRUE(db_->Close().has_value());

  OpenDatabase();
  EXPECT_EQ(Lines(Run("SELECT id, author FROM docs;")),
            (std::vector<std::string>{"1|'Alice'", "2|'Bob'", "3|'Alice'",
                                      "4|'Carol'"}));
  // The reopened index is still maintained, which a stale root would break.
  EXPECT_EQ(Run("INSERT INTO docs VALUES (5, 'Eve', 50);").rows_affected(), 1);
  EXPECT_EQ(Run("DELETE FROM docs WHERE id = 5;").rows_affected(), 1);
}

// --- Scale -------------------------------------------------------------------

// Enough rows to split the table's tree several times, so the scan, the filter,
// and index maintenance all run against a genuinely multi-level tree.
TEST_F(ExecutionTest, HandlesManyRowsAcrossASplitTree) {
  Run("CREATE TABLE t (id INTEGER PRIMARY KEY, payload TEXT);");
  constexpr int kRows = 3000;
  for (int i = 0; i < kRows; ++i) {
    Run("INSERT INTO t VALUES (" + std::to_string(i) + ", 'row-" +
        std::to_string(i) + "');");
  }

  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(),
            static_cast<std::size_t>(kRows));
  EXPECT_EQ(Lines(Run("SELECT payload FROM t WHERE id = 2500;")),
            (std::vector<std::string>{"'row-2500'"}));
  EXPECT_EQ(Run("SELECT * FROM t WHERE id BETWEEN 100 AND 199;").rows.size(),
            100U);

  EXPECT_EQ(Run("DELETE FROM t WHERE id BETWEEN 0 AND 1499;").rows_affected(),
            1500);
  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(), 1500U);
}

// --- Hybrid queries (SPEC 15, M9) --------------------------------------------
//
// The plan shape is the planner suite's business; what matters here is that a
// query which the planner rewrites into an index scan, a filter, and a top-K
// search returns the same rows a naive scan-everything-then-sort would.

TEST_F(ExecutionTest, HybridQueryReturnsTheNearestMatchingRows) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, author TEXT, "
      "embedding VECTOR(384));");
  Run("CREATE INDEX idx_author ON docs (author);");

  // Alice's rows point in progressively different directions from the query;
  // Bob's are the nearest of all, so a search that ignored the filter would
  // return them and this test would catch it.
  const auto direction = [](float x, float y) {
    std::vector<float> v(384, 0.0F);
    v[0] = x;
    v[1] = y;
    return v;
  };
  const std::vector<float> query = direction(1.0F, 0.0F);

  ASSERT_TRUE(db_->InsertVector("docs", 1, direction(1.0F, 0.0F)).has_value());
  ASSERT_TRUE(db_->InsertVector("docs", 2, direction(1.0F, 1.0F)).has_value());
  ASSERT_TRUE(db_->InsertVector("docs", 3, direction(0.0F, 1.0F)).has_value());
  ASSERT_TRUE(db_->InsertVector("docs", 4, direction(1.0F, 0.0F)).has_value());
  Run("UPDATE docs SET author = 'Alice' WHERE id <= 3;");
  Run("UPDATE docs SET author = 'Bob' WHERE id = 4;");

  const std::vector<Value> parameters{Value::Vector(query)};
  const ResultSet result =
      Run("SELECT id FROM docs WHERE author = 'Alice' ORDER BY embedding <=> ? "
          "LIMIT 2;",
          parameters);
  EXPECT_EQ(Lines(result), (std::vector<std::string>{"1", "2"}));
}

TEST_F(ExecutionTest, HybridQueryAgreesWithAnUnfilteredSearchOverTheSameRows) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, author TEXT, "
      "embedding VECTOR(384));");
  Run("CREATE INDEX idx_author ON docs (author);");

  std::mt19937_64 rng(20260811);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  for (std::int64_t id = 1; id <= 60; ++id) {
    std::vector<float> embedding(384);
    for (float& component : embedding) {
      component = distribution(rng);
    }
    ASSERT_TRUE(db_->InsertVector("docs", id, embedding).has_value());
  }
  Run("UPDATE docs SET author = 'Alice' WHERE id <= 30;");
  Run("UPDATE docs SET author = 'Bob' WHERE id > 30;");

  std::vector<float> query(384);
  for (float& component : query) {
    component = distribution(rng);
  }
  const std::vector<Value> parameters{Value::Vector(query)};

  const ResultSet filtered =
      Run("SELECT id FROM docs WHERE author = 'Alice' ORDER BY embedding <=> ? "
          "LIMIT 5;",
          parameters);
  ASSERT_EQ(filtered.rows.size(), 5U);

  // The same question asked without an index in the way: rank every Alice row
  // by distance and take five. The filtered plan must not lose a candidate.
  const ResultSet ranked = Run(
      "SELECT id FROM docs WHERE author = 'Alice' ORDER BY embedding <=> ?;",
      parameters);
  ASSERT_EQ(ranked.rows.size(), 30U);
  std::vector<std::string> expected = Lines(ranked);
  expected.resize(5);
  EXPECT_EQ(Lines(filtered), expected);
}

TEST_F(ExecutionTest, VectorSearchWithNoFilterScansEverything) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  for (std::int64_t id = 1; id <= 10; ++id) {
    std::vector<float> embedding(384, 0.0F);
    embedding[0] = 1.0F;
    embedding[static_cast<std::size_t>(id)] = 1.0F;
    ASSERT_TRUE(db_->InsertVector("docs", id, embedding).has_value());
  }

  std::vector<float> query(384, 0.0F);
  query[0] = 1.0F;
  query[3] = 1.0F;
  const std::vector<Value> parameters{Value::Vector(query)};

  const ResultSet result =
      Run("SELECT id FROM docs ORDER BY embedding <=> ? LIMIT 1;", parameters);
  EXPECT_EQ(Lines(result), (std::vector<std::string>{"3"}));
}

// SPEC 15's rule is about ordering, not about output, so it is only observable
// through how much work the scan did. A LIMIT must not change which rows
// qualify.
TEST_F(ExecutionTest, HybridQueryRespectsOffset) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  for (std::int64_t id = 1; id <= 5; ++id) {
    std::vector<float> embedding(384, 0.0F);
    embedding[0] = 1.0F;
    embedding[1] = static_cast<float>(id);
    ASSERT_TRUE(db_->InsertVector("docs", id, embedding).has_value());
  }

  std::vector<float> query(384, 0.0F);
  query[0] = 1.0F;
  const std::vector<Value> parameters{Value::Vector(query)};

  const ResultSet all =
      Run("SELECT id FROM docs ORDER BY embedding <=> ? LIMIT 5;", parameters);
  const ResultSet skipped =
      Run("SELECT id FROM docs ORDER BY embedding <=> ? LIMIT 2 OFFSET 2;",
          parameters);
  ASSERT_EQ(all.rows.size(), 5U);
  ASSERT_EQ(skipped.rows.size(), 2U);
  const std::vector<std::string> lines = Lines(all);
  EXPECT_EQ(Lines(skipped), (std::vector<std::string>{lines[2], lines[3]}));
}

// --- EXPLAIN -----------------------------------------------------------------

TEST_F(ExecutionTest, ExplainDescribesThePlanWithoutRunningIt) {
  SeedDocs();
  auto plan = db_->Explain("SELECT id FROM docs WHERE author = 'Alice';");
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  EXPECT_NE(plan->find("Projection"), std::string::npos) << *plan;

  const ResultSet explained =
      Run("EXPLAIN SELECT id FROM docs WHERE author = 'Alice';");
  ASSERT_EQ(explained.rows.size(), 1U);
  EXPECT_EQ(explained.column_names, (std::vector<std::string>{"plan"}));
  // EXPLAIN must not have modified anything.
  EXPECT_EQ(Run("SELECT * FROM docs;").rows.size(), 4U);
}

}  // namespace
}  // namespace vectorlite
