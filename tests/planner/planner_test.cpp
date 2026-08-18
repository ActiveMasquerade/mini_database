// tests/planner/planner_test.cpp
//
// SPEC 18 asks the planner for "expected physical plan shape for representative
// queries (golden-file comparison)", which is M9's exit criterion together with
// hybrid queries (SPEC 15) returning correct results.
//
// Golden files live in tests/planner/golden/. Running with
// VECTORLITE_REWRITE_GOLDEN=1 rewrites them, which is how a deliberate plan
// change is made — the resulting diff is the thing a reviewer reads. A test
// that regenerated its own expectations silently would assert nothing, so the
// rewrite is opt-in and never happens in CI.

#include "planner/planner.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "parser/parser.hpp"
#include "planner/plan.hpp"
#include "storage/database.hpp"
#include "support/temp_database.hpp"

namespace vectorlite {
namespace {

std::filesystem::path GoldenPath(const std::string& name) {
  return std::filesystem::path(VECTORLITE_PLANNER_GOLDEN_DIR) / (name + ".txt");
}

bool RewritingGolden() {
  const char* flag = std::getenv("VECTORLITE_REWRITE_GOLDEN");
  return flag != nullptr && std::string(flag) == "1";
}

class PlannerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = testing_support::TempDirForCurrentTest("planner");
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);

    DatabaseOptions options;
    options.logger = Logger(LogLevel::kOff, NullSink());
    auto db = Database::Create(dir_ / "vectorlite.db", options);
    ASSERT_TRUE(db.has_value()) << db.error().ToString();
    db_ = std::make_unique<Database>(std::move(*db));

    // One schema for every plan test, so the golden files can be read side by
    // side without each one implying a different table.
    Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, author TEXT, year INTEGER, "
        "title TEXT, embedding VECTOR(384));");
    Run("CREATE INDEX idx_author ON docs (author);");
    Run("CREATE INDEX idx_author_year ON docs (author, year);");
    Run("CREATE UNIQUE INDEX idx_title ON docs (title);");
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void Run(const std::string& sql) {
    auto result = db_->Execute(sql);
    ASSERT_TRUE(result.has_value()) << sql << ": " << result.error().ToString();
  }

  // The plan text for one statement, which is exactly what EXPLAIN returns.
  [[nodiscard]] std::string PlanText(const std::string& sql,
                                     std::span<const Value> parameters = {}) {
    Parser parser;
    auto statement = parser.Parse(sql);
    EXPECT_TRUE(statement.has_value())
        << sql << ": "
        << (statement.has_value() ? "" : statement.error().ToString());
    if (!statement.has_value()) {
      return {};
    }
    auto plan = Planner(db_->catalog()).Plan(**statement, parameters);
    EXPECT_TRUE(plan.has_value())
        << sql << ": " << (plan.has_value() ? "" : plan.error().ToString());
    if (!plan.has_value()) {
      return {};
    }
    return (*plan)->ToString();
  }

  // Compares the plan for `sql` against golden/<name>.txt.
  void ExpectGoldenPlan(const std::string& name, const std::string& sql,
                        std::span<const Value> parameters = {}) {
    const std::string actual = PlanText(sql, parameters);
    const std::filesystem::path path = GoldenPath(name);

    if (RewritingGolden()) {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      ASSERT_TRUE(out) << "cannot write " << path;
      out << "-- " << sql << "\n" << actual;
      return;
    }

    std::ifstream in(path, std::ios::binary);
    ASSERT_TRUE(in) << "missing golden file " << path
                    << "; regenerate with VECTORLITE_REWRITE_GOLDEN=1";
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string golden = buffer.str();

    // The first line of a golden file is the query it came from, so the file
    // is readable on its own.
    const std::size_t body = golden.find('\n');
    ASSERT_NE(body, std::string::npos) << path << " is malformed";
    EXPECT_EQ(actual, golden.substr(body + 1))
        << "plan for: " << sql
        << "\nregenerate with VECTORLITE_REWRITE_GOLDEN=1 if this change is "
           "intended";
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

// --- Golden plans -----------------------------------------------------------

TEST_F(PlannerTest, GoldenFullScan) {
  ExpectGoldenPlan("full_scan", "SELECT * FROM docs;");
}

TEST_F(PlannerTest, GoldenPrimaryKeyEquality) {
  ExpectGoldenPlan("primary_key_equality", "SELECT * FROM docs WHERE id = 7;");
}

TEST_F(PlannerTest, GoldenPrimaryKeyRange) {
  ExpectGoldenPlan("primary_key_range",
                   "SELECT id, title FROM docs WHERE id >= 10 AND id <= 20;");
}

TEST_F(PlannerTest, GoldenIndexEquality) {
  ExpectGoldenPlan("index_equality",
                   "SELECT * FROM docs WHERE author = 'Alice';");
}

TEST_F(PlannerTest, GoldenCompositeIndex) {
  ExpectGoldenPlan(
      "composite_index",
      "SELECT * FROM docs WHERE author = 'Alice' AND year = 2020;");
}

TEST_F(PlannerTest, GoldenResidualPredicate) {
  ExpectGoldenPlan(
      "residual_predicate",
      "SELECT * FROM docs WHERE author = 'Alice' AND title <> 'x';");
}

TEST_F(PlannerTest, GoldenUnindexedPredicate) {
  ExpectGoldenPlan("unindexed_predicate",
                   "SELECT * FROM docs WHERE year > 2000;");
}

TEST_F(PlannerTest, GoldenSortAndLimit) {
  ExpectGoldenPlan("sort_and_limit",
                   "SELECT title FROM docs ORDER BY year DESC LIMIT 5;");
}

// SPEC 15's worked example.
TEST_F(PlannerTest, GoldenHybridQuery) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  ExpectGoldenPlan(
      "hybrid_query",
      "SELECT * FROM docs WHERE author = 'Alice' ORDER BY embedding <=> ? "
      "LIMIT 20;",
      parameters);
}

TEST_F(PlannerTest, GoldenVectorScanWithoutFilter) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  ExpectGoldenPlan("vector_scan_only",
                   "SELECT id FROM docs ORDER BY embedding <=> ? LIMIT 10;",
                   parameters);
}

TEST_F(PlannerTest, GoldenDelete) {
  ExpectGoldenPlan("delete_by_index",
                   "DELETE FROM docs WHERE author = 'Alice';");
}

TEST_F(PlannerTest, GoldenUpdate) {
  ExpectGoldenPlan("update_by_primary_key",
                   "UPDATE docs SET title = 'new' WHERE id = 3;");
}

TEST_F(PlannerTest, GoldenInsert) {
  ExpectGoldenPlan(
      "insert",
      "INSERT INTO docs (id, author) VALUES (1, 'Alice'), (2, 'Bob');");
}

// --- Index selection --------------------------------------------------------

TEST_F(PlannerTest, PrefersThePrimaryKeyOverASecondaryIndex) {
  // Both are usable; the primary key wins because it addresses the table's own
  // tree and needs no second descent per row.
  const std::string plan =
      PlanText("SELECT * FROM docs WHERE id = 1 AND author = 'Alice';");
  EXPECT_NE(plan.find("PrimaryKeyScan"), std::string::npos) << plan;
  EXPECT_EQ(plan.find("IndexScan"), std::string::npos) << plan;
}

TEST_F(PlannerTest, PrefersTheCompositeIndexWhenBothColumnsAreConstrained) {
  const std::string plan =
      PlanText("SELECT * FROM docs WHERE author = 'Alice' AND year = 2020;");
  EXPECT_NE(plan.find("idx_author_year"), std::string::npos) << plan;
}

TEST_F(PlannerTest, IgnoresAnIndexWhoseLeadingColumnIsUnconstrained) {
  // idx_author_year cannot help a query that only constrains year: the entries
  // for one year are scattered across every author.
  const std::string plan = PlanText("SELECT * FROM docs WHERE year = 2020;");
  EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
}

TEST_F(PlannerTest, UsesAnIndexForAParameterizedEquality) {
  const std::vector<Value> parameters{Value::Text("Alice")};
  const std::string plan =
      PlanText("SELECT * FROM docs WHERE author = ?;", parameters);
  EXPECT_NE(plan.find("idx_author"), std::string::npos) << plan;
  EXPECT_NE(plan.find("'Alice'"), std::string::npos) << plan;
}

TEST_F(PlannerTest, RecognizesAConstantOnTheLeft) {
  const std::string plan = PlanText("SELECT * FROM docs WHERE 7 = id;");
  EXPECT_NE(plan.find("PrimaryKeyScan"), std::string::npos) << plan;
}

TEST_F(PlannerTest, MirrorsAnInequalityWrittenBackwards) {
  // `10 < id` is `id > 10`, so the scan must start above 10, not below it.
  const std::string plan = PlanText("SELECT * FROM docs WHERE 10 < id;");
  EXPECT_NE(plan.find("pk >= 11"), std::string::npos) << plan;
}

// --- Predicate pushdown -----------------------------------------------------

TEST_F(PlannerTest, AnAbsorbedPredicateLeavesNoFilter) {
  const std::string plan = PlanText("SELECT * FROM docs WHERE id = 7;");
  EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
}

TEST_F(PlannerTest, OnlyTheUnabsorbedConjunctsBecomeFilters) {
  const std::string plan = PlanText(
      "SELECT * FROM docs WHERE author = 'Alice' AND year = 2020 AND title <> "
      "'x';");
  // author and year are both in idx_author_year, so the Filter must carry the
  // title comparison and nothing else.
  const std::size_t filter = plan.find("Filter(");
  ASSERT_NE(filter, std::string::npos) << plan;
  const std::string line =
      plan.substr(filter, plan.find('\n', filter) - filter);
  EXPECT_NE(line.find("title"), std::string::npos) << plan;
  EXPECT_EQ(line.find("author"), std::string::npos) << plan;
  EXPECT_EQ(line.find("year"), std::string::npos) << plan;
}

// A strict text inequality cannot be tightened into an inclusive key bound —
// there is no next string — so the conjunct must survive as a Filter or rows
// equal to the bound would be returned.
TEST_F(PlannerTest, KeepsAStrictTextBoundAsAFilter) {
  const std::string plan = PlanText("SELECT * FROM docs WHERE title > 'm';");
  EXPECT_NE(plan.find("Filter"), std::string::npos) << plan;
}

// An integer strict bound has a next value, so it becomes an inclusive one and
// needs no re-check.
TEST_F(PlannerTest, TightensAStrictIntegerBound) {
  const std::string plan = PlanText("SELECT * FROM docs WHERE id > 10;");
  EXPECT_NE(plan.find("pk >= 11"), std::string::npos) << plan;
  EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
}

// --- Vector planning --------------------------------------------------------

TEST_F(PlannerTest, VectorScanSitsAboveTheRelationalFilter) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  const std::string plan = PlanText(
      "SELECT * FROM docs WHERE author = 'Alice' ORDER BY embedding <=> ? "
      "LIMIT 20;",
      parameters);
  const std::size_t vector_scan = plan.find("VectorScan");
  const std::size_t index_scan = plan.find("IndexScan");
  ASSERT_NE(vector_scan, std::string::npos) << plan;
  ASSERT_NE(index_scan, std::string::npos) << plan;
  // Deeper in the text means deeper in the tree: SPEC 15 requires the filtering
  // to happen first, which is the same thing as it being the vector scan's
  // input.
  EXPECT_LT(vector_scan, index_scan) << plan;
  EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
}

TEST_F(PlannerTest, VectorOrderWithoutALimitStaysASort) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  // With no LIMIT there is no K, so there is no top-K to do.
  const std::string plan =
      PlanText("SELECT * FROM docs ORDER BY embedding <=> ?;", parameters);
  EXPECT_NE(plan.find("Sort"), std::string::npos) << plan;
  EXPECT_EQ(plan.find("VectorScan"), std::string::npos) << plan;
}

TEST_F(PlannerTest, VectorScanKeepsEnoughRowsForTheOffset) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  const std::string plan =
      PlanText("SELECT * FROM docs ORDER BY embedding <=> ? LIMIT 10 OFFSET 5;",
               parameters);
  EXPECT_NE(plan.find("k=15"), std::string::npos) << plan;
}

TEST_F(PlannerTest, ADescendingDistanceOrderIsNotATopKQuery) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  const std::string plan = PlanText(
      "SELECT * FROM docs ORDER BY embedding <=> ? DESC LIMIT 5;", parameters);
  EXPECT_NE(plan.find("Sort"), std::string::npos) << plan;
  EXPECT_EQ(plan.find("VectorScan"), std::string::npos) << plan;
}

TEST_F(PlannerTest, ADistanceOnANonVectorColumnIsNotATopKQuery) {
  const std::vector<Value> parameters{Value::Vector(std::vector<float>(384))};
  const std::string plan =
      PlanText("SELECT * FROM docs ORDER BY year <=> ? LIMIT 5;", parameters);
  EXPECT_EQ(plan.find("VectorScan"), std::string::npos) << plan;
}

// --- Errors -----------------------------------------------------------------

TEST_F(PlannerTest, ReportsAnUnknownTable) {
  Parser parser;
  auto statement = parser.Parse("SELECT * FROM missing;");
  ASSERT_TRUE(statement.has_value());
  auto plan = Planner(db_->catalog()).Plan(**statement);
  ASSERT_FALSE(plan.has_value());
  EXPECT_EQ(plan.error().code(), ErrorCode::kTableNotFound);
}

TEST_F(PlannerTest, DdlHasNoPlanOfItsOwn) {
  Parser parser;
  auto statement = parser.Parse("CREATE TABLE t (id INTEGER);");
  ASSERT_TRUE(statement.has_value());
  auto plan = Planner(db_->catalog()).Plan(**statement);
  ASSERT_FALSE(plan.has_value());
  EXPECT_EQ(plan.error().code(), ErrorCode::kUnsupportedSyntax);
}

}  // namespace
}  // namespace vectorlite
