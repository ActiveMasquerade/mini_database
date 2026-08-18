// tests/parser/parser_test.cpp
//
// SPEC 18 requires one test per supported statement (SPEC 5.1) plus invalid-SQL
// reporting, and SPEC 22.4 requires those tests to exist before the grammar
// does.
//
// Assertions go through Expression::ToString rather than walking the AST by
// hand wherever the shape is the point: a round trip that reproduces the
// intended parenthesization is a sharper statement about precedence than a
// chain of variant accesses, and it is the same rendering EXPLAIN and the
// planner's golden files depend on.

#include "parser/parser.hpp"

#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "parser/ast.hpp"

namespace vectorlite {
namespace {

class ParserTest : public ::testing::Test {
 protected:
  // Parses, requiring success. Returns nullptr (and fails the test) otherwise.
  [[nodiscard]] StatementPtr Parse(const std::string& sql) {
    auto statement = parser_.Parse(sql);
    EXPECT_TRUE(statement.has_value())
        << sql << "\n  -> "
        << (statement.has_value() ? "" : statement.error().ToString());
    return statement.has_value() ? std::move(*statement) : nullptr;
  }

  // Parses, requiring a syntax error. Returns the message for inspection.
  [[nodiscard]] std::string ParseError(const std::string& sql) {
    auto statement = parser_.Parse(sql);
    EXPECT_FALSE(statement.has_value()) << "expected a syntax error: " << sql;
    if (statement.has_value()) {
      return {};
    }
    EXPECT_TRUE(statement.error().code() == ErrorCode::kSyntaxError ||
                statement.error().code() == ErrorCode::kUnsupportedSyntax)
        << statement.error().ToString();
    EXPECT_FALSE(statement.error().is_fatal());
    return statement.error().message();
  }

  template <typename T>
  [[nodiscard]] const T* As(const StatementPtr& statement) {
    if (statement == nullptr) {
      return nullptr;
    }
    const T* node = std::get_if<T>(&statement->node);
    EXPECT_NE(node, nullptr) << "statement is a " << statement->KindName();
    return node;
  }

  // Renders a WHERE clause, for precedence assertions.
  [[nodiscard]] static std::string Render(const ExpressionPtr& expression) {
    return expression == nullptr ? "<null>" : expression->ToString();
  }

  Parser parser_;
};

// --- CREATE TABLE -----------------------------------------------------------

TEST_F(ParserTest, ParsesCreateTable) {
  auto statement =
      Parse("CREATE TABLE docs (id INTEGER PRIMARY KEY, title TEXT);");
  const auto* create = As<CreateTableStatement>(statement);
  ASSERT_NE(create, nullptr);

  EXPECT_EQ(create->table, "docs");
  EXPECT_FALSE(create->if_not_exists);
  ASSERT_EQ(create->columns.size(), 2U);

  EXPECT_EQ(create->columns[0].name, "id");
  EXPECT_EQ(create->columns[0].type, ColumnType::Integer());
  EXPECT_TRUE(create->columns[0].primary_key);

  EXPECT_EQ(create->columns[1].name, "title");
  EXPECT_EQ(create->columns[1].type, ColumnType::Text());
  EXPECT_FALSE(create->columns[1].primary_key);
}

TEST_F(ParserTest, ParsesEveryColumnType) {
  auto statement = Parse(
      "CREATE TABLE t (a INTEGER, b REAL, c TEXT, d VECTOR(384), "
      "e VECTOR(768), f VECTOR(1536));");
  const auto* create = As<CreateTableStatement>(statement);
  ASSERT_NE(create, nullptr);
  ASSERT_EQ(create->columns.size(), 6U);
  EXPECT_EQ(create->columns[0].type, ColumnType::Integer());
  EXPECT_EQ(create->columns[1].type, ColumnType::Real());
  EXPECT_EQ(create->columns[2].type, ColumnType::Text());
  EXPECT_EQ(create->columns[3].type, ColumnType::Vector(384));
  EXPECT_EQ(create->columns[4].type, ColumnType::Vector(768));
  EXPECT_EQ(create->columns[5].type, ColumnType::Vector(1536));
}

TEST_F(ParserTest, ParsesNotNullAndIfNotExists) {
  auto statement =
      Parse("CREATE TABLE IF NOT EXISTS t (a INTEGER NOT NULL PRIMARY KEY);");
  const auto* create = As<CreateTableStatement>(statement);
  ASSERT_NE(create, nullptr);
  EXPECT_TRUE(create->if_not_exists);
  ASSERT_EQ(create->columns.size(), 1U);
  EXPECT_TRUE(create->columns[0].not_null);
  EXPECT_TRUE(create->columns[0].primary_key);
}

// The parser enforces the syntactic shape; the catalog enforces which
// dimensions SPEC 13 actually allows. Both layers should reject 512, so this
// pins that the parser accepts the syntax and defers the policy.
TEST_F(ParserTest, ParsesAVectorDimensionThePolicyLayerWillReject) {
  auto statement = Parse("CREATE TABLE t (v VECTOR(512));");
  const auto* create = As<CreateTableStatement>(statement);
  ASSERT_NE(create, nullptr);
  EXPECT_EQ(create->columns[0].type, ColumnType::Vector(512));
}

// --- CREATE INDEX -----------------------------------------------------------

TEST_F(ParserTest, ParsesCreateIndex) {
  auto statement = Parse("CREATE INDEX docs_author ON docs (author);");
  const auto* create = As<CreateIndexStatement>(statement);
  ASSERT_NE(create, nullptr);
  EXPECT_EQ(create->index, "docs_author");
  EXPECT_EQ(create->table, "docs");
  EXPECT_FALSE(create->unique);
  ASSERT_EQ(create->columns.size(), 1U);
  EXPECT_EQ(create->columns[0], "author");
}

TEST_F(ParserTest, ParsesUniqueMultiColumnIndex) {
  auto statement =
      Parse("CREATE UNIQUE INDEX i ON docs (author, published, id);");
  const auto* create = As<CreateIndexStatement>(statement);
  ASSERT_NE(create, nullptr);
  EXPECT_TRUE(create->unique);
  EXPECT_EQ(create->columns,
            (std::vector<std::string>{"author", "published", "id"}));
}

// --- INSERT ------------------------------------------------------------------

TEST_F(ParserTest, ParsesInsert) {
  auto statement =
      Parse("INSERT INTO docs (id, title) VALUES (1, 'hello world');");
  const auto* insert = As<InsertStatement>(statement);
  ASSERT_NE(insert, nullptr);
  EXPECT_EQ(insert->table, "docs");
  EXPECT_EQ(insert->columns, (std::vector<std::string>{"id", "title"}));
  ASSERT_EQ(insert->rows.size(), 1U);
  ASSERT_EQ(insert->rows[0].size(), 2U);
  EXPECT_EQ(Render(insert->rows[0][0]), "1");
  EXPECT_EQ(Render(insert->rows[0][1]), "'hello world'");
}

TEST_F(ParserTest, ParsesInsertWithoutAColumnList) {
  auto statement = Parse("INSERT INTO docs VALUES (1, 'x');");
  const auto* insert = As<InsertStatement>(statement);
  ASSERT_NE(insert, nullptr);
  EXPECT_TRUE(insert->columns.empty());
  ASSERT_EQ(insert->rows.size(), 1U);
}

TEST_F(ParserTest, ParsesMultiRowInsert) {
  auto statement = Parse("INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c');");
  const auto* insert = As<InsertStatement>(statement);
  ASSERT_NE(insert, nullptr);
  ASSERT_EQ(insert->rows.size(), 3U);
  EXPECT_EQ(Render(insert->rows[2][0]), "3");
}

TEST_F(ParserTest, ParsesInsertWithNullAndNegativeLiterals) {
  auto statement = Parse("INSERT INTO t VALUES (-5, NULL, -2.5);");
  const auto* insert = As<InsertStatement>(statement);
  ASSERT_NE(insert, nullptr);
  ASSERT_EQ(insert->rows[0].size(), 3U);
  EXPECT_EQ(Render(insert->rows[0][0]), "(- 5)");
  EXPECT_EQ(Render(insert->rows[0][1]), "NULL");
  EXPECT_EQ(Render(insert->rows[0][2]), "(- 2.5)");
}

// --- UPDATE ------------------------------------------------------------------

TEST_F(ParserTest, ParsesUpdate) {
  auto statement =
      Parse("UPDATE docs SET title = 'new', views = 0 WHERE id = 7;");
  const auto* update = As<UpdateStatement>(statement);
  ASSERT_NE(update, nullptr);
  EXPECT_EQ(update->table, "docs");
  ASSERT_EQ(update->assignments.size(), 2U);
  EXPECT_EQ(update->assignments[0].column, "title");
  EXPECT_EQ(Render(update->assignments[0].value), "'new'");
  EXPECT_EQ(update->assignments[1].column, "views");
  EXPECT_EQ(Render(update->where), "(id = 7)");
}

TEST_F(ParserTest, ParsesUpdateWithoutWhere) {
  auto statement = Parse("UPDATE t SET a = 1;");
  const auto* update = As<UpdateStatement>(statement);
  ASSERT_NE(update, nullptr);
  EXPECT_EQ(update->where, nullptr);
}

// --- DELETE ------------------------------------------------------------------

TEST_F(ParserTest, ParsesDelete) {
  auto statement = Parse("DELETE FROM docs WHERE id = 3;");
  const auto* del = As<DeleteStatement>(statement);
  ASSERT_NE(del, nullptr);
  EXPECT_EQ(del->table, "docs");
  EXPECT_EQ(Render(del->where), "(id = 3)");
}

TEST_F(ParserTest, ParsesDeleteWithoutWhere) {
  auto statement = Parse("DELETE FROM docs;");
  const auto* del = As<DeleteStatement>(statement);
  ASSERT_NE(del, nullptr);
  EXPECT_EQ(del->where, nullptr);
}

// --- SELECT ------------------------------------------------------------------

TEST_F(ParserTest, ParsesSelectStar) {
  auto statement = Parse("SELECT * FROM docs;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(select->table, "docs");
  ASSERT_EQ(select->columns.size(), 1U);
  EXPECT_TRUE(select->columns[0].is_star);
  EXPECT_EQ(select->where, nullptr);
  EXPECT_TRUE(select->order_by.empty());
  EXPECT_FALSE(select->limit.has_value());
}

TEST_F(ParserTest, ParsesSelectListWithAliases) {
  auto statement = Parse("SELECT id, title AS headline, views FROM docs;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  ASSERT_EQ(select->columns.size(), 3U);
  EXPECT_EQ(Render(select->columns[0].expression), "id");
  EXPECT_EQ(select->columns[1].alias, "headline");
  EXPECT_TRUE(select->columns[2].alias.empty());
}

TEST_F(ParserTest, ParsesQualifiedColumnReferences) {
  auto statement = Parse("SELECT docs.id FROM docs WHERE docs.author = 'A';");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->columns[0].expression), "docs.id");
  EXPECT_EQ(Render(select->where), "(docs.author = 'A')");
}

TEST_F(ParserTest, ParsesOrderByAndLimitOffset) {
  auto statement = Parse(
      "SELECT * FROM docs ORDER BY views DESC, id ASC LIMIT 10 OFFSET 5;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  ASSERT_EQ(select->order_by.size(), 2U);
  EXPECT_EQ(Render(select->order_by[0].expression), "views");
  EXPECT_TRUE(select->order_by[0].descending);
  EXPECT_FALSE(select->order_by[1].descending);
  EXPECT_EQ(select->limit, 10);
  EXPECT_EQ(select->offset, 5);
}

TEST_F(ParserTest, OrderByDefaultsToAscending) {
  auto statement = Parse("SELECT * FROM t ORDER BY a;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  ASSERT_EQ(select->order_by.size(), 1U);
  EXPECT_FALSE(select->order_by[0].descending);
}

// --- Expressions and precedence ---------------------------------------------

TEST_F(ParserTest, AndBindsTighterThanOr) {
  auto statement = Parse("SELECT * FROM t WHERE a = 1 OR b = 2 AND c = 3;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "((a = 1) OR ((b = 2) AND (c = 3)))");
}

TEST_F(ParserTest, ParenthesesOverridePrecedence) {
  auto statement = Parse("SELECT * FROM t WHERE (a = 1 OR b = 2) AND c = 3;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "(((a = 1) OR (b = 2)) AND (c = 3))");
}

TEST_F(ParserTest, ArithmeticBindsTighterThanComparison) {
  auto statement = Parse("SELECT * FROM t WHERE a + b * 2 > 10;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "((a + (b * 2)) > 10)");
}

TEST_F(ParserTest, ParsesEveryComparisonOperator) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"a = 1", "(a = 1)"},   {"a <> 1", "(a <> 1)"}, {"a != 1", "(a <> 1)"},
      {"a < 1", "(a < 1)"},   {"a <= 1", "(a <= 1)"}, {"a > 1", "(a > 1)"},
      {"a >= 1", "(a >= 1)"},
  };
  for (const auto& [sql, expected] : cases) {
    auto statement = Parse("SELECT * FROM t WHERE " + sql + ";");
    const auto* select = As<SelectStatement>(statement);
    ASSERT_NE(select, nullptr) << sql;
    EXPECT_EQ(Render(select->where), expected) << sql;
  }
}

TEST_F(ParserTest, ParsesNotIsNullAndBetween) {
  auto statement = Parse(
      "SELECT * FROM t WHERE NOT a IS NULL AND b IS NOT NULL "
      "AND c BETWEEN 1 AND 10;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where),
            "(((NOT (a IS NULL)) AND (b IS NOT NULL)) "
            "AND (c BETWEEN 1 AND 10))");
}

// BETWEEN's own AND must not be mistaken for the boolean connective; getting
// this wrong parses `c BETWEEN 1 AND 10 AND d = 2` as a two-term BETWEEN.
TEST_F(ParserTest, BetweenDoesNotSwallowAFollowingAnd) {
  auto statement = Parse("SELECT * FROM t WHERE c BETWEEN 1 AND 10 AND d = 2;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "((c BETWEEN 1 AND 10) AND (d = 2))");
}

// --- Vector distance and parameters (SPEC 15) --------------------------------

TEST_F(ParserTest, ParsesTheHybridQueryFromTheSpec) {
  auto statement = Parse(
      "SELECT * FROM docs WHERE author = 'Alice' "
      "ORDER BY embedding <=> ? LIMIT 20;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(select->table, "docs");
  EXPECT_EQ(Render(select->where), "(author = 'Alice')");
  ASSERT_EQ(select->order_by.size(), 1U);
  EXPECT_EQ(Render(select->order_by[0].expression), "(embedding <=> ?0)");
  EXPECT_EQ(select->limit, 20);
}

TEST_F(ParserTest, VectorDistanceBindsTighterThanComparison) {
  auto statement = Parse("SELECT * FROM t WHERE embedding <=> ? < 0.5;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "((embedding <=> ?0) < 0.5)");
}

TEST_F(ParserTest, ParametersAreNumberedLeftToRight) {
  auto statement =
      Parse("SELECT * FROM t WHERE a = ? AND b = ? ORDER BY v <=> ?;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "((a = ?0) AND (b = ?1))");
  EXPECT_EQ(Render(select->order_by[0].expression), "(v <=> ?2)");
}

// --- Transactions and EXPLAIN ------------------------------------------------

TEST_F(ParserTest, ParsesTransactionControl) {
  const std::vector<std::pair<std::string, TransactionAction>> cases = {
      {"BEGIN;", TransactionAction::kBegin},
      {"COMMIT;", TransactionAction::kCommit},
      {"ROLLBACK;", TransactionAction::kRollback},
  };
  for (const auto& [sql, action] : cases) {
    auto statement = Parse(sql);
    const auto* transaction = As<TransactionStatement>(statement);
    ASSERT_NE(transaction, nullptr) << sql;
    EXPECT_EQ(transaction->action, action) << sql;
  }
}

TEST_F(ParserTest, ParsesExplainWrappingAStatement) {
  auto statement = Parse("EXPLAIN SELECT * FROM docs WHERE id = 1;");
  const auto* explain = As<ExplainStatement>(statement);
  ASSERT_NE(explain, nullptr);
  ASSERT_NE(explain->statement, nullptr);
  EXPECT_NE(std::get_if<SelectStatement>(&explain->statement->node), nullptr);
}

// --- Lexical details ---------------------------------------------------------

TEST_F(ParserTest, KeywordsAreCaseInsensitive) {
  auto statement = Parse("sElEcT * FrOm docs WhErE id = 1;");
  EXPECT_NE(As<SelectStatement>(statement), nullptr);
}

TEST_F(ParserTest, IdentifiersKeepTheirCase) {
  auto statement = Parse("SELECT MixedCase FROM MyTable;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(select->table, "MyTable");
  EXPECT_EQ(Render(select->columns[0].expression), "MixedCase");
}

TEST_F(ParserTest, ParsesDoubledSingleQuoteAsAnEscape) {
  auto statement = Parse("SELECT * FROM t WHERE a = 'it''s';");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(Render(select->where), "(a = 'it's')");
}

TEST_F(ParserTest, SkipsCommentsAndExtraWhitespace) {
  auto statement = Parse(
      "SELECT *  -- everything\n"
      "FROM /* the table */ docs\n"
      "WHERE id = 1;");
  const auto* select = As<SelectStatement>(statement);
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(select->table, "docs");
}

TEST_F(ParserTest, TrailingSemicolonIsOptional) {
  EXPECT_NE(As<SelectStatement>(Parse("SELECT * FROM t")), nullptr);
}

// --- Invalid SQL (SPEC 18) ---------------------------------------------------

TEST_F(ParserTest, ReportsMissingFrom) {
  const std::string message = ParseError("SELECT *;");
  EXPECT_NE(message.find("FROM"), std::string::npos) << message;
}

TEST_F(ParserTest, ReportsUnbalancedParentheses) {
  EXPECT_FALSE(ParseError("SELECT * FROM t WHERE (a = 1;").empty());
  EXPECT_FALSE(ParseError("CREATE TABLE t (a INTEGER;").empty());
}

TEST_F(ParserTest, ReportsUnterminatedString) {
  const std::string message = ParseError("SELECT * FROM t WHERE a = 'oops;");
  EXPECT_NE(message.find("string"), std::string::npos) << message;
}

TEST_F(ParserTest, ReportsAnUnknownStatementKeyword) {
  EXPECT_FALSE(ParseError("DROP TABLE t;").empty());
  EXPECT_FALSE(ParseError("banana;").empty());
}

TEST_F(ParserTest, ReportsTrailingJunkRatherThanIgnoringIt) {
  const std::string message = ParseError("SELECT * FROM t garbage here");
  EXPECT_FALSE(message.empty());
}

TEST_F(ParserTest, ReportsEmptyInput) {
  EXPECT_FALSE(ParseError("").empty());
  EXPECT_FALSE(ParseError("   \n  ").empty());
  EXPECT_FALSE(ParseError(";").empty());
}

TEST_F(ParserTest, ReportsIncompleteClauses) {
  EXPECT_FALSE(ParseError("SELECT * FROM t WHERE").empty());
  EXPECT_FALSE(ParseError("INSERT INTO t VALUES").empty());
  EXPECT_FALSE(ParseError("UPDATE t SET;").empty());
  EXPECT_FALSE(ParseError("CREATE TABLE t ();").empty());
  EXPECT_FALSE(ParseError("SELECT * FROM t ORDER BY;").empty());
  EXPECT_FALSE(ParseError("SELECT * FROM t LIMIT;").empty());
}

TEST_F(ParserTest, ReportsAKeywordUsedAsAnIdentifier) {
  EXPECT_FALSE(ParseError("CREATE TABLE select (a INTEGER);").empty());
}

TEST_F(ParserTest, ReportsAnUnknownColumnType) {
  const std::string message = ParseError("CREATE TABLE t (a BLOB);");
  EXPECT_FALSE(message.empty());
}

TEST_F(ParserTest, ReportsAVectorTypeWithoutADimension) {
  EXPECT_FALSE(ParseError("CREATE TABLE t (v VECTOR);").empty());
  EXPECT_FALSE(ParseError("CREATE TABLE t (v VECTOR());").empty());
  EXPECT_FALSE(ParseError("CREATE TABLE t (v VECTOR(abc));").empty());
}

TEST_F(ParserTest, ReportsAStrayOperator) {
  EXPECT_FALSE(ParseError("SELECT * FROM t WHERE a = = 1;").empty());
  EXPECT_FALSE(ParseError("SELECT * FROM t WHERE @ = 1;").empty());
}

TEST_F(ParserTest, ReportsANegativeLimit) {
  EXPECT_FALSE(ParseError("SELECT * FROM t LIMIT -1;").empty());
}

// An error should point at the offending text, not merely say "syntax error".
TEST_F(ParserTest, ErrorMessagesLocateTheProblem) {
  const std::string message = ParseError("SELECT * FROM t WHERE a === 1;");
  EXPECT_NE(message.find("offset"), std::string::npos) << message;
}

}  // namespace
}  // namespace vectorlite
