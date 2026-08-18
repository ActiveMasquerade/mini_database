// include/parser/ast.hpp
//
// The logical AST (SPEC 3: `SQL -> Parser -> Logical AST -> Planner`).
//
// This is a pure data structure: it describes what the user wrote, not how to
// execute it. Deciding that a WHERE clause can drive an index scan, or that a
// vector distance should run after a filter, is the planner's job (SPEC 5.3),
// so nothing here refers to pages, trees, or operators.
//
// Expressions form a tree of owning unique_ptrs. A variant-of-values would
// avoid the indirection, but expressions are recursive and a std::variant
// cannot contain itself; the alternative is a flat node pool, which buys
// nothing here because expression trees are parsed once and are tiny.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/value.hpp"

namespace vectorlite {

// --- Expressions -------------------------------------------------------------

enum class BinaryOp : std::uint8_t {
  kEqual,
  kNotEqual,
  kLess,
  kLessEqual,
  kGreater,
  kGreaterEqual,
  kAnd,
  kOr,
  kAdd,
  kSubtract,
  kMultiply,
  kDivide,
  // The vector distance operator, `<=>`, as used in SPEC 15's hybrid query.
  // It is a binary operator syntactically; the planner recognises it and turns
  // it into a VectorScan rather than an ordinary expression evaluation.
  kVectorDistance,
};

enum class UnaryOp : std::uint8_t {
  kNot,
  kNegate,
};

[[nodiscard]] std::string_view BinaryOpSymbol(BinaryOp op) noexcept;
[[nodiscard]] std::string_view UnaryOpSymbol(UnaryOp op) noexcept;

// True for operators that yield a boolean, which is what a WHERE clause needs
// and what the planner may push down into a scan.
[[nodiscard]] bool IsComparison(BinaryOp op) noexcept;

struct Expression;
using ExpressionPtr = std::unique_ptr<Expression>;

struct LiteralExpr {
  Value value;
};

struct ColumnRefExpr {
  // Empty when the query did not qualify the column. v1 has no joins
  // (SPEC 21), so this is only ever the queried table's own name.
  std::string table;
  std::string column;
};

// A `?` placeholder. Numbered left to right from zero as they are parsed, so a
// caller binds by position.
struct ParameterExpr {
  std::uint16_t index = 0;
};

struct UnaryExpr {
  UnaryOp op = UnaryOp::kNot;
  ExpressionPtr operand;
};

struct BinaryExpr {
  BinaryOp op = BinaryOp::kEqual;
  ExpressionPtr left;
  ExpressionPtr right;
};

// `x IS NULL` / `x IS NOT NULL`. Kept out of BinaryOp because NULL comparison
// is not the same operation as equality — `x = NULL` is never true, while
// `x IS NULL` can be.
struct IsNullExpr {
  ExpressionPtr operand;
  bool negated = false;
};

// `x BETWEEN lo AND hi`. Preserved rather than desugared into two comparisons
// because it is precisely the shape the planner turns into a range scan
// (SPEC 5.3), and recovering it from a conjunction would be needless work.
struct BetweenExpr {
  ExpressionPtr operand;
  ExpressionPtr lower;
  ExpressionPtr upper;
  bool negated = false;
};

struct Expression {
  std::variant<LiteralExpr, ColumnRefExpr, ParameterExpr, UnaryExpr, BinaryExpr,
               IsNullExpr, BetweenExpr>
      node;

  // Reconstructs SQL-ish text. Used by EXPLAIN and by the planner's golden-file
  // tests (SPEC 18), so its output is a checked-in contract.
  [[nodiscard]] std::string ToString() const;
};

template <typename T>
[[nodiscard]] ExpressionPtr MakeExpression(T node) {
  auto expression = std::make_unique<Expression>();
  expression->node = std::move(node);
  return expression;
}

// --- Statements --------------------------------------------------------------

struct ColumnDefinition {
  std::string name;
  ColumnType type;
  bool primary_key = false;
  bool not_null = false;
};

struct CreateTableStatement {
  std::string table;
  std::vector<ColumnDefinition> columns;
  bool if_not_exists = false;
};

struct CreateIndexStatement {
  std::string index;
  std::string table;
  std::vector<std::string> columns;
  bool unique = false;
  bool if_not_exists = false;
};

struct InsertStatement {
  std::string table;
  // Empty when the statement did not name columns, meaning "every column in
  // declaration order".
  std::vector<std::string> columns;
  // One entry per VALUES tuple, so multi-row INSERT is the general case and a
  // single-row INSERT is the degenerate one.
  std::vector<std::vector<ExpressionPtr>> rows;
};

struct Assignment {
  std::string column;
  ExpressionPtr value;
};

struct UpdateStatement {
  std::string table;
  std::vector<Assignment> assignments;
  ExpressionPtr where;  // null when the statement had no WHERE
};

struct DeleteStatement {
  std::string table;
  ExpressionPtr where;
};

// One item in the select list. `expression` is null for `SELECT *`.
struct SelectItem {
  ExpressionPtr expression;
  std::string alias;
  bool is_star = false;
};

struct OrderByItem {
  ExpressionPtr expression;
  bool descending = false;
};

struct SelectStatement {
  std::vector<SelectItem> columns;
  std::string table;
  ExpressionPtr where;
  std::vector<OrderByItem> order_by;
  // nullopt when the query had no LIMIT/OFFSET.
  std::optional<std::int64_t> limit;
  std::optional<std::int64_t> offset;
};

// BEGIN / COMMIT / ROLLBACK carry no operands in v1 (SPEC 10 defers savepoints
// and isolation-level syntax), so one node with a kind tag beats three empty
// structs.
enum class TransactionAction : std::uint8_t {
  kBegin,
  kCommit,
  kRollback,
};

struct TransactionStatement {
  TransactionAction action = TransactionAction::kBegin;
};

struct Statement;
using StatementPtr = std::unique_ptr<Statement>;

// EXPLAIN wraps the statement it describes, so `EXPLAIN SELECT ...` parses the
// inner statement with exactly the same code path as a bare SELECT.
struct ExplainStatement {
  StatementPtr statement;
};

struct Statement {
  std::variant<CreateTableStatement, CreateIndexStatement, InsertStatement,
               UpdateStatement, DeleteStatement, SelectStatement,
               TransactionStatement, ExplainStatement>
      node;

  [[nodiscard]] std::string_view KindName() const noexcept;
};

template <typename T>
[[nodiscard]] StatementPtr MakeStatement(T node) {
  auto statement = std::make_unique<Statement>();
  statement->node = std::move(node);
  return statement;
}

}  // namespace vectorlite
