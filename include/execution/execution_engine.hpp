// include/execution/execution_engine.hpp
//
// Turns a parsed statement into an operator tree, runs it, and collects the
// result (SPEC 5.4).
//
// The engine no longer decides how a statement should run. The planner
// (SPEC 5.3) chooses the access path and the plan shape; this translates that
// plan into operators, opening the tables and encoding the key bounds the plan
// describes in column values. Everything that is a *choice* lives in planner/;
// everything that touches storage lives here.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/result.hpp"
#include "common/value.hpp"
#include "execution/operators.hpp"
#include "pager/pager.hpp"
#include "parser/ast.hpp"
#include "planner/plan.hpp"
#include "planner/planner.hpp"

namespace vectorlite {

// The rows a statement produced, plus what to call their columns. A statement
// that modifies data returns one row holding the affected count, so callers
// never branch on statement kind to read a result.
struct ResultSet {
  std::vector<std::string> column_names;
  std::vector<Row> rows;

  [[nodiscard]] bool empty() const noexcept { return rows.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return rows.size(); }

  // The affected count from a modification statement, or 0 for a query.
  [[nodiscard]] std::int64_t rows_affected() const noexcept;

  // Renders as text for tests and EXPLAIN, one row per line.
  [[nodiscard]] std::string ToString() const;
};

class ExecutionEngine {
 public:
  ExecutionEngine(Pager& pager, Catalog& catalog)
      : pager_(&pager), catalog_(&catalog) {}

  // Runs one statement. `parameters` binds the `?` placeholders in order.
  [[nodiscard]] Result<ResultSet> Execute(
      const Statement& statement, std::span<const Value> parameters = {});

  // The plan a statement would run under, rendered as text. This is what
  // EXPLAIN returns and what the golden-plan tests compare; it describes the
  // plan without building operators, so it never opens a table.
  [[nodiscard]] Result<std::string> ExplainStatementText(
      const Statement& statement, std::span<const Value> parameters = {});

 private:
  [[nodiscard]] Result<ResultSet> ExecuteCreateTable(
      const CreateTableStatement& statement);
  [[nodiscard]] Result<ResultSet> ExecuteCreateIndex(
      const CreateIndexStatement& statement);

  // Translates one plan node and its children into operators. `bindings` are
  // the columns the node's input produces, which expression binding needs and
  // which only the scan at the bottom of a plan can supply.
  [[nodiscard]] Result<OperatorPtr> BuildOperator(
      const PlanNode& plan, std::span<const Value> parameters);

  // Split out because INSERT is the one plan node with no input operator: its
  // rows come from the statement, so it is a leaf rather than something built
  // on a scan.
  [[nodiscard]] Result<OperatorPtr> BuildInsert(
      const InsertPlan& plan, std::span<const Value> parameters);

  // Drains an operator tree into a result set, converting a failed operator
  // status into the Result<T> that SPEC 17 requires (RFC 0004).
  [[nodiscard]] static Result<ResultSet> Drain(Operator& root);

  Pager* pager_;
  Catalog* catalog_;
};

}  // namespace vectorlite
