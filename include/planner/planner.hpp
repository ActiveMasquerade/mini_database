// include/planner/planner.hpp
//
// AST → physical plan (SPEC 5.3). The planner never executes anything: it reads
// schemas out of the catalog, decides how each table should be reached, and
// hands the execution engine a plan.
//
// Three decisions live here.
//
//   Predicate pushdown. A WHERE clause is split into conjuncts; whichever ones
//   an access path can satisfy by positioning its cursor are absorbed into that
//   path, and only the remainder becomes a Filter. A predicate the access path
//   already guarantees is not re-checked per row.
//
//   Index selection. Each index on the table — and the primary key, which is
//   the table's own B+Tree and needs no indirection — is scored against the
//   conjuncts, and the cheapest wins. Ties break on name, so a plan is a
//   function of the query and the schema alone and golden files stay stable.
//
//   Vector scan planning. `ORDER BY <vector column> <=> <query> LIMIT k`
//   becomes a VectorScan rather than a Sort over every row's distance. SPEC
//   15's rule — never search before filtering — is enforced by construction:
//   the VectorScan is built on top of the access path and its residual filter,
//   so its input is already the filtered candidate set.
//
// Costs are in units of "rows touched". When a pager is available the planner
// samples the table's B+Tree for an estimated row count (BTree::Estimate,
// one root-to-leaf descent) and scales the costs by it, so a plan reflects how
// much data there actually is. Without one — a planner constructed for a plan
// test, say — it falls back to an assumed size, which is also what it uses for
// a table too small to sample meaningfully: a table is not going to stay empty,
// and choosing a plan on the assumption that it will is how a query gets slower
// as its data grows.
//
// Selectivity is still structural: the engine collects no per-column
// distribution, so "an equality pins a column" is worth a fixed factor rather
// than a measured one. SPEC 5.3 marks full statistical cost estimation
// `(future)`, and inventing distributions the engine never gathered would make
// the numbers look more trustworthy than they are.

#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/result.hpp"
#include "common/value.hpp"
#include "pager/pager.hpp"
#include "parser/ast.hpp"
#include "planner/plan.hpp"

namespace vectorlite {

class Planner {
 public:
  // `pager` is optional so a planner can be built for a plan that will never
  // run — EXPLAIN and the golden-plan tests — without a database open. With
  // one, the cost model uses sampled table sizes instead of an assumed one.
  explicit Planner(const Catalog& catalog, Pager* pager = nullptr)
      : catalog_(&catalog), pager_(pager) {}

  // Plans one statement. `parameters` is needed at plan time rather than only
  // at execution time because `WHERE id = ?` is only an indexable equality once
  // the value behind the placeholder is known.
  //
  // Fails with kUnsupportedSyntax for statements that have no plan of their own
  // (DDL and transaction control, which the engine handles directly).
  [[nodiscard]] Result<PlanNodePtr> Plan(
      const Statement& statement, std::span<const Value> parameters = {}) const;

 private:
  // A scan plus whatever the scan does not enforce on its own. Splitting it
  // this way is what predicate pushdown is: the caller builds a Filter only
  // from `residual`, and builds none at all when it is empty.
  struct AccessPath {
    PlanNodePtr scan;
    std::vector<const Expression*> residual;
  };

  [[nodiscard]] Result<PlanNodePtr> PlanSelect(
      const SelectStatement& statement,
      std::span<const Value> parameters) const;
  [[nodiscard]] Result<PlanNodePtr> PlanInsert(
      const InsertStatement& statement) const;
  [[nodiscard]] Result<PlanNodePtr> PlanDelete(
      const DeleteStatement& statement,
      std::span<const Value> parameters) const;
  [[nodiscard]] Result<PlanNodePtr> PlanUpdate(
      const UpdateStatement& statement,
      std::span<const Value> parameters) const;

  // Scores every usable access path for `schema` against `where` and returns
  // the cheapest, along with the conjuncts it does not enforce.
  [[nodiscard]] Result<AccessPath> ChooseAccessPath(
      const TableSchema& schema, const Expression* where,
      std::span<const Value> parameters) const;

  // Rows the table is assumed to hold, sampled when a pager is available.
  [[nodiscard]] double EstimateRows(const TableSchema& schema) const;

  const Catalog* catalog_;
  Pager* pager_;
};

}  // namespace vectorlite
