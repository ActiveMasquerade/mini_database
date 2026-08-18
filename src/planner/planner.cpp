#include "planner/planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "btree/btree.hpp"
#include "common/result.hpp"
#include "common/value.hpp"
#include "parser/ast.hpp"
#include "planner/plan.hpp"

namespace vectorlite {
namespace {

// --- Conjunct analysis -------------------------------------------------------

// Splits a predicate on AND. `a AND b AND c` is three independent facts about a
// row, and an access path that enforces one of them leaves the others to a
// Filter; treating the whole clause as opaque would mean an index could only
// ever be used for a query with a single condition.
void Flatten(const Expression* predicate,
             std::vector<const Expression*>& conjuncts) {
  if (predicate == nullptr) {
    return;
  }
  if (const auto* binary = std::get_if<BinaryExpr>(&predicate->node);
      binary != nullptr && binary->op == BinaryOp::kAnd) {
    Flatten(binary->left.get(), conjuncts);
    Flatten(binary->right.get(), conjuncts);
    return;
  }
  conjuncts.push_back(predicate);
}

// A constant the planner can evaluate without a row: a literal, or a parameter
// whose value the caller supplied. Anything else (a column reference, an
// arithmetic expression) is not usable for positioning a cursor, because its
// value is a property of the row rather than of the query.
std::optional<Value> ConstantValue(const Expression& expression,
                                   std::span<const Value> parameters) {
  if (const auto* literal = std::get_if<LiteralExpr>(&expression.node)) {
    return literal->value;
  }
  if (const auto* parameter = std::get_if<ParameterExpr>(&expression.node)) {
    if (parameter->index < parameters.size()) {
      return parameters[parameter->index];
    }
  }
  return std::nullopt;
}

// What one conjunct says about one column.
enum class Relation : std::uint8_t { kEqual, kAtLeast, kAtMost };

struct Constraint {
  std::string column;
  Relation relation = Relation::kEqual;
  Value value;
  // False when the bound is a weakening of what the conjunct actually said, so
  // the conjunct must stay in the residual predicate as well. A strict `>` on
  // text becomes an inclusive `>=` here, since text has no "next value".
  bool exact = true;
  // Index into the conjunct list, so an absorbed conjunct can be dropped.
  std::size_t conjunct = 0;
};

// Tightens a strict inequality into the inclusive form an access path can
// position on. Integers have a next value; nothing else in the key encoding
// does (SPEC 7 keys are integer and text), so text bounds are widened and the
// conjunct is re-checked by a Filter.
std::optional<Constraint> TightenStrict(Relation relation, const Value& value,
                                        bool greater) {
  if (value.type() != ValueType::kInteger) {
    Constraint constraint;
    constraint.relation = relation;
    constraint.value = value;
    constraint.exact = false;
    return constraint;
  }
  const std::int64_t bound = value.integer();
  if (greater) {
    if (bound == std::numeric_limits<std::int64_t>::max()) {
      return std::nullopt;  // `x > INT64_MAX` matches nothing; not worth a path
    }
    Constraint constraint;
    constraint.relation = Relation::kAtLeast;
    constraint.value = Value::Integer(bound + 1);
    return constraint;
  }
  if (bound == std::numeric_limits<std::int64_t>::min()) {
    return std::nullopt;
  }
  Constraint constraint;
  constraint.relation = Relation::kAtMost;
  constraint.value = Value::Integer(bound - 1);
  return constraint;
}

// Reads a conjunct as a constraint on a column, or reports that it is not one.
// Both `col op value` and `value op col` are recognized, since SQL allows
// either and a planner that only understood one order would silently miss half
// the indexable queries.
std::optional<Constraint> AsConstraint(const Expression& conjunct,
                                       std::span<const Value> parameters) {
  if (const auto* between = std::get_if<BetweenExpr>(&conjunct.node);
      between != nullptr && !between->negated) {
    const auto* column = std::get_if<ColumnRefExpr>(&between->operand->node);
    if (column == nullptr) {
      return std::nullopt;
    }
    // BETWEEN gives both bounds at once, but a Constraint carries one. The
    // lower is returned and the upper stays with the residual, which is the
    // conservative half of the pair: the scan starts in the right place and the
    // Filter stops it.
    auto low = ConstantValue(*between->lower, parameters);
    if (!low.has_value()) {
      return std::nullopt;
    }
    Constraint constraint;
    constraint.column = column->column;
    constraint.relation = Relation::kAtLeast;
    constraint.value = std::move(*low);
    constraint.exact = false;
    return constraint;
  }

  const auto* binary = std::get_if<BinaryExpr>(&conjunct.node);
  if (binary == nullptr) {
    return std::nullopt;
  }

  const ColumnRefExpr* column = std::get_if<ColumnRefExpr>(&binary->left->node);
  const Expression* other = binary->right.get();
  bool flipped = false;
  if (column == nullptr) {
    column = std::get_if<ColumnRefExpr>(&binary->right->node);
    other = binary->left.get();
    flipped = true;
  }
  if (column == nullptr || other == nullptr) {
    return std::nullopt;
  }
  auto value = ConstantValue(*other, parameters);
  if (!value.has_value() || value->type() == ValueType::kNull) {
    // A comparison with NULL is never true, and positioning a cursor on it
    // would be meaningless; let the Filter's three-valued logic handle it.
    return std::nullopt;
  }

  // `5 < x` is `x > 5`, so the operator mirrors when the column is on the
  // right.
  BinaryOp op = binary->op;
  if (flipped) {
    switch (op) {
      case BinaryOp::kLess:
        op = BinaryOp::kGreater;
        break;
      case BinaryOp::kLessEqual:
        op = BinaryOp::kGreaterEqual;
        break;
      case BinaryOp::kGreater:
        op = BinaryOp::kLess;
        break;
      case BinaryOp::kGreaterEqual:
        op = BinaryOp::kLessEqual;
        break;
      default:
        break;
    }
  }

  Constraint constraint;
  constraint.column = column->column;
  constraint.value = *value;
  switch (op) {
    case BinaryOp::kEqual:
      constraint.relation = Relation::kEqual;
      return constraint;
    case BinaryOp::kGreaterEqual:
      constraint.relation = Relation::kAtLeast;
      return constraint;
    case BinaryOp::kLessEqual:
      constraint.relation = Relation::kAtMost;
      return constraint;
    case BinaryOp::kGreater:
    case BinaryOp::kLess: {
      auto tightened = TightenStrict(
          op == BinaryOp::kGreater ? Relation::kAtLeast : Relation::kAtMost,
          *value, op == BinaryOp::kGreater);
      if (!tightened.has_value()) {
        return std::nullopt;
      }
      tightened->column = column->column;
      return tightened;
    }
    default:
      return std::nullopt;
  }
}

// --- Access path scoring -----------------------------------------------------

// What one pinned column, or one range bound, is assumed to remove. The ratio
// between them is the load-bearing part — an equality is worth more than a
// bound — not the absolute numbers, which no statistic the engine gathers could
// justify.
constexpr double kEqualitySelectivity = 10.0;
constexpr double kRangeSelectivity = 2.0;

// Rows assumed when the tree cannot be sampled, or is too small to sample
// meaningfully. A table that holds nothing today will hold something tomorrow,
// and a plan chosen on the assumption that it stays empty gets slower as the
// data arrives — so the floor is a size at which using an index is the right
// answer, which is also what SQLite assumes before ANALYZE has run.
constexpr double kAssumedRows = 1000.0;

// A secondary index entry names a row rather than holding it, so every hit
// costs a second descent into the table's own tree. That is what makes a
// primary-key range beat an equally selective secondary index, and what stops
// an index being used for a predicate that barely narrows anything.
constexpr double kIndirectionPenalty = 3.0;

// How much of a key's columns a set of constraints pins, and what that costs.
struct Match {
  ScanRange range;
  std::vector<std::size_t> absorbed;  // conjunct indices fully enforced
  double cost = 0.0;
  bool usable = false;
};

// Matches constraints against an ordered list of key columns. Equality is
// consumed left to right — an index on (a, b) is no use for a query that only
// constrains b — and one range may follow the equality prefix.
Match MatchKey(std::span<const std::string> key_columns,
               const std::vector<Constraint>& constraints, bool unique,
               double rows, double indirection) {
  Match match;
  std::size_t position = 0;

  for (; position < key_columns.size(); ++position) {
    const Constraint* found = nullptr;
    for (const Constraint& constraint : constraints) {
      if (constraint.relation == Relation::kEqual &&
          constraint.column == key_columns[position]) {
        found = &constraint;
        break;
      }
    }
    if (found == nullptr) {
      break;
    }
    match.range.equality.push_back(found->value);
    if (found->exact) {
      match.absorbed.push_back(found->conjunct);
    }
  }

  // A range on the first unpinned column narrows the scan further.
  //
  // A lower bound is always sound: the scan seeks to the first key at or after
  // it, and every key that should be visited sorts at or after it whatever
  // follows the bounded column.
  //
  // An upper bound is not. On a non-unique index a stored key carries the row's
  // primary key after the indexed columns, so `col <= v` would stop at the
  // bare `...v` and miss every `...v || pk` that follows it. It is therefore
  // only used when the bounded column is the last thing in the key, which means
  // a unique index (or the primary key itself); otherwise the conjunct is left
  // to the Filter, which costs a wider scan but cannot lose a row.
  if (position < key_columns.size()) {
    const bool upper_is_sound = unique && position + 1 == key_columns.size();
    for (const Constraint& constraint : constraints) {
      if (constraint.column != key_columns[position]) {
        continue;
      }
      if (constraint.relation == Relation::kAtLeast &&
          !match.range.lower.has_value()) {
        match.range.lower = constraint.value;
        if (constraint.exact) {
          match.absorbed.push_back(constraint.conjunct);
        }
      } else if (constraint.relation == Relation::kAtMost && upper_is_sound &&
                 !match.range.upper.has_value()) {
        match.range.upper = constraint.value;
        if (constraint.exact) {
          match.absorbed.push_back(constraint.conjunct);
        }
      }
    }
  }

  if (match.range.unbounded()) {
    return match;
  }
  match.usable = true;

  // A unique index with every column pinned identifies at most one row, which
  // is the only case where the selectivity is genuinely known rather than
  // assumed.
  const bool whole_key = match.range.equality.size() == key_columns.size();
  const bool point = whole_key && !match.range.lower.has_value() &&
                     !match.range.upper.has_value();
  if (unique && point) {
    match.cost = indirection;
    return match;
  }

  // Otherwise: start from the whole table and divide. Each pinned column
  // narrows the run of entries far more than a range bound does, which is what
  // makes a two-column match on (author, year) beat a one-column match on
  // (author) — without that, two equally "complete" indexes tie and the
  // tie-break picks by name, silently choosing the less selective one.
  double matched = rows;
  for (std::size_t i = 0; i < match.range.equality.size(); ++i) {
    matched /= kEqualitySelectivity;
  }
  if (match.range.lower.has_value() || match.range.upper.has_value()) {
    matched /= kRangeSelectivity;
  }
  match.cost = std::max(matched, 1.0) * indirection;
  return match;
}

// --- Vector query recognition ------------------------------------------------

struct VectorOrder {
  std::string column;
  std::uint16_t column_index = 0;
  const Expression* query = nullptr;
};

// Recognizes `ORDER BY <vector column> <=> <query>` ascending. Anything else —
// a descending order, a second sort key, a distance between two columns — is
// not a top-K query and keeps its Sort.
std::optional<VectorOrder> AsVectorOrder(const SelectStatement& statement,
                                         const TableSchema& schema) {
  if (statement.order_by.size() != 1 || statement.order_by.front().descending) {
    return std::nullopt;
  }
  const Expression& key = *statement.order_by.front().expression;
  const auto* binary = std::get_if<BinaryExpr>(&key.node);
  if (binary == nullptr || binary->op != BinaryOp::kVectorDistance) {
    return std::nullopt;
  }

  const ColumnRefExpr* column = std::get_if<ColumnRefExpr>(&binary->left->node);
  const Expression* query = binary->right.get();
  if (column == nullptr) {
    column = std::get_if<ColumnRefExpr>(&binary->right->node);
    query = binary->left.get();
  }
  if (column == nullptr) {
    return std::nullopt;
  }

  const auto index = schema.ColumnIndex(column->column);
  if (!index.has_value() ||
      schema.columns[*index].type.type != ValueType::kVector) {
    return std::nullopt;
  }
  // The other side must not be a column of this table, or the "query" is a
  // per-row value and there is no single vector to search for.
  if (std::holds_alternative<ColumnRefExpr>(query->node)) {
    return std::nullopt;
  }
  return VectorOrder{column->column, *index, query};
}

// Combines the surviving conjuncts back into one predicate for a Filter. The
// conjuncts are the original AST nodes, so an unsplit clause is returned
// unchanged and nothing is rebuilt.
PlanNodePtr AddFilter(PlanNodePtr child,
                      std::span<const Expression* const> residual) {
  for (const Expression* conjunct : residual) {
    child = MakePlan(FilterPlan{conjunct}, std::move(child));
  }
  return child;
}

}  // namespace

// --- Access path selection ---------------------------------------------------

double Planner::EstimateRows(const TableSchema& schema) const {
  if (pager_ == nullptr || !schema.root.IsValid()) {
    return kAssumedRows;
  }
  auto estimate = BTree(*pager_, schema.root).Estimate();
  if (!estimate.has_value()) {
    // A tree that cannot be sampled is not a planning failure: the statistic is
    // an optimization, and the query should still run.
    return kAssumedRows;
  }
  return std::max(static_cast<double>(estimate->estimated_entries),
                  kAssumedRows);
}

Result<Planner::AccessPath> Planner::ChooseAccessPath(
    const TableSchema& schema, const Expression* where,
    std::span<const Value> parameters) const {
  std::vector<const Expression*> conjuncts;
  Flatten(where, conjuncts);

  std::vector<Constraint> constraints;
  for (std::size_t i = 0; i < conjuncts.size(); ++i) {
    auto constraint = AsConstraint(*conjuncts[i], parameters);
    if (!constraint.has_value()) {
      continue;
    }
    // Only real columns; a constraint on a name the table does not have is a
    // user error, reported when the expression is bound rather than here.
    if (!schema.ColumnIndex(constraint->column).has_value()) {
      continue;
    }
    constraint->conjunct = i;
    constraints.push_back(std::move(*constraint));
  }

  const double rows = EstimateRows(schema);

  AccessPath best;
  best.scan = MakePlan(SeqScanPlan{schema.name});
  // A sequential scan reads every row, but reads them in order, which is the
  // cheapest way there is to read a row.
  double best_cost = rows;
  std::vector<std::size_t> best_absorbed;

  if (!constraints.empty()) {
    // The primary key first: it addresses the table's own tree, so a match
    // there beats an equally selective secondary index, which would have to
    // follow every hit back to the table.
    if (const auto pk = schema.primary_key_index(); pk.has_value()) {
      const std::vector<std::string> key{schema.columns[*pk].name};
      // No indirection penalty: the primary key *is* the table's tree, so a
      // hit is the row.
      const Match match =
          MatchKey(key, constraints, /*unique=*/true, rows, 1.0);
      if (match.usable && match.cost < best_cost) {
        best_cost = match.cost;
        best_absorbed = match.absorbed;
        best.scan = MakePlan(PrimaryKeyScanPlan{schema.name, match.range});
      }
    }

    auto indexes = catalog_->IndexesOnTable(schema.name);
    if (!indexes.has_value()) {
      return MakeError(indexes.error());
    }
    // Sorted by name so two indexes that score identically always resolve the
    // same way; a plan must not depend on catalog iteration order.
    std::ranges::sort(*indexes, {}, &IndexSchema::name);

    for (const IndexSchema& index : *indexes) {
      const Match match = MatchKey(index.columns, constraints, index.unique,
                                   rows, kIndirectionPenalty);
      if (match.usable && match.cost < best_cost) {
        best_cost = match.cost;
        best_absorbed = match.absorbed;
        best.scan = MakePlan(
            IndexScanPlan{schema.name, index.name, index.columns, match.range});
      }
    }
  }

  for (std::size_t i = 0; i < conjuncts.size(); ++i) {
    if (std::ranges::find(best_absorbed, i) == best_absorbed.end()) {
      best.residual.push_back(conjuncts[i]);
    }
  }
  return best;
}

// --- Statements --------------------------------------------------------------

Result<PlanNodePtr> Planner::Plan(const Statement& statement,
                                  std::span<const Value> parameters) const {
  if (const auto* select = std::get_if<SelectStatement>(&statement.node)) {
    return PlanSelect(*select, parameters);
  }
  if (const auto* insert = std::get_if<InsertStatement>(&statement.node)) {
    return PlanInsert(*insert);
  }
  if (const auto* remove = std::get_if<DeleteStatement>(&statement.node)) {
    return PlanDelete(*remove, parameters);
  }
  if (const auto* update = std::get_if<UpdateStatement>(&statement.node)) {
    return PlanUpdate(*update, parameters);
  }
  return MakeError(ErrorCode::kUnsupportedSyntax,
                   std::string(statement.KindName()) +
                       " is handled by the engine directly and has no plan");
}

Result<PlanNodePtr> Planner::PlanSelect(
    const SelectStatement& statement, std::span<const Value> parameters) const {
  auto schema = catalog_->GetTable(statement.table);
  if (!schema.has_value()) {
    return MakeError(schema.error());
  }

  auto path = ChooseAccessPath(*schema, statement.where.get(), parameters);
  if (!path.has_value()) {
    return MakeError(path.error());
  }
  PlanNodePtr root = AddFilter(std::move(path->scan), path->residual);

  // SPEC 15: the vector scan goes on top of the filtered candidate set, never
  // underneath it. Everything below this point in the tree is already the
  // relational half of the query.
  const auto vector_order = AsVectorOrder(statement, *schema);
  const bool top_k = vector_order.has_value() && statement.limit.has_value();
  if (top_k) {
    // The offset is skipped after ranking, so the search has to keep enough
    // rows to skip: k covers both.
    const std::int64_t offset = statement.offset.value_or(0);
    const std::int64_t k = *statement.limit + std::max<std::int64_t>(offset, 0);
    root = MakePlan(
        VectorScanPlan{vector_order->column, vector_order->column_index,
                       vector_order->query,
                       static_cast<std::size_t>(std::max<std::int64_t>(k, 0))},
        std::move(root));
  } else if (!statement.order_by.empty()) {
    // Without a LIMIT there is no K, so a distance order is an ordinary sort
    // over every row's distance.
    std::vector<PlanSortKey> keys;
    keys.reserve(statement.order_by.size());
    for (const OrderByItem& item : statement.order_by) {
      keys.push_back(PlanSortKey{item.expression.get(), item.descending});
    }
    root = MakePlan(SortPlan{std::move(keys)}, std::move(root));
  }

  if (statement.limit.has_value() || statement.offset.has_value()) {
    root =
        MakePlan(LimitPlan{statement.limit, statement.offset}, std::move(root));
  }

  std::vector<PlanProjection> items;
  items.reserve(statement.columns.size());
  for (const SelectItem& item : statement.columns) {
    if (item.is_star) {
      items.push_back(PlanProjection{nullptr, "*"});
      continue;
    }
    std::string name = item.alias;
    if (name.empty()) {
      if (const auto* reference =
              std::get_if<ColumnRefExpr>(&item.expression->node)) {
        name = reference->column;
      } else {
        name = item.expression->ToString();
      }
    }
    items.push_back(PlanProjection{item.expression.get(), std::move(name)});
  }
  return MakePlan(ProjectionPlan{std::move(items)}, std::move(root));
}

Result<PlanNodePtr> Planner::PlanInsert(
    const InsertStatement& statement) const {
  auto schema = catalog_->GetTable(statement.table);
  if (!schema.has_value()) {
    return MakeError(schema.error());
  }

  InsertPlan plan;
  plan.table = statement.table;
  if (statement.columns.empty()) {
    plan.targets.resize(schema->columns.size());
    for (std::size_t i = 0; i < plan.targets.size(); ++i) {
      plan.targets[i] = static_cast<std::uint16_t>(i);
    }
  } else {
    plan.targets.reserve(statement.columns.size());
    for (const std::string& name : statement.columns) {
      const auto index = schema->ColumnIndex(name);
      if (!index.has_value()) {
        return MakeError(
            ErrorCode::kColumnNotFound,
            "table " + schema->name + " has no column '" + name + "'");
      }
      plan.targets.push_back(*index);
    }
  }

  plan.rows.reserve(statement.rows.size());
  for (const auto& tuple : statement.rows) {
    if (tuple.size() != plan.targets.size()) {
      return MakeError(ErrorCode::kConstraintViolation,
                       "INSERT supplies " + std::to_string(tuple.size()) +
                           " values for " +
                           std::to_string(plan.targets.size()) + " columns");
    }
    std::vector<const Expression*> row;
    row.reserve(tuple.size());
    for (const auto& value : tuple) {
      row.push_back(value.get());
    }
    plan.rows.push_back(std::move(row));
  }
  return MakePlan(std::move(plan));
}

Result<PlanNodePtr> Planner::PlanDelete(
    const DeleteStatement& statement, std::span<const Value> parameters) const {
  auto schema = catalog_->GetTable(statement.table);
  if (!schema.has_value()) {
    return MakeError(schema.error());
  }
  auto path = ChooseAccessPath(*schema, statement.where.get(), parameters);
  if (!path.has_value()) {
    return MakeError(path.error());
  }
  return MakePlan(DeletePlan{statement.table},
                  AddFilter(std::move(path->scan), path->residual));
}

Result<PlanNodePtr> Planner::PlanUpdate(
    const UpdateStatement& statement, std::span<const Value> parameters) const {
  auto schema = catalog_->GetTable(statement.table);
  if (!schema.has_value()) {
    return MakeError(schema.error());
  }

  UpdatePlan plan;
  plan.table = statement.table;
  plan.assignments.reserve(statement.assignments.size());
  for (const Assignment& assignment : statement.assignments) {
    const auto index = schema->ColumnIndex(assignment.column);
    if (!index.has_value()) {
      return MakeError(ErrorCode::kColumnNotFound, "table " + schema->name +
                                                       " has no column '" +
                                                       assignment.column + "'");
    }
    plan.assignments.push_back(
        PlanAssignment{*index, assignment.column, assignment.value.get()});
  }

  auto path = ChooseAccessPath(*schema, statement.where.get(), parameters);
  if (!path.has_value()) {
    return MakeError(path.error());
  }
  return MakePlan(std::move(plan),
                  AddFilter(std::move(path->scan), path->residual));
}

}  // namespace vectorlite
