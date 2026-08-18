#include "execution/execution_engine.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "common/value.hpp"
#include "execution/expression.hpp"
#include "execution/table.hpp"
#include "planner/plan.hpp"
#include "planner/planner.hpp"
#include "storage/key.hpp"

namespace vectorlite {

std::int64_t ResultSet::rows_affected() const noexcept {
  if (column_names.size() != 1 || column_names.front() != "rows_affected" ||
      rows.size() != 1 || rows.front().size() != 1 ||
      rows.front().front().type() != ValueType::kInteger) {
    return 0;
  }
  return rows.front().front().integer();
}

std::string ResultSet::ToString() const {
  std::string text;
  for (std::size_t i = 0; i < column_names.size(); ++i) {
    if (i > 0) {
      text += " | ";
    }
    text += column_names[i];
  }
  text += "\n";
  for (const Row& row : rows) {
    for (std::size_t i = 0; i < row.size(); ++i) {
      if (i > 0) {
        text += " | ";
      }
      text += row[i].ToString();
    }
    text += "\n";
  }
  return text;
}

Result<ResultSet> ExecutionEngine::Drain(Operator& root) {
  if (auto status = root.Open(); !status.has_value()) {
    return MakeError(status.error());
  }

  ResultSet result;
  for (const ColumnBinding& binding : root.bindings()) {
    result.column_names.push_back(binding.column);
  }

  Row row;
  while (root.Next(row)) {
    result.rows.push_back(std::move(row));
    row = Row{};
  }
  // False means "no more rows" for either reason, so the status decides which
  // it was (RFC 0004). This is the single point where an operator failure
  // becomes a Result<T>.
  if (!root.status().has_value()) {
    return MakeError(root.status().error());
  }
  return result;
}

Result<ResultSet> ExecutionEngine::Execute(const Statement& statement,
                                           std::span<const Value> parameters) {
  if (const auto* create = std::get_if<CreateTableStatement>(&statement.node)) {
    return ExecuteCreateTable(*create);
  }
  if (const auto* create = std::get_if<CreateIndexStatement>(&statement.node)) {
    return ExecuteCreateIndex(*create);
  }
  if (const auto* explain = std::get_if<ExplainStatement>(&statement.node)) {
    auto text = ExplainStatementText(*explain->statement, parameters);
    if (!text.has_value()) {
      return MakeError(text.error());
    }
    ResultSet result;
    result.column_names = {"plan"};
    result.rows.push_back(Row{Value::Text(std::move(*text))});
    return result;
  }
  if (std::holds_alternative<TransactionStatement>(statement.node)) {
    // Transaction control is the transaction manager's business (M7). The
    // engine reports it as executed so the statement is not silently dropped;
    // Database routes these before they reach here once the WAL exists.
    return MakeError(ErrorCode::kUnsupportedSyntax,
                     "transaction control is handled by the database, not the "
                     "execution engine");
  }

  auto plan = Planner(*catalog_, pager_).Plan(statement, parameters);
  if (!plan.has_value()) {
    return MakeError(plan.error());
  }
  auto root = BuildOperator(**plan, parameters);
  if (!root.has_value()) {
    return MakeError(root.error());
  }
  return Drain(**root);
}

Result<std::string> ExecutionEngine::ExplainStatementText(
    const Statement& statement, std::span<const Value> parameters) {
  if (std::holds_alternative<CreateTableStatement>(statement.node) ||
      std::holds_alternative<CreateIndexStatement>(statement.node) ||
      std::holds_alternative<TransactionStatement>(statement.node)) {
    return std::string(statement.KindName());
  }

  // Rendered from the plan, not from operators: EXPLAIN must not open a table
  // or allocate a cursor, and the plan is the thing the planner decided.
  auto plan = Planner(*catalog_, pager_).Plan(statement, parameters);
  if (!plan.has_value()) {
    return MakeError(plan.error());
  }
  return (*plan)->ToString();
}

// --- DDL ---------------------------------------------------------------------

Result<ResultSet> ExecutionEngine::ExecuteCreateTable(
    const CreateTableStatement& statement) {
  auto exists = catalog_->TableExists(statement.table);
  if (!exists.has_value()) {
    return MakeError(exists.error());
  }
  if (*exists) {
    if (statement.if_not_exists) {
      ResultSet result;
      result.column_names = {"rows_affected"};
      result.rows.push_back(Row{Value::Integer(0)});
      return result;
    }
    return MakeError(ErrorCode::kTableAlreadyExists,
                     "table " + statement.table + " already exists");
  }

  TableSchema schema;
  schema.name = statement.table;
  schema.columns.reserve(statement.columns.size());
  for (const ColumnDefinition& definition : statement.columns) {
    // A key column has to have an order-preserving encoding, and SPEC 7 gives
    // v1 integers and text only. Rejecting it here beats failing at the first
    // insert into a table that could never accept one.
    if (definition.primary_key && definition.type.type != ValueType::kInteger &&
        definition.type.type != ValueType::kText) {
      return MakeError(ErrorCode::kUnsupportedSyntax,
                       "a PRIMARY KEY column must be INTEGER or TEXT, not " +
                           definition.type.ToString());
    }
    ColumnSchema column;
    column.name = definition.name;
    column.type = definition.type;
    column.nullable = !definition.not_null;
    column.primary_key = definition.primary_key;
    schema.columns.push_back(std::move(column));
  }

  if (auto status = catalog_->CreateTable(schema); !status.has_value()) {
    return MakeError(status.error());
  }

  ResultSet result;
  result.column_names = {"rows_affected"};
  result.rows.push_back(Row{Value::Integer(0)});
  return result;
}

Result<ResultSet> ExecutionEngine::ExecuteCreateIndex(
    const CreateIndexStatement& statement) {
  auto existing = catalog_->GetIndex(statement.index);
  if (existing.has_value()) {
    if (statement.if_not_exists) {
      ResultSet result;
      result.column_names = {"rows_affected"};
      result.rows.push_back(Row{Value::Integer(0)});
      return result;
    }
    return MakeError(ErrorCode::kTableAlreadyExists,
                     "index " + statement.index + " already exists");
  }
  if (existing.error().code() != ErrorCode::kIndexNotFound) {
    return MakeError(existing.error());
  }

  IndexSchema schema;
  schema.name = statement.index;
  schema.table = statement.table;
  schema.columns = statement.columns;
  schema.unique = statement.unique;
  if (auto status = catalog_->CreateIndex(schema); !status.has_value()) {
    return MakeError(status.error());
  }

  // An index on a table that already holds rows has to be populated, or it
  // would silently answer queries with a subset of the data.
  auto table = Table::Open(*pager_, *catalog_, statement.table);
  if (!table.has_value()) {
    return MakeError(table.error());
  }
  if (auto status = table->BackfillIndex(schema); !status.has_value()) {
    return MakeError(status.error());
  }

  ResultSet result;
  result.column_names = {"rows_affected"};
  result.rows.push_back(Row{Value::Integer(0)});
  return result;
}

// --- Plan → operators --------------------------------------------------------

namespace {

// Encodes one column value as a key component. SPEC 7 gives the key encoding
// integers and text only, so a plan that bounds a scan by anything else names
// a path that cannot be positioned.
Result<Key> KeyFromValue(const Value& value) {
  switch (value.type()) {
    case ValueType::kInteger:
      return Key::FromInteger(value.integer());
    case ValueType::kText:
      return Key::FromText(value.text());
    default:
      return MakeError(ErrorCode::kTypeMismatch,
                       "a key bound cannot be a " +
                           std::string(ValueTypeName(value.type())));
  }
}

Status AppendToKey(KeyBuilder& builder, const Value& value) {
  switch (value.type()) {
    case ValueType::kInteger:
      builder.AddInteger(value.integer());
      return Ok();
    case ValueType::kText:
      builder.AddText(value.text());
      return Ok();
    default:
      return MakeError(ErrorCode::kTypeMismatch,
                       "a key bound cannot be a " +
                           std::string(ValueTypeName(value.type())));
  }
}

// Turns a plan's ScanRange over an index into the byte bounds IndexScan walks.
//
// The equality values become a prefix rather than an exact key: a non-unique
// index appends the row's primary key to every entry (RFC 0004), so entries
// matching an equality are a contiguous run sharing that prefix rather than a
// single key. The prefix is also the seek target, since it sorts at or before
// every entry in the run.
Result<IndexScan::Bounds> BoundsForRange(const ScanRange& range) {
  IndexScan::Bounds bounds;

  KeyBuilder prefix;
  for (const Value& value : range.equality) {
    if (auto status = AppendToKey(prefix, value); !status.has_value()) {
      return MakeError(status.error());
    }
  }
  const Key prefix_key = prefix.Build();
  if (!range.equality.empty()) {
    bounds.prefix = prefix_key;
    bounds.lower = prefix_key;
  }

  if (range.lower.has_value()) {
    KeyBuilder builder = prefix;
    if (auto status = AppendToKey(builder, *range.lower); !status.has_value()) {
      return MakeError(status.error());
    }
    bounds.lower = std::move(builder).Build();
  }
  if (range.upper.has_value()) {
    KeyBuilder builder = prefix;
    if (auto status = AppendToKey(builder, *range.upper); !status.has_value()) {
      return MakeError(status.error());
    }
    bounds.upper = std::move(builder).Build();
  }
  return bounds;
}

}  // namespace

Result<OperatorPtr> ExecutionEngine::BuildOperator(
    const PlanNode& plan, std::span<const Value> parameters) {
  // Scans open their own table; everything above them inherits its bindings
  // from the child it was built on.
  if (const auto* scan = std::get_if<SeqScanPlan>(&plan.node)) {
    auto table = Table::Open(*pager_, *catalog_, scan->table);
    if (!table.has_value()) {
      return MakeError(table.error());
    }
    return OperatorPtr(std::make_unique<SeqScan>(*table));
  }

  if (const auto* scan = std::get_if<PrimaryKeyScanPlan>(&plan.node)) {
    auto table = Table::Open(*pager_, *catalog_, scan->table);
    if (!table.has_value()) {
      return MakeError(table.error());
    }
    std::optional<Key> lower;
    std::optional<Key> upper;
    // A primary key is a single column, so an equality pins the whole key and
    // the scan visits exactly one entry.
    if (!scan->range.equality.empty()) {
      auto key = KeyFromValue(scan->range.equality.front());
      if (!key.has_value()) {
        return MakeError(key.error());
      }
      lower = *key;
      upper = *key;
    }
    if (scan->range.lower.has_value()) {
      auto key = KeyFromValue(*scan->range.lower);
      if (!key.has_value()) {
        return MakeError(key.error());
      }
      lower = std::move(*key);
    }
    if (scan->range.upper.has_value()) {
      auto key = KeyFromValue(*scan->range.upper);
      if (!key.has_value()) {
        return MakeError(key.error());
      }
      upper = std::move(*key);
    }
    return OperatorPtr(std::make_unique<PrimaryKeyScan>(
        *table, std::move(lower), std::move(upper)));
  }

  if (const auto* scan = std::get_if<IndexScanPlan>(&plan.node)) {
    auto table = Table::Open(*pager_, *catalog_, scan->table);
    if (!table.has_value()) {
      return MakeError(table.error());
    }
    auto index = catalog_->GetIndex(scan->index);
    if (!index.has_value()) {
      return MakeError(index.error());
    }
    auto bounds = BoundsForRange(scan->range);
    if (!bounds.has_value()) {
      return MakeError(bounds.error());
    }
    return OperatorPtr(
        std::make_unique<IndexScan>(*table, *index, std::move(*bounds)));
  }

  if (const auto* insert = std::get_if<InsertPlan>(&plan.node)) {
    return BuildInsert(*insert, parameters);
  }

  // Everything below here has exactly one child.
  if (plan.children.size() != 1) {
    return MakeError(ErrorCode::kInvariantViolation,
                     std::string(plan.KindName()) +
                         " expects one input but the plan gives it " +
                         std::to_string(plan.children.size()));
  }
  auto child = BuildOperator(*plan.children.front(), parameters);
  if (!child.has_value()) {
    return MakeError(child.error());
  }
  const std::span<const ColumnBinding> bindings = (*child)->bindings();

  if (const auto* filter = std::get_if<FilterPlan>(&plan.node)) {
    if (auto status = ResolveExpression(*filter->predicate, bindings);
        !status.has_value()) {
      return MakeError(status.error());
    }
    return OperatorPtr(std::make_unique<Filter>(std::move(*child),
                                                filter->predicate, parameters));
  }

  if (const auto* sort = std::get_if<SortPlan>(&plan.node)) {
    std::vector<Sort::SortKey> keys;
    keys.reserve(sort->keys.size());
    for (const PlanSortKey& key : sort->keys) {
      if (auto status = ResolveExpression(*key.expression, bindings);
          !status.has_value()) {
        return MakeError(status.error());
      }
      keys.push_back(Sort::SortKey{key.expression, key.descending});
    }
    return OperatorPtr(
        std::make_unique<Sort>(std::move(*child), std::move(keys), parameters));
  }

  if (const auto* limit = std::get_if<LimitPlan>(&plan.node)) {
    return OperatorPtr(std::make_unique<Limit>(std::move(*child), limit->limit,
                                               limit->offset));
  }

  if (const auto* vector = std::get_if<VectorScanPlan>(&plan.node)) {
    // The query vector is constant across the scan — it is the thing being
    // searched for — so it is evaluated once here rather than per candidate.
    const EvalContext context{{}, {}, parameters};
    auto query = EvaluateExpression(*vector->query, context);
    if (!query.has_value()) {
      return MakeError(query.error());
    }
    if (query->type() != ValueType::kVector) {
      return MakeError(ErrorCode::kTypeMismatch,
                       "the right-hand side of <=> must be a vector, not a " +
                           std::string(ValueTypeName(query->type())));
    }
    // No distance column: the plan's Projection describes the query's output,
    // and appending a column the user did not ask for would change what
    // `SELECT *` means.
    return OperatorPtr(
        std::make_unique<VectorScan>(std::move(*child), vector->column_index,
                                     query->vector(), vector->k, std::nullopt));
  }

  if (const auto* projection = std::get_if<ProjectionPlan>(&plan.node)) {
    std::vector<Projection::Item> items;
    items.reserve(projection->items.size());
    for (const PlanProjection& item : projection->items) {
      if (item.expression == nullptr) {
        items.push_back(Projection::Item{nullptr, item.name});
        continue;
      }
      if (auto status = ResolveExpression(*item.expression, bindings);
          !status.has_value()) {
        return MakeError(status.error());
      }
      items.push_back(Projection::Item{item.expression, item.name});
    }
    return OperatorPtr(std::make_unique<Projection>(
        std::move(*child), std::move(items), parameters));
  }

  if (const auto* remove = std::get_if<DeletePlan>(&plan.node)) {
    auto table = Table::Open(*pager_, *catalog_, remove->table);
    if (!table.has_value()) {
      return MakeError(table.error());
    }
    return OperatorPtr(std::make_unique<Delete>(*table, std::move(*child)));
  }

  if (const auto* update = std::get_if<UpdatePlan>(&plan.node)) {
    auto table = Table::Open(*pager_, *catalog_, update->table);
    if (!table.has_value()) {
      return MakeError(table.error());
    }
    std::vector<Update::Assign> assignments;
    assignments.reserve(update->assignments.size());
    for (const PlanAssignment& assignment : update->assignments) {
      if (auto status = ResolveExpression(*assignment.value, bindings);
          !status.has_value()) {
        return MakeError(status.error());
      }
      assignments.push_back(
          Update::Assign{assignment.column, assignment.value});
    }
    return OperatorPtr(std::make_unique<Update>(
        *table, std::move(*child), std::move(assignments), parameters));
  }

  return MakeError(ErrorCode::kUnsupportedSyntax,
                   std::string(plan.KindName()) + " has no operator");
}

Result<OperatorPtr> ExecutionEngine::BuildInsert(
    const InsertPlan& plan, std::span<const Value> parameters) {
  auto table = Table::Open(*pager_, *catalog_, plan.table);
  if (!table.has_value()) {
    return MakeError(table.error());
  }
  const TableSchema& schema = table->schema();

  // VALUES expressions are constant — they cannot reference columns, since
  // there is no row to reference them from — so they are evaluated here against
  // an empty binding set rather than inside the operator.
  std::vector<Row> rows;
  rows.reserve(plan.rows.size());
  for (const auto& tuple : plan.rows) {
    Row row(schema.columns.size(), Value::Null());
    for (std::size_t i = 0; i < tuple.size(); ++i) {
      const EvalContext context{{}, {}, parameters};
      auto value = EvaluateExpression(*tuple[i], context);
      if (!value.has_value()) {
        return MakeError(value.error());
      }
      row[plan.targets[i]] = std::move(*value);
    }
    rows.push_back(std::move(row));
  }
  return OperatorPtr(std::make_unique<Insert>(*table, std::move(rows)));
}

}  // namespace vectorlite
