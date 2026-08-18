#include "execution/operators.hpp"

#include <algorithm>
#include <utility>

#include "common/encoding.hpp"

namespace vectorlite {
namespace {

[[nodiscard]] std::vector<std::byte> CopyBytes(std::span<const std::byte> src) {
  return {src.begin(), src.end()};
}

// True when `key` starts with `prefix`, which is how a non-unique index's
// equality scan knows where to stop: its keys carry a trailing primary key, so
// they are longer than the probe that produced them.
[[nodiscard]] bool StartsWith(std::span<const std::byte> key,
                              std::span<const std::byte> prefix) {
  return key.size() >= prefix.size() &&
         CompareKeys(key.first(prefix.size()), prefix) == 0;
}

}  // namespace

std::vector<ColumnBinding> RowsAffectedBinding() {
  return {ColumnBinding{"", "rows_affected"}};
}

// --- SeqScan ----------------------------------------------------------------

SeqScan::SeqScan(Table table)
    : table_(std::move(table)), bindings_(BindingsFor(table_.schema())) {}

Status SeqScan::Open() {
  BTree tree = table_.tree();
  auto cursor = tree.SeekFirst();
  if (!cursor.has_value()) {
    status_ = MakeError(cursor.error());
    return status_;
  }
  cursor_ = std::move(*cursor);
  return Ok();
}

bool SeqScan::Next(Row& row) {
  if (!cursor_.has_value() || !cursor_->valid()) {
    return false;
  }
  auto decoded = DecodeRecord(cursor_->value());
  if (!decoded.has_value()) {
    return Fail(decoded.error());
  }
  row = std::move(*decoded);
  current_key_ = CopyBytes(cursor_->key());

  if (auto status = cursor_->Next(); !status.has_value()) {
    // The row just produced is still valid, but the scan cannot continue; the
    // failure surfaces on the following call.
    status_ = status;
  }
  return true;
}

std::string SeqScan::Describe() const {
  return "SeqScan(" + table_.schema().name + ")";
}

// --- IndexScan ---------------------------------------------------------------

IndexScan::IndexScan(Table table, IndexSchema index, Bounds bounds)
    : table_(std::move(table)),
      index_(std::move(index)),
      bounds_(std::move(bounds)),
      bindings_(BindingsFor(table_.schema())) {}

Status IndexScan::Open() {
  BTree index_tree(table_.pager(), index_.root);
  auto cursor = bounds_.lower.has_value()
                    ? index_tree.Seek(bounds_.lower->bytes())
                    : index_tree.SeekFirst();
  if (!cursor.has_value()) {
    status_ = MakeError(cursor.error());
    return status_;
  }
  cursor_ = std::move(*cursor);
  return Ok();
}

bool IndexScan::Next(Row& row) {
  while (cursor_.has_value() && cursor_->valid()) {
    const std::span<const std::byte> index_key = cursor_->key();

    if (bounds_.prefix.has_value() &&
        !StartsWith(index_key, bounds_.prefix->bytes())) {
      return false;
    }
    if (bounds_.upper.has_value() &&
        CompareKeys(index_key, bounds_.upper->bytes()) ==
            std::strong_ordering::greater) {
      return false;
    }

    // An index entry's value is the row's primary key (RFC 0002), so producing
    // a row is a second descent into the table's own tree.
    const std::vector<std::byte> primary_key = CopyBytes(cursor_->value());
    if (auto status = cursor_->Next(); !status.has_value()) {
      return Fail(status.error());
    }

    auto stored = table_.GetRow(primary_key);
    if (!stored.has_value()) {
      return Fail(stored.error());
    }
    if (!stored->has_value()) {
      // The index named a row the table does not have.
      return Fail(Error(ErrorCode::kInvariantViolation,
                        "index " + index_.name +
                            " points at a row that is not in " +
                            table_.schema().name));
    }
    row = std::move(**stored);
    current_key_ = primary_key;
    return true;
  }
  return false;
}

std::string IndexScan::Describe() const {
  std::string description =
      "IndexScan(" + table_.schema().name + " using " + index_.name;
  if (bounds_.prefix.has_value()) {
    description += ", prefix=" + bounds_.prefix->ToDebugString();
  } else {
    if (bounds_.lower.has_value()) {
      description += ", >=" + bounds_.lower->ToDebugString();
    }
    if (bounds_.upper.has_value()) {
      description += ", <=" + bounds_.upper->ToDebugString();
    }
  }
  return description + ")";
}

// --- PrimaryKeyScan ----------------------------------------------------------

PrimaryKeyScan::PrimaryKeyScan(Table table, std::optional<Key> lower,
                               std::optional<Key> upper)
    : table_(std::move(table)),
      lower_(std::move(lower)),
      upper_(std::move(upper)),
      bindings_(BindingsFor(table_.schema())) {}

Status PrimaryKeyScan::Open() {
  BTree tree = table_.tree();
  auto cursor =
      lower_.has_value() ? tree.Seek(lower_->bytes()) : tree.SeekFirst();
  if (!cursor.has_value()) {
    status_ = MakeError(cursor.error());
    return status_;
  }
  cursor_ = std::move(*cursor);
  return Ok();
}

bool PrimaryKeyScan::Next(Row& row) {
  if (!cursor_.has_value() || !cursor_->valid()) {
    return false;
  }
  const std::span<const std::byte> key = cursor_->key();
  if (upper_.has_value() &&
      CompareKeys(key, upper_->bytes()) == std::strong_ordering::greater) {
    return false;
  }

  auto decoded = DecodeRecord(cursor_->value());
  if (!decoded.has_value()) {
    return Fail(decoded.error());
  }
  row = std::move(*decoded);
  current_key_ = CopyBytes(key);

  if (auto status = cursor_->Next(); !status.has_value()) {
    status_ = status;
  }
  return true;
}

std::string PrimaryKeyScan::Describe() const {
  std::string description = "PrimaryKeyScan(" + table_.schema().name;
  if (lower_.has_value()) {
    description += ", >=" + lower_->ToDebugString();
  }
  if (upper_.has_value()) {
    description += ", <=" + upper_->ToDebugString();
  }
  return description + ")";
}

// --- Filter ------------------------------------------------------------------

Filter::Filter(OperatorPtr child, const Expression* predicate,
               std::span<const Value> parameters)
    : child_(std::move(child)),
      predicate_(predicate),
      parameters_(parameters) {}

Status Filter::Open() { return child_->Open(); }

bool Filter::Next(Row& row) {
  while (child_->Next(row)) {
    const EvalContext context{row, child_->bindings(), parameters_};
    auto value = EvaluateExpression(*predicate_, context);
    if (!value.has_value()) {
      return Fail(value.error());
    }
    if (IsTrue(*value)) {
      return true;
    }
  }
  if (!child_->status().has_value()) {
    status_ = child_->status();
  }
  return false;
}

std::string Filter::Describe() const {
  return "Filter(" + predicate_->ToString() + ")";
}

// --- Projection --------------------------------------------------------------

Projection::Projection(OperatorPtr child, std::vector<Item> items,
                       std::span<const Value> parameters)
    : child_(std::move(child)),
      items_(std::move(items)),
      parameters_(parameters) {
  for (const Item& item : items_) {
    if (item.expression == nullptr) {
      // `*` expands to whatever the child produces.
      for (const ColumnBinding& binding : child_->bindings()) {
        bindings_.push_back(binding);
      }
    } else {
      bindings_.push_back(ColumnBinding{"", item.name});
    }
  }
}

Status Projection::Open() { return child_->Open(); }

bool Projection::Next(Row& row) {
  Row input;
  if (!child_->Next(input)) {
    if (!child_->status().has_value()) {
      status_ = child_->status();
    }
    return false;
  }

  Row output;
  output.reserve(bindings_.size());
  const EvalContext context{input, child_->bindings(), parameters_};
  for (const Item& item : items_) {
    if (item.expression == nullptr) {
      for (const Value& value : input) {
        output.push_back(value);
      }
      continue;
    }
    auto value = EvaluateExpression(*item.expression, context);
    if (!value.has_value()) {
      return Fail(value.error());
    }
    output.push_back(std::move(*value));
  }
  row = std::move(output);
  return true;
}

std::string Projection::Describe() const {
  std::string description = "Projection(";
  for (std::size_t i = 0; i < items_.size(); ++i) {
    if (i > 0) {
      description += ", ";
    }
    description += items_[i].expression == nullptr
                       ? std::string("*")
                       : items_[i].expression->ToString();
  }
  return description + ")";
}

// --- Sort --------------------------------------------------------------------

Sort::Sort(OperatorPtr child, std::vector<SortKey> keys,
           std::span<const Value> parameters)
    : child_(std::move(child)),
      keys_(std::move(keys)),
      parameters_(parameters) {}

Status Sort::Open() {
  if (auto status = child_->Open(); !status.has_value()) {
    status_ = status;
    return status;
  }

  // Sort keys are computed once per row here rather than inside the comparator:
  // a comparison-sort calls its comparator O(n log n) times, so evaluating an
  // expression there would evaluate it log n times per row.
  std::vector<std::vector<Value>> sort_values;
  Row row;
  while (child_->Next(row)) {
    const EvalContext context{row, child_->bindings(), parameters_};
    std::vector<Value> values;
    values.reserve(keys_.size());
    for (const SortKey& key : keys_) {
      auto value = EvaluateExpression(*key.expression, context);
      if (!value.has_value()) {
        status_ = MakeError(value.error());
        return status_;
      }
      values.push_back(std::move(*value));
    }
    sort_values.push_back(std::move(values));
    row_keys_.push_back(CopyBytes(child_->current_key()));
    rows_.push_back(std::move(row));
  }
  if (!child_->status().has_value()) {
    status_ = child_->status();
    return status_;
  }

  std::vector<std::size_t> order(rows_.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  // Stable, and the index tie-break makes the order total, so a sort on a
  // column with duplicates is deterministic across runs.
  std::ranges::stable_sort(
      order, [this, &sort_values](std::size_t lhs, std::size_t rhs) {
        for (std::size_t k = 0; k < keys_.size(); ++k) {
          const auto ordering =
              CompareValues(sort_values[lhs][k], sort_values[rhs][k]);
          if (ordering == std::strong_ordering::equal) {
            continue;
          }
          const bool less = ordering == std::strong_ordering::less;
          return keys_[k].descending ? !less : less;
        }
        return lhs < rhs;
      });

  std::vector<Row> sorted_rows;
  std::vector<std::vector<std::byte>> sorted_keys;
  sorted_rows.reserve(rows_.size());
  sorted_keys.reserve(row_keys_.size());
  for (const std::size_t index : order) {
    sorted_rows.push_back(std::move(rows_[index]));
    sorted_keys.push_back(std::move(row_keys_[index]));
  }
  rows_ = std::move(sorted_rows);
  row_keys_ = std::move(sorted_keys);
  return Ok();
}

bool Sort::Next(Row& row) {
  if (position_ >= rows_.size()) {
    return false;
  }
  row = std::move(rows_[position_]);
  ++position_;
  return true;
}

std::span<const std::byte> Sort::current_key() const {
  // position_ has already advanced past the row just returned.
  if (position_ == 0 || position_ > row_keys_.size()) {
    return {};
  }
  return row_keys_[position_ - 1];
}

std::string Sort::Describe() const {
  std::string description = "Sort(";
  for (std::size_t i = 0; i < keys_.size(); ++i) {
    if (i > 0) {
      description += ", ";
    }
    description += keys_[i].expression->ToString();
    description += keys_[i].descending ? " DESC" : " ASC";
  }
  return description + ")";
}

// --- Limit -------------------------------------------------------------------

Limit::Limit(OperatorPtr child, std::optional<std::int64_t> limit,
             std::optional<std::int64_t> offset)
    : child_(std::move(child)), limit_(limit), offset_(offset) {}

Status Limit::Open() { return child_->Open(); }

bool Limit::Next(Row& row) {
  if (!skipped_) {
    skipped_ = true;
    for (std::int64_t i = 0; i < offset_.value_or(0); ++i) {
      if (!child_->Next(row)) {
        if (!child_->status().has_value()) {
          status_ = child_->status();
        }
        return false;
      }
    }
  }
  if (limit_.has_value() && produced_ >= *limit_) {
    return false;
  }
  if (!child_->Next(row)) {
    if (!child_->status().has_value()) {
      status_ = child_->status();
    }
    return false;
  }
  ++produced_;
  return true;
}

std::string Limit::Describe() const {
  std::string description = "Limit(";
  description += limit_.has_value() ? std::to_string(*limit_) : "none";
  if (offset_.has_value()) {
    description += ", offset=" + std::to_string(*offset_);
  }
  return description + ")";
}

// --- Insert ------------------------------------------------------------------

Insert::Insert(Table table, std::vector<Row> rows)
    : table_(std::move(table)),
      rows_(std::move(rows)),
      bindings_(RowsAffectedBinding()) {}

Status Insert::Open() { return Ok(); }

bool Insert::Next(Row& row) {
  if (done_) {
    return false;
  }
  done_ = true;

  // Rowid tables need a fresh id per row, and each insert moves the maximum,
  // so the id is taken once and advanced locally rather than re-derived.
  std::int64_t next_rowid = 0;
  const bool needs_rowid = !table_.schema().primary_key_index().has_value();
  if (needs_rowid) {
    auto rowid = table_.NextRowId();
    if (!rowid.has_value()) {
      return Fail(rowid.error());
    }
    next_rowid = *rowid;
  }

  std::int64_t inserted = 0;
  for (const Row& to_insert : rows_) {
    const std::optional<std::int64_t> rowid =
        needs_rowid ? std::optional<std::int64_t>(next_rowid++) : std::nullopt;
    if (auto status = table_.InsertRow(to_insert, rowid); !status.has_value()) {
      return Fail(status.error());
    }
    ++inserted;
  }
  row = Row{Value::Integer(inserted)};
  return true;
}

std::string Insert::Describe() const {
  return "Insert(" + table_.schema().name + ", " +
         std::to_string(rows_.size()) + " rows)";
}

// --- Delete ------------------------------------------------------------------

Delete::Delete(Table table, OperatorPtr child)
    : table_(std::move(table)),
      child_(std::move(child)),
      bindings_(RowsAffectedBinding()) {}

Status Delete::Open() { return child_->Open(); }

bool Delete::Next(Row& row) {
  if (done_) {
    return false;
  }
  done_ = true;

  // The child's cursor pins the leaf it is reading, and deleting from under it
  // would invalidate that cursor, so every key is collected before any row is
  // removed (RFC 0004).
  std::vector<std::vector<std::byte>> keys;
  Row scanned;
  while (child_->Next(scanned)) {
    keys.push_back(CopyBytes(child_->current_key()));
  }
  if (!child_->status().has_value()) {
    status_ = child_->status();
    return false;
  }

  for (const auto& key : keys) {
    if (auto status = table_.DeleteRow(key); !status.has_value()) {
      return Fail(status.error());
    }
  }
  row = Row{Value::Integer(static_cast<std::int64_t>(keys.size()))};
  return true;
}

std::string Delete::Describe() const {
  return "Delete(" + table_.schema().name + ")";
}

// --- Update ------------------------------------------------------------------

Update::Update(Table table, OperatorPtr child, std::vector<Assign> assignments,
               std::span<const Value> parameters)
    : table_(std::move(table)),
      child_(std::move(child)),
      assignments_(std::move(assignments)),
      parameters_(parameters),
      bindings_(RowsAffectedBinding()) {}

Status Update::Open() { return child_->Open(); }

bool Update::Next(Row& row) {
  if (done_) {
    return false;
  }
  done_ = true;

  // Collected before any write, for the same reason as Delete — and here also
  // because an update that moves a row forward in key order would otherwise be
  // met again by the same scan (the Halloween problem, RFC 0004).
  std::vector<std::pair<std::vector<std::byte>, Row>> targets;
  Row scanned;
  while (child_->Next(scanned)) {
    targets.emplace_back(CopyBytes(child_->current_key()), scanned);
  }
  if (!child_->status().has_value()) {
    status_ = child_->status();
    return false;
  }

  const std::span<const ColumnBinding> bindings = child_->bindings();
  std::int64_t updated = 0;
  for (auto& [key, original] : targets) {
    Row updated_row = original;
    // Assignments read the row's *original* values, so `SET a = b, b = a`
    // swaps rather than assigning a twice.
    const EvalContext context{original, bindings, parameters_};
    for (const Assign& assignment : assignments_) {
      auto value = EvaluateExpression(*assignment.value, context);
      if (!value.has_value()) {
        return Fail(value.error());
      }
      if (assignment.column >= updated_row.size()) {
        return Fail(Error(ErrorCode::kColumnNotFound,
                          "assignment names a column outside the row"));
      }
      updated_row[assignment.column] = std::move(*value);
    }
    if (auto status = table_.UpdateRow(key, updated_row); !status.has_value()) {
      return Fail(status.error());
    }
    ++updated;
  }
  row = Row{Value::Integer(updated)};
  return true;
}

std::string Update::Describe() const {
  return "Update(" + table_.schema().name + ", " +
         std::to_string(assignments_.size()) + " assignments)";
}

// --- VectorScan --------------------------------------------------------------

VectorScan::VectorScan(OperatorPtr child, std::uint16_t vector_column,
                       std::vector<float> query, std::size_t k,
                       std::optional<std::string> distance_column)
    : child_(std::move(child)),
      vector_column_(vector_column),
      query_(std::move(query)),
      k_(k),
      emits_distance_(distance_column.has_value()) {
  for (const ColumnBinding& binding : child_->bindings()) {
    bindings_.push_back(binding);
  }
  if (distance_column.has_value()) {
    bindings_.push_back(ColumnBinding{"", std::move(*distance_column)});
  }
}

Status VectorScan::Open() {
  if (auto status = child_->Open(); !status.has_value()) {
    status_ = status;
    return status;
  }

  // Top-K is blocking: the nearest neighbour may be the last row scanned, so
  // nothing can be emitted until the child is exhausted.
  ExactVectorSearch search(query_, k_);
  std::vector<Row> scanned;
  std::vector<std::vector<std::byte>> scanned_keys;
  // Keyed by the row's own index in the scan, since two rows may share a
  // primary key only if the tree is corrupt but may certainly share a distance.
  std::vector<std::byte> position_key(sizeof(std::uint64_t));

  Row row;
  while (child_->Next(row)) {
    if (vector_column_ >= row.size()) {
      status_ = MakeError(ErrorCode::kColumnNotFound,
                          "vector column is outside the row");
      return status_;
    }
    const Value& value = row[vector_column_];
    scanned_keys.push_back(CopyBytes(child_->current_key()));

    // A NULL embedding has no direction and cannot be near anything, so it is
    // skipped rather than scored as maximally distant — returning it would use
    // up one of the K slots a real neighbour should have.
    if (value.type() == ValueType::kVector) {
      StoreU64LE(position_key, 0, static_cast<std::uint64_t>(scanned.size()));
      search.Consider(position_key, value.vector());
    }
    scanned.push_back(std::move(row));
    row = Row{};
  }
  if (!child_->status().has_value()) {
    status_ = child_->status();
    return status_;
  }
  considered_ = search.considered();

  for (const ScoredRow& scored : search.Take()) {
    const std::size_t index =
        static_cast<std::size_t>(LoadU64LE(scored.key, 0));
    Row output = std::move(scanned[index]);
    if (emits_distance_) {
      output.push_back(Value::Real(static_cast<double>(scored.distance)));
    }
    rows_.push_back(std::move(output));
    row_keys_.push_back(std::move(scanned_keys[index]));
  }
  return Ok();
}

bool VectorScan::Next(Row& row) {
  if (position_ >= rows_.size()) {
    return false;
  }
  row = std::move(rows_[position_]);
  ++position_;
  return true;
}

std::span<const std::byte> VectorScan::current_key() const {
  if (position_ == 0 || position_ > row_keys_.size()) {
    return {};
  }
  return row_keys_[position_ - 1];
}

std::string VectorScan::Describe() const {
  return "VectorScan(column=" + std::to_string(vector_column_) +
         ", dim=" + std::to_string(query_.size()) +
         ", k=" + std::to_string(k_) + ")";
}

}  // namespace vectorlite
