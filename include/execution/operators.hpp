// include/execution/operators.hpp
//
// The Volcano iterator model (SPEC 5.4): every operator implements
// `virtual bool Next(Row& row) = 0;` and pulls from its children.
//
// `Next` returning false means "no more rows", for either of two reasons — the
// scan finished, or something failed. Which one is answered by status(), and
// the public entry point (ExecutionEngine::Execute) turns a failed status into
// the Result<T> that SPEC 17 requires. See RFC 0004 for why the interface is
// split this way rather than returning Result<Row>.
//
// current_key() carries the encoded primary key of the row just produced, so
// Delete and Update can identify the rows their child selected (RFC 0004).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "btree/btree.hpp"
#include "common/result.hpp"
#include "execution/expression.hpp"
#include "execution/table.hpp"
#include "storage/record.hpp"
#include "vector/vector_index.hpp"

namespace vectorlite {

class Operator {
 public:
  virtual ~Operator() = default;

  Operator() = default;
  Operator(const Operator&) = delete;
  Operator& operator=(const Operator&) = delete;
  Operator(Operator&&) = delete;
  Operator& operator=(Operator&&) = delete;

  // Prepares the operator to produce rows. Separated from construction so a
  // plan can be built without touching the disk, which is what lets EXPLAIN
  // describe a plan it never runs.
  [[nodiscard]] virtual Status Open() { return Ok(); }

  // SPEC 5.4's mandated signature. False means no more rows; check status() to
  // learn whether that was the end of the data or a failure.
  [[nodiscard]] virtual bool Next(Row& row) = 0;

  [[nodiscard]] virtual const Status& status() const noexcept {
    return status_;
  }

  // Encoded primary key of the row last returned by Next, or an empty span for
  // operators whose output does not correspond to a stored row.
  [[nodiscard]] virtual std::span<const std::byte> current_key() const {
    return {};
  }

  // The columns this operator produces, for binding the operator above it.
  [[nodiscard]] virtual std::span<const ColumnBinding> bindings() const = 0;

  // One line naming the operator and its parameters, for EXPLAIN.
  [[nodiscard]] virtual std::string Describe() const = 0;

 protected:
  // Records a failure and reports false, so a call site reads
  // `return Fail(...)`.
  bool Fail(Error error) {
    status_ = MakeError(std::move(error));
    return false;
  }

  Status status_ = Ok();
};

using OperatorPtr = std::unique_ptr<Operator>;

// Walks a table's B+Tree in primary-key order (SPEC 5.4 SeqScan).
class SeqScan : public Operator {
 public:
  explicit SeqScan(Table table);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override {
    return current_key_;
  }
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  Table table_;
  std::vector<ColumnBinding> bindings_;
  std::optional<Cursor> cursor_;
  std::vector<std::byte> current_key_;
};

// Walks a secondary index over a key range and fetches each matching row from
// the table (SPEC 5.4 IndexScan). Bounds are inclusive and either may be
// absent, which covers equality, one-sided ranges, and BETWEEN.
class IndexScan : public Operator {
 public:
  struct Bounds {
    std::optional<Key> lower;
    std::optional<Key> upper;
    // When set, the scan stops as soon as a key stops starting with this
    // prefix. Equality on a non-unique index needs it, because such keys carry
    // a trailing primary key that makes them longer than the probe.
    std::optional<Key> prefix;
  };

  IndexScan(Table table, IndexSchema index, Bounds bounds);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override {
    return current_key_;
  }
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  Table table_;
  IndexSchema index_;
  Bounds bounds_;
  std::vector<ColumnBinding> bindings_;
  std::optional<Cursor> cursor_;
  std::vector<std::byte> current_key_;
};

// Scans a table by primary key over a range, skipping the secondary-index
// indirection. This is what an indexed lookup on the primary key becomes.
class PrimaryKeyScan : public Operator {
 public:
  PrimaryKeyScan(Table table, std::optional<Key> lower,
                 std::optional<Key> upper);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override {
    return current_key_;
  }
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  Table table_;
  std::optional<Key> lower_;
  std::optional<Key> upper_;
  std::vector<ColumnBinding> bindings_;
  std::optional<Cursor> cursor_;
  std::vector<std::byte> current_key_;
};

class Filter : public Operator {
 public:
  Filter(OperatorPtr child, const Expression* predicate,
         std::span<const Value> parameters);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override {
    return child_->current_key();
  }
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return child_->bindings();
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  OperatorPtr child_;
  const Expression* predicate_;
  std::span<const Value> parameters_;
};

// Evaluates the select list. Its output no longer corresponds to a stored row,
// so it reports no current_key.
class Projection : public Operator {
 public:
  struct Item {
    // Null for `*`, which expands to the child's columns.
    const Expression* expression = nullptr;
    std::string name;
  };

  Projection(OperatorPtr child, std::vector<Item> items,
             std::span<const Value> parameters);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  OperatorPtr child_;
  std::vector<Item> items_;
  std::span<const Value> parameters_;
  std::vector<ColumnBinding> bindings_;
};

// Materializes its input and sorts it. v1 sorts in memory: an external merge
// sort is only worth building once a query is known to exceed memory, and
// nothing in SPEC 23's benchmark set does.
class Sort : public Operator {
 public:
  struct SortKey {
    const Expression* expression = nullptr;
    bool descending = false;
  };

  Sort(OperatorPtr child, std::vector<SortKey> keys,
       std::span<const Value> parameters);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override;
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return child_->bindings();
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  OperatorPtr child_;
  std::vector<SortKey> keys_;
  std::span<const Value> parameters_;
  std::vector<Row> rows_;
  std::vector<std::vector<std::byte>> row_keys_;
  std::size_t position_ = 0;
};

class Limit : public Operator {
 public:
  Limit(OperatorPtr child, std::optional<std::int64_t> limit,
        std::optional<std::int64_t> offset);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override {
    return child_->current_key();
  }
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return child_->bindings();
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  OperatorPtr child_;
  std::optional<std::int64_t> limit_;
  std::optional<std::int64_t> offset_;
  std::int64_t produced_ = 0;
  bool skipped_ = false;
};

// A statement-level operator: it performs the modification and yields a single
// row holding the number of rows affected, so every statement returns a result
// set of the same shape.
class Insert : public Operator {
 public:
  // Each row is already in table-column order, with defaults filled in.
  Insert(Table table, std::vector<Row> rows);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  Table table_;
  std::vector<Row> rows_;
  std::vector<ColumnBinding> bindings_;
  bool done_ = false;
};

class Delete : public Operator {
 public:
  Delete(Table table, OperatorPtr child);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  Table table_;
  OperatorPtr child_;
  std::vector<ColumnBinding> bindings_;
  bool done_ = false;
};

class Update : public Operator {
 public:
  struct Assign {
    std::uint16_t column = 0;
    const Expression* value = nullptr;
  };

  Update(Table table, OperatorPtr child, std::vector<Assign> assignments,
         std::span<const Value> parameters);

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

 private:
  Table table_;
  OperatorPtr child_;
  std::vector<Assign> assignments_;
  std::span<const Value> parameters_;
  std::vector<ColumnBinding> bindings_;
  bool done_ = false;
};

// Exact cosine top-K over the rows its child produces (SPEC 5.4 VectorScan,
// SPEC 14 phase 1).
//
// It takes a child rather than scanning a table itself, which is what enforces
// SPEC 15's hybrid rule structurally: the planner puts the relational filter
// underneath, so the expensive distance computation only ever runs over the
// candidate set that survived filtering. With no filter the child is a plain
// SeqScan and the scan is exhaustive, which is the same code path.
//
// Output rows are the child's rows, reordered by distance and cut to K. When
// `distance_column` names a column, the distance is appended as a trailing
// column so a caller can read it; the SQL path passes nullopt, because adding a
// column the query did not ask for would change what `SELECT *` means.
class VectorScan : public Operator {
 public:
  VectorScan(OperatorPtr child, std::uint16_t vector_column,
             std::vector<float> query, std::size_t k,
             std::optional<std::string> distance_column = "distance");

  [[nodiscard]] Status Open() override;
  [[nodiscard]] bool Next(Row& row) override;
  [[nodiscard]] std::span<const std::byte> current_key() const override;
  [[nodiscard]] std::span<const ColumnBinding> bindings() const override {
    return bindings_;
  }
  [[nodiscard]] std::string Describe() const override;

  // How many candidates the distance kernel actually ran over. The hybrid rule
  // is only observable through this number, so the tests assert on it.
  [[nodiscard]] std::size_t candidates_considered() const noexcept {
    return considered_;
  }

 private:
  OperatorPtr child_;
  std::uint16_t vector_column_;
  std::vector<float> query_;
  std::size_t k_;
  bool emits_distance_ = true;
  std::vector<ColumnBinding> bindings_;

  // Results are materialized on Open: top-K is inherently blocking, since the
  // best match may be the last row scanned.
  std::vector<Row> rows_;
  std::vector<std::vector<std::byte>> row_keys_;
  std::size_t position_ = 0;
  std::size_t considered_ = 0;
};

// The single-column binding every modification operator reports.
[[nodiscard]] std::vector<ColumnBinding> RowsAffectedBinding();

}  // namespace vectorlite
