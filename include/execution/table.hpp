// include/execution/table.hpp
//
// A table as the execution engine sees it: one B+Tree of rows keyed by primary
// key, plus the secondary index trees that must be kept in step with it
// (RFC 0004).
//
// This sits in execution/ rather than storage/ because it is the join between
// three lower subsystems — catalog (what the columns are), storage (how a row
// encodes), and btree (where it lives). Putting it in storage/ would make
// storage depend on catalog, which depends on storage; execution is above both,
// so the dependency only points one way (SPEC 4.1).
//
// Every mutation goes through this class, so "insert a row" and "update every
// index on that row" cannot come apart.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "btree/btree.hpp"
#include "catalog/catalog.hpp"
#include "common/result.hpp"
#include "pager/pager.hpp"
#include "storage/key.hpp"
#include "storage/record.hpp"

namespace vectorlite {

class Table {
 public:
  // Loads the table's schema and the indexes on it. Fails with kTableNotFound
  // if there is no such table.
  [[nodiscard]] static Result<Table> Open(Pager& pager, const Catalog& catalog,
                                          std::string_view name);

  [[nodiscard]] const TableSchema& schema() const noexcept { return schema_; }
  [[nodiscard]] std::span<const IndexSchema> indexes() const noexcept {
    return indexes_;
  }
  [[nodiscard]] BTree tree() const { return BTree(*pager_, schema_.root); }
  // For attaching a tree to one of this table's index roots.
  [[nodiscard]] Pager& pager() const noexcept { return *pager_; }

  // Encodes the row's primary key. For a table with a declared primary key that
  // is the value of that column; otherwise the caller must supply the rowid,
  // because the row itself does not carry it.
  [[nodiscard]] Result<Key> KeyForRow(std::span<const Value> row) const;
  [[nodiscard]] static Key KeyForRowId(std::int64_t rowid);

  // One past the largest key currently stored, for a table with no declared
  // primary key. Derived from the tree rather than a persisted counter
  // (RFC 0004).
  [[nodiscard]] Result<std::int64_t> NextRowId() const;

  // Validates against the schema, writes the row, and adds it to every index.
  // Fails with kDuplicateKey if the primary key is taken. `rowid` is used only
  // when the table has no declared primary key.
  [[nodiscard]] Status InsertRow(std::span<const Value> row,
                                 std::optional<std::int64_t> rowid);

  // Removes the row at `key` along with its index entries. The row is read back
  // first, since the index keys are derived from its column values.
  [[nodiscard]] Status DeleteRow(std::span<const std::byte> key);

  // Replaces the row at `key`. When the new row's primary key differs, this is
  // a delete followed by an insert, because the row's position in the tree
  // changes.
  [[nodiscard]] Status UpdateRow(std::span<const std::byte> key,
                                 std::span<const Value> row);

  [[nodiscard]] Result<std::optional<Row>> GetRow(
      std::span<const std::byte> key) const;

  // Encodes an index's key for a row: the indexed columns in order, with the
  // primary key appended for a non-unique index so equal keys stay distinct
  // (RFC 0004). Returns nullopt when any indexed column is NULL, which means
  // the row is not represented in that index.
  [[nodiscard]] Result<std::optional<Key>> IndexKeyForRow(
      const IndexSchema& index, std::span<const Value> row,
      std::span<const std::byte> primary_key) const;

  // Builds the key prefix that an equality lookup on `index` should scan for.
  // The caller walks the index from here while the prefix still matches.
  [[nodiscard]] Result<Key> IndexProbeKey(
      const IndexSchema& index, std::span<const Value> column_values) const;

  // Populates an index with every existing row, for CREATE INDEX on a table
  // that already holds data.
  [[nodiscard]] Status BackfillIndex(const IndexSchema& index);

 private:
  Table(Pager& pager, TableSchema schema, std::vector<IndexSchema> indexes)
      : pager_(&pager),
        schema_(std::move(schema)),
        indexes_(std::move(indexes)) {}

  // Appends one column's value to a key being built. Fails with kTypeMismatch
  // for a type the key encoding does not cover (SPEC 7 lists integer, text, and
  // composite only).
  [[nodiscard]] static Status AppendToKey(KeyBuilder& builder,
                                          const Value& value);

  [[nodiscard]] Status AddIndexEntries(std::span<const Value> row,
                                       std::span<const std::byte> primary_key);
  [[nodiscard]] Status RemoveIndexEntries(
      std::span<const Value> row, std::span<const std::byte> primary_key);

  Pager* pager_;
  TableSchema schema_;
  std::vector<IndexSchema> indexes_;
};

}  // namespace vectorlite
