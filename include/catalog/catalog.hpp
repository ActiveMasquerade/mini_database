// include/catalog/catalog.hpp
//
// The system catalog (SPEC 5.2): the persistent store of schemas, tables,
// columns, indexes, and vector metadata.
//
// SPEC 5.2 is explicit that catalog rows go through the same B+Tree and Pager
// path as user data — no parallel storage mechanism. So the catalog is one
// B+Tree whose root is recorded in the database header (Pager::catalog_root),
// keyed by (entry_kind, name) and valued by a record encoded with the same
// codec that encodes user rows (SPEC 12). Bootstrapping is the only thing that
// needs care: the catalog tree must exist before it can describe itself, so
// Catalog::Open creates the tree on first use and stores its root in the
// header.
//
// Each table owns a data B+Tree, and each index owns another; the catalog holds
// their root page ids. That is what lets one database file hold many trees,
// which is the arrangement BTree's (pager, root) constructor was built for.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "btree/btree.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "common/value.hpp"
#include "pager/pager.hpp"
#include "storage/key.hpp"
#include "storage/record.hpp"

namespace vectorlite {

struct ColumnSchema {
  std::string name;
  ColumnType type;
  bool nullable = true;
  // Exactly one column may be the primary key. That column's value is the
  // B+Tree key for the table's data tree, which is what makes the table
  // clustered (RFC 0002).
  bool primary_key = false;

  friend bool operator==(const ColumnSchema&, const ColumnSchema&) = default;
};

struct TableSchema {
  std::string name;
  std::vector<ColumnSchema> columns;
  // Root of the table's data B+Tree.
  PageId root = kInvalidPageId;

  // Index of the primary-key column, or nullopt when the table has none — in
  // which case rows are keyed by an implicit integer rowid (SQLite's model),
  // and column_count() below still describes only the declared columns.
  [[nodiscard]] std::optional<std::uint16_t> primary_key_index() const;

  [[nodiscard]] std::optional<std::uint16_t> ColumnIndex(
      std::string_view column) const;
  [[nodiscard]] const ColumnSchema* FindColumn(std::string_view column) const;
  [[nodiscard]] std::vector<ColumnType> ColumnTypes() const;

  friend bool operator==(const TableSchema&, const TableSchema&) = default;
};

struct IndexSchema {
  std::string name;
  std::string table;
  // Indexed columns, by name, in key order. A multi-column index encodes its
  // key with KeyBuilder, so the components appear in this order.
  std::vector<std::string> columns;
  bool unique = false;
  // Root of the index's B+Tree. Its entries map the indexed key to the row's
  // primary key, so a lookup is an index descent followed by a table descent
  // (RFC 0002).
  PageId root = kInvalidPageId;

  friend bool operator==(const IndexSchema&, const IndexSchema&) = default;
};

class Catalog {
 public:
  // Attaches to the catalog tree, creating it (and recording its root in the
  // database header) if this is a fresh database.
  [[nodiscard]] static Result<Catalog> Open(Pager& pager);

  // Creates the table's data tree and records its schema. `schema.root` is
  // filled in; any value the caller supplied is ignored. Fails with
  // kTableAlreadyExists if the name is taken.
  [[nodiscard]] Status CreateTable(TableSchema& schema);

  // Drops the table's catalog entry along with every index on it. The pages of
  // the trees themselves are not reclaimed — freeing a whole tree needs a
  // traversal that only the B+Tree module may perform (SPEC 22.2), and DROP
  // TABLE is not in the v1 grammar (SPEC 5.1); this exists for the rollback of
  // a failed CREATE.
  [[nodiscard]] Status DropTable(std::string_view name);

  [[nodiscard]] Result<TableSchema> GetTable(std::string_view name) const;
  [[nodiscard]] Result<bool> TableExists(std::string_view name) const;
  [[nodiscard]] Result<std::vector<TableSchema>> ListTables() const;

  // Creates the index's tree and records it. The caller populates existing rows
  // afterwards; the catalog does not read table data.
  [[nodiscard]] Status CreateIndex(IndexSchema& schema);

  [[nodiscard]] Result<IndexSchema> GetIndex(std::string_view name) const;
  [[nodiscard]] Result<std::vector<IndexSchema>> ListIndexes() const;
  // Indexes on one table, which is what the planner consults for index
  // selection (SPEC 5.3).
  [[nodiscard]] Result<std::vector<IndexSchema>> IndexesOnTable(
      std::string_view table) const;

  [[nodiscard]] PageId root() const noexcept { return root_; }

 private:
  // Catalog keys are (kind, name) composites, so all tables sort together and
  // ListTables is one bounded range scan rather than a full traversal.
  enum class EntryKind : std::int64_t {
    kTable = 1,
    kIndex = 2,
  };

  Catalog(Pager& pager, PageId root) : pager_(&pager), root_(root) {}

  [[nodiscard]] static Key MakeKey(EntryKind kind, std::string_view name);
  [[nodiscard]] BTree tree() const { return BTree(*pager_, root_); }

  [[nodiscard]] Result<std::vector<Value>> EncodeTable(
      const TableSchema& schema) const;
  [[nodiscard]] static Result<TableSchema> DecodeTable(const Row& row);
  [[nodiscard]] static Result<std::vector<Value>> EncodeIndex(
      const IndexSchema& schema);
  [[nodiscard]] static Result<IndexSchema> DecodeIndex(const Row& row);

  // Scans every entry of one kind. Used by both List* accessors.
  template <typename T, typename Decoder>
  [[nodiscard]] Result<std::vector<T>> ListOfKind(EntryKind kind,
                                                  Decoder decode) const;

  Pager* pager_;
  PageId root_;
};

}  // namespace vectorlite
