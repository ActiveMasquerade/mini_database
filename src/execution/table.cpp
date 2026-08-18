#include "execution/table.hpp"

#include <utility>

namespace vectorlite {

Result<Table> Table::Open(Pager& pager, const Catalog& catalog,
                          std::string_view name) {
  auto schema = catalog.GetTable(name);
  if (!schema.has_value()) {
    return MakeError(schema.error());
  }
  auto indexes = catalog.IndexesOnTable(name);
  if (!indexes.has_value()) {
    return MakeError(indexes.error());
  }
  return Table(pager, std::move(*schema), std::move(*indexes));
}

Status Table::AppendToKey(KeyBuilder& builder, const Value& value) {
  switch (value.type()) {
    case ValueType::kInteger:
      builder.AddInteger(value.integer());
      return Ok();
    case ValueType::kText:
      builder.AddText(value.text());
      return Ok();
    default:
      // SPEC 7 gives v1 integer, text, and composite keys. A real or a vector
      // has no order-preserving encoding here, so it cannot be a key.
      return MakeError(ErrorCode::kTypeMismatch,
                       "a key column cannot hold " +
                           std::string(ValueTypeName(value.type())));
  }
}

Key Table::KeyForRowId(std::int64_t rowid) {
  return KeyBuilder().AddInteger(rowid).Build();
}

Result<Key> Table::KeyForRow(std::span<const Value> row) const {
  const auto primary = schema_.primary_key_index();
  if (!primary.has_value()) {
    return MakeError(ErrorCode::kInternal,
                     "table " + schema_.name +
                         " has no primary key; the caller must supply a rowid");
  }
  if (*primary >= row.size()) {
    return MakeError(ErrorCode::kConstraintViolation,
                     "row is too narrow to contain the primary key column");
  }
  const Value& value = row[*primary];
  if (value.is_null()) {
    return MakeError(ErrorCode::kConstraintViolation,
                     "primary key column '" + schema_.columns[*primary].name +
                         "' cannot be NULL");
  }
  KeyBuilder builder;
  if (auto status = AppendToKey(builder, value); !status.has_value()) {
    return MakeError(status.error());
  }
  return std::move(builder).Build();
}

Result<std::int64_t> Table::NextRowId() const {
  BTree table_tree = tree();
  auto cursor = table_tree.SeekLast();
  if (!cursor.has_value()) {
    return MakeError(cursor.error());
  }
  if (!cursor->valid()) {
    return std::int64_t{1};
  }
  // The key of a rowid table is a single encoded integer, so decoding it back
  // is exact rather than a guess at the maximum.
  static constexpr std::array<KeyType, 1> kRowIdShape = {KeyType::kInteger};
  auto components = DecodeKey(cursor->key(), kRowIdShape);
  if (!components.has_value()) {
    return MakeError(components.error());
  }
  if (components->empty()) {
    return MakeError(ErrorCode::kCorruptPage, "rowid key decoded to nothing");
  }
  return components->front().integer + 1;
}

Result<std::optional<Key>> Table::IndexKeyForRow(
    const IndexSchema& index, std::span<const Value> row,
    std::span<const std::byte> primary_key) const {
  KeyBuilder builder;
  for (const std::string& column : index.columns) {
    const auto position = schema_.ColumnIndex(column);
    if (!position.has_value() || *position >= row.size()) {
      return MakeError(
          ErrorCode::kColumnNotFound,
          "index " + index.name + " names missing column '" + column + "'");
    }
    const Value& value = row[*position];
    // A row with a NULL in an indexed column is simply absent from the index
    // (RFC 0004): no predicate that would select the index can match NULL.
    if (value.is_null()) {
      return std::optional<Key>{};
    }
    if (auto status = AppendToKey(builder, value); !status.has_value()) {
      return MakeError(status.error());
    }
  }
  if (!index.unique) {
    // Appending the primary key makes otherwise-equal entries distinct, since
    // the tree holds no duplicate keys (SPEC 7.1).
    builder.AddText(std::string_view(
        reinterpret_cast<const char*>(primary_key.data()), primary_key.size()));
  }
  return std::optional<Key>(std::move(builder).Build());
}

Result<Key> Table::IndexProbeKey(const IndexSchema& index,
                                 std::span<const Value> column_values) const {
  if (column_values.size() > index.columns.size()) {
    return MakeError(
        ErrorCode::kInvalidArgument,
        "probe names more columns than index " + index.name + " has");
  }
  KeyBuilder builder;
  for (const Value& value : column_values) {
    if (value.is_null()) {
      return MakeError(ErrorCode::kInvalidArgument,
                       "an index probe cannot use NULL");
    }
    if (auto status = AppendToKey(builder, value); !status.has_value()) {
      return MakeError(status.error());
    }
  }
  return std::move(builder).Build();
}

Status Table::AddIndexEntries(std::span<const Value> row,
                              std::span<const std::byte> primary_key) {
  for (const IndexSchema& index : indexes_) {
    auto key = IndexKeyForRow(index, row, primary_key);
    if (!key.has_value()) {
      return MakeError(key.error());
    }
    if (!key->has_value()) {
      continue;  // NULL in an indexed column: not represented in this index
    }
    BTree index_tree(*pager_, index.root);
    auto status = index_tree.Insert((*key)->bytes(), primary_key);
    if (!status.has_value()) {
      if (status.error().code() == ErrorCode::kDuplicateKey && index.unique) {
        return MakeError(ErrorCode::kConstraintViolation,
                         "UNIQUE constraint failed on index " + index.name);
      }
      return status;
    }
  }
  return Ok();
}

Status Table::RemoveIndexEntries(std::span<const Value> row,
                                 std::span<const std::byte> primary_key) {
  for (const IndexSchema& index : indexes_) {
    auto key = IndexKeyForRow(index, row, primary_key);
    if (!key.has_value()) {
      return MakeError(key.error());
    }
    if (!key->has_value()) {
      continue;
    }
    BTree index_tree(*pager_, index.root);
    if (auto status = index_tree.Delete((*key)->bytes()); !status.has_value()) {
      // A missing index entry means the index and the table have already
      // diverged, which is a corruption rather than a normal outcome.
      if (status.error().code() == ErrorCode::kKeyNotFound) {
        return MakeError(ErrorCode::kInvariantViolation,
                         "index " + index.name +
                             " is missing an entry for a row being removed");
      }
      return status;
    }
  }
  return Ok();
}

Status Table::InsertRow(std::span<const Value> row,
                        std::optional<std::int64_t> rowid) {
  const std::vector<ColumnType> types = schema_.ColumnTypes();
  if (auto status = ValidateRowAgainstTypes(row, types); !status.has_value()) {
    return status;
  }
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (row[i].is_null() && !schema_.columns[i].nullable) {
      return MakeError(
          ErrorCode::kConstraintViolation,
          "column '" + schema_.columns[i].name + "' is declared NOT NULL");
    }
  }

  Key key;
  if (schema_.primary_key_index().has_value()) {
    auto derived = KeyForRow(row);
    if (!derived.has_value()) {
      return MakeError(derived.error());
    }
    key = std::move(*derived);
  } else {
    if (!rowid.has_value()) {
      return MakeError(ErrorCode::kInternal,
                       "a rowid table needs a rowid to insert");
    }
    key = KeyForRowId(*rowid);
  }

  auto record = EncodeRecord(row);
  if (!record.has_value()) {
    return MakeError(record.error());
  }

  BTree table_tree = tree();
  if (auto status = table_tree.Insert(key.bytes(), *record);
      !status.has_value()) {
    if (status.error().code() == ErrorCode::kDuplicateKey) {
      return MakeError(ErrorCode::kConstraintViolation,
                       "UNIQUE constraint failed: " + schema_.name +
                           " primary key is already present");
    }
    return status;
  }
  return AddIndexEntries(row, key.bytes());
}

Result<std::optional<Row>> Table::GetRow(std::span<const std::byte> key) const {
  BTree table_tree = tree();
  auto record = table_tree.Get(key);
  if (!record.has_value()) {
    return MakeError(record.error());
  }
  if (!record->has_value()) {
    return std::optional<Row>{};
  }
  auto row = DecodeRecord(**record);
  if (!row.has_value()) {
    return MakeError(row.error());
  }
  return std::optional<Row>(std::move(*row));
}

Status Table::DeleteRow(std::span<const std::byte> key) {
  // The index keys are functions of the row's values, so the row has to be read
  // before it is removed.
  auto row = GetRow(key);
  if (!row.has_value()) {
    return MakeError(row.error());
  }
  if (!row->has_value()) {
    return MakeError(ErrorCode::kKeyNotFound, "no such row");
  }
  if (auto status = RemoveIndexEntries(**row, key); !status.has_value()) {
    return status;
  }
  BTree table_tree = tree();
  return table_tree.Delete(key);
}

Status Table::UpdateRow(std::span<const std::byte> key,
                        std::span<const Value> row) {
  const std::vector<ColumnType> types = schema_.ColumnTypes();
  if (auto status = ValidateRowAgainstTypes(row, types); !status.has_value()) {
    return status;
  }
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (row[i].is_null() && !schema_.columns[i].nullable) {
      return MakeError(
          ErrorCode::kConstraintViolation,
          "column '" + schema_.columns[i].name + "' is declared NOT NULL");
    }
  }

  auto existing = GetRow(key);
  if (!existing.has_value()) {
    return MakeError(existing.error());
  }
  if (!existing->has_value()) {
    return MakeError(ErrorCode::kKeyNotFound, "no such row");
  }

  // A row whose primary key changed has to move within the tree, so it is a
  // delete plus an insert rather than a value replacement.
  if (schema_.primary_key_index().has_value()) {
    auto new_key = KeyForRow(row);
    if (!new_key.has_value()) {
      return MakeError(new_key.error());
    }
    if (CompareKeys(new_key->bytes(), key) != 0) {
      if (auto status = DeleteRow(key); !status.has_value()) {
        return status;
      }
      return InsertRow(row, std::nullopt);
    }
  }

  if (auto status = RemoveIndexEntries(**existing, key); !status.has_value()) {
    return status;
  }
  auto record = EncodeRecord(row);
  if (!record.has_value()) {
    return MakeError(record.error());
  }
  BTree table_tree = tree();
  if (auto status = table_tree.Upsert(key, *record); !status.has_value()) {
    return status;
  }
  return AddIndexEntries(row, key);
}

Status Table::BackfillIndex(const IndexSchema& index) {
  BTree table_tree = tree();
  auto cursor = table_tree.SeekFirst();
  if (!cursor.has_value()) {
    return MakeError(cursor.error());
  }

  // Keys and rows are collected before anything is written: inserting into the
  // index while a cursor walks the table is safe today, but collecting first
  // keeps this correct if the index and the table ever share a tree.
  std::vector<std::pair<std::vector<std::byte>, Row>> rows;
  while (cursor->valid()) {
    auto row = DecodeRecord(cursor->value());
    if (!row.has_value()) {
      return MakeError(row.error());
    }
    const std::span<const std::byte> key = cursor->key();
    rows.emplace_back(std::vector<std::byte>(key.begin(), key.end()),
                      std::move(*row));
    if (auto status = cursor->Next(); !status.has_value()) {
      return status;
    }
  }

  BTree index_tree(*pager_, index.root);
  for (const auto& [key, row] : rows) {
    auto index_key = IndexKeyForRow(index, row, key);
    if (!index_key.has_value()) {
      return MakeError(index_key.error());
    }
    if (!index_key->has_value()) {
      continue;
    }
    if (auto status = index_tree.Insert((*index_key)->bytes(), key);
        !status.has_value()) {
      if (status.error().code() == ErrorCode::kDuplicateKey && index.unique) {
        return MakeError(
            ErrorCode::kConstraintViolation,
            "UNIQUE constraint failed building index " + index.name);
      }
      return status;
    }
  }
  return Ok();
}

}  // namespace vectorlite
