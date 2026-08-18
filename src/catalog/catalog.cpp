#include "catalog/catalog.hpp"

#include <algorithm>
#include <utility>

namespace vectorlite {
namespace {

// Reads a positional field out of a decoded catalog record, checking both the
// bound and the type. A catalog record with the wrong shape means the file was
// written by a different format version, which is corruption rather than a
// user error.
[[nodiscard]] Result<std::int64_t> FieldInteger(const Row& row,
                                                std::size_t index) {
  if (index >= row.size() || row[index].type() != ValueType::kInteger) {
    return MakeError(ErrorCode::kCorruptPage,
                     "catalog record field " + std::to_string(index) +
                         " is missing or not an integer");
  }
  return row[index].integer();
}

[[nodiscard]] Result<std::string> FieldText(const Row& row, std::size_t index) {
  if (index >= row.size() || row[index].type() != ValueType::kText) {
    return MakeError(ErrorCode::kCorruptPage, "catalog record field " +
                                                  std::to_string(index) +
                                                  " is missing or not text");
  }
  return row[index].text();
}

[[nodiscard]] Result<PageId> FieldPageId(const Row& row, std::size_t index) {
  auto raw = FieldInteger(row, index);
  if (!raw) {
    return MakeError(raw.error());
  }
  if (*raw < 0 || *raw > static_cast<std::int64_t>(PageId::kInvalidValue)) {
    return MakeError(ErrorCode::kCorruptPage,
                     "catalog record holds an out-of-range page id");
  }
  return PageId{static_cast<std::uint32_t>(*raw)};
}

// Column type tags round-trip through the catalog as integers, so a value
// outside the enum has to be rejected explicitly.
[[nodiscard]] Result<ValueType> ValueTypeFromInteger(std::int64_t raw) {
  if (raw < 0 || raw > static_cast<std::int64_t>(ValueType::kVector)) {
    return MakeError(
        ErrorCode::kCorruptPage,
        "catalog holds an unknown column type tag " + std::to_string(raw));
  }
  return static_cast<ValueType>(raw);
}

}  // namespace

std::optional<std::uint16_t> TableSchema::primary_key_index() const {
  for (std::size_t i = 0; i < columns.size(); ++i) {
    if (columns[i].primary_key) {
      return static_cast<std::uint16_t>(i);
    }
  }
  return std::nullopt;
}

std::optional<std::uint16_t> TableSchema::ColumnIndex(
    std::string_view column) const {
  for (std::size_t i = 0; i < columns.size(); ++i) {
    if (columns[i].name == column) {
      return static_cast<std::uint16_t>(i);
    }
  }
  return std::nullopt;
}

const ColumnSchema* TableSchema::FindColumn(std::string_view column) const {
  const auto index = ColumnIndex(column);
  return index ? &columns[*index] : nullptr;
}

std::vector<ColumnType> TableSchema::ColumnTypes() const {
  std::vector<ColumnType> types;
  types.reserve(columns.size());
  for (const ColumnSchema& column : columns) {
    types.push_back(column.type);
  }
  return types;
}

Result<Catalog> Catalog::Open(Pager& pager) {
  const PageId existing = pager.catalog_root();
  if (existing.IsValid()) {
    return Catalog(pager, existing);
  }
  // Bootstrap: the catalog tree has to exist before it can describe anything,
  // so its root lives in the database header rather than in the catalog.
  auto tree = BTree::Create(pager);
  if (!tree) {
    return MakeError(tree.error());
  }
  if (auto status = pager.SetCatalogRoot(tree->root()); !status) {
    return MakeError(status.error());
  }
  return Catalog(pager, tree->root());
}

Key Catalog::MakeKey(EntryKind kind, std::string_view name) {
  return KeyBuilder()
      .AddInteger(static_cast<std::int64_t>(kind))
      .AddText(name)
      .Build();
}

Result<std::vector<Value>> Catalog::EncodeTable(
    const TableSchema& schema) const {
  // Field order is the on-disk catalog format; fields are appended, never
  // reordered. Columns are flattened five fields at a time after the count,
  // which keeps the whole schema in one self-describing record.
  std::vector<Value> fields;
  fields.reserve(3 + schema.columns.size() * 5);
  fields.push_back(Value::Text(schema.name));
  fields.push_back(
      Value::Integer(static_cast<std::int64_t>(schema.root.value)));
  fields.push_back(
      Value::Integer(static_cast<std::int64_t>(schema.columns.size())));
  for (const ColumnSchema& column : schema.columns) {
    fields.push_back(Value::Text(column.name));
    fields.push_back(
        Value::Integer(static_cast<std::int64_t>(column.type.type)));
    fields.push_back(
        Value::Integer(static_cast<std::int64_t>(column.type.vector_dim)));
    fields.push_back(Value::Integer(column.nullable ? 1 : 0));
    fields.push_back(Value::Integer(column.primary_key ? 1 : 0));
  }
  return fields;
}

Result<TableSchema> Catalog::DecodeTable(const Row& row) {
  TableSchema schema;
  auto name = FieldText(row, 0);
  if (!name) {
    return MakeError(name.error());
  }
  schema.name = std::move(*name);

  auto root = FieldPageId(row, 1);
  if (!root) {
    return MakeError(root.error());
  }
  schema.root = *root;

  auto column_count = FieldInteger(row, 2);
  if (!column_count) {
    return MakeError(column_count.error());
  }
  if (*column_count < 0 ||
      row.size() != 3 + static_cast<std::size_t>(*column_count) * 5) {
    return MakeError(ErrorCode::kCorruptPage,
                     "catalog table record has an inconsistent column count");
  }

  schema.columns.reserve(static_cast<std::size_t>(*column_count));
  for (std::int64_t i = 0; i < *column_count; ++i) {
    const auto base = 3 + static_cast<std::size_t>(i) * 5;
    auto column_name = FieldText(row, base);
    auto type_tag = FieldInteger(row, base + 1);
    auto vector_dim = FieldInteger(row, base + 2);
    auto nullable = FieldInteger(row, base + 3);
    auto primary_key = FieldInteger(row, base + 4);
    if (!column_name) {
      return MakeError(column_name.error());
    }
    if (!type_tag) {
      return MakeError(type_tag.error());
    }
    if (!vector_dim) {
      return MakeError(vector_dim.error());
    }
    if (!nullable) {
      return MakeError(nullable.error());
    }
    if (!primary_key) {
      return MakeError(primary_key.error());
    }
    auto type = ValueTypeFromInteger(*type_tag);
    if (!type) {
      return MakeError(type.error());
    }
    ColumnSchema column;
    column.name = std::move(*column_name);
    column.type = ColumnType{*type, static_cast<std::uint32_t>(*vector_dim)};
    column.nullable = *nullable != 0;
    column.primary_key = *primary_key != 0;
    schema.columns.push_back(std::move(column));
  }
  return schema;
}

Result<std::vector<Value>> Catalog::EncodeIndex(const IndexSchema& schema) {
  std::vector<Value> fields;
  fields.reserve(5 + schema.columns.size());
  fields.push_back(Value::Text(schema.name));
  fields.push_back(Value::Text(schema.table));
  fields.push_back(
      Value::Integer(static_cast<std::int64_t>(schema.root.value)));
  fields.push_back(Value::Integer(schema.unique ? 1 : 0));
  fields.push_back(
      Value::Integer(static_cast<std::int64_t>(schema.columns.size())));
  for (const std::string& column : schema.columns) {
    fields.push_back(Value::Text(column));
  }
  return fields;
}

Result<IndexSchema> Catalog::DecodeIndex(const Row& row) {
  IndexSchema schema;
  auto name = FieldText(row, 0);
  auto table = FieldText(row, 1);
  auto root = FieldPageId(row, 2);
  auto unique = FieldInteger(row, 3);
  auto column_count = FieldInteger(row, 4);
  if (!name) {
    return MakeError(name.error());
  }
  if (!table) {
    return MakeError(table.error());
  }
  if (!root) {
    return MakeError(root.error());
  }
  if (!unique) {
    return MakeError(unique.error());
  }
  if (!column_count) {
    return MakeError(column_count.error());
  }
  if (*column_count < 0 ||
      row.size() != 5 + static_cast<std::size_t>(*column_count)) {
    return MakeError(ErrorCode::kCorruptPage,
                     "catalog index record has an inconsistent column count");
  }
  schema.name = std::move(*name);
  schema.table = std::move(*table);
  schema.root = *root;
  schema.unique = *unique != 0;
  schema.columns.reserve(static_cast<std::size_t>(*column_count));
  for (std::int64_t i = 0; i < *column_count; ++i) {
    auto column = FieldText(row, 5 + static_cast<std::size_t>(i));
    if (!column) {
      return MakeError(column.error());
    }
    schema.columns.push_back(std::move(*column));
  }
  return schema;
}

Status Catalog::CreateTable(TableSchema& schema) {
  if (schema.name.empty()) {
    return MakeError(ErrorCode::kInvalidArgument, "table name is empty");
  }
  if (schema.columns.empty()) {
    return MakeError(ErrorCode::kInvalidArgument,
                     "table " + schema.name + " has no columns");
  }
  // One primary key at most; more than one has no meaning for a clustered
  // tree, which is keyed by exactly one encoded value.
  const auto primary_keys = std::count_if(
      schema.columns.begin(), schema.columns.end(),
      [](const ColumnSchema& column) { return column.primary_key; });
  if (primary_keys > 1) {
    return MakeError(
        ErrorCode::kConstraintViolation,
        "table " + schema.name + " declares more than one PRIMARY KEY column");
  }
  for (std::size_t i = 0; i < schema.columns.size(); ++i) {
    for (std::size_t j = i + 1; j < schema.columns.size(); ++j) {
      if (schema.columns[i].name == schema.columns[j].name) {
        return MakeError(ErrorCode::kInvalidArgument,
                         "table " + schema.name + " declares column '" +
                             schema.columns[i].name + "' twice");
      }
    }
    const ColumnType& type = schema.columns[i].type;
    if (type.type == ValueType::kVector &&
        !IsSupportedVectorDim(type.vector_dim)) {
      return MakeError(ErrorCode::kUnsupportedSyntax,
                       "VECTOR(" + std::to_string(type.vector_dim) +
                           ") is not one of the dimensions SPEC 13 permits "
                           "(384, 768, 1536)");
    }
  }

  auto exists = TableExists(schema.name);
  if (!exists) {
    return MakeError(exists.error());
  }
  if (*exists) {
    return MakeError(ErrorCode::kTableAlreadyExists,
                     "table " + schema.name + " already exists");
  }

  auto data_tree = BTree::Create(*pager_);
  if (!data_tree) {
    return MakeError(data_tree.error());
  }
  schema.root = data_tree->root();

  auto fields = EncodeTable(schema);
  if (!fields) {
    return MakeError(fields.error());
  }
  auto record = EncodeRecord(*fields);
  if (!record) {
    return MakeError(record.error());
  }
  BTree catalog_tree = tree();
  return catalog_tree.Insert(MakeKey(EntryKind::kTable, schema.name).bytes(),
                             *record);
}

Status Catalog::DropTable(std::string_view name) {
  auto indexes = IndexesOnTable(name);
  if (!indexes) {
    return MakeError(indexes.error());
  }
  BTree catalog_tree = tree();
  for (const IndexSchema& index : *indexes) {
    if (auto status =
            catalog_tree.Delete(MakeKey(EntryKind::kIndex, index.name).bytes());
        !status) {
      return status;
    }
  }
  return catalog_tree.Delete(MakeKey(EntryKind::kTable, name).bytes());
}

Result<TableSchema> Catalog::GetTable(std::string_view name) const {
  BTree catalog_tree = tree();
  auto record = catalog_tree.Get(MakeKey(EntryKind::kTable, name).bytes());
  if (!record) {
    return MakeError(record.error());
  }
  if (!record->has_value()) {
    return MakeError(ErrorCode::kTableNotFound,
                     "no such table: " + std::string(name));
  }
  auto row = DecodeRecord(**record);
  if (!row) {
    return MakeError(row.error());
  }
  return DecodeTable(*row);
}

Result<bool> Catalog::TableExists(std::string_view name) const {
  BTree catalog_tree = tree();
  return catalog_tree.Contains(MakeKey(EntryKind::kTable, name).bytes());
}

template <typename T, typename Decoder>
Result<std::vector<T>> Catalog::ListOfKind(EntryKind kind,
                                           Decoder decode) const {
  // All entries of one kind share the encoded integer prefix of their key, so
  // seeking to (kind, "") and walking while the prefix holds visits exactly
  // them — a bounded range scan rather than a full traversal.
  const Key start = MakeKey(kind, "");
  const std::span<const std::byte> prefix =
      start.bytes().first(sizeof(std::int64_t));

  BTree catalog_tree = tree();
  auto cursor = catalog_tree.Seek(start.bytes());
  if (!cursor) {
    return MakeError(cursor.error());
  }

  std::vector<T> entries;
  while (cursor->valid()) {
    const std::span<const std::byte> key = cursor->key();
    if (key.size() < prefix.size() ||
        CompareKeys(key.first(prefix.size()), prefix) != 0) {
      break;
    }
    auto row = DecodeRecord(cursor->value());
    if (!row) {
      return MakeError(row.error());
    }
    auto entry = decode(*row);
    if (!entry) {
      return MakeError(entry.error());
    }
    entries.push_back(std::move(*entry));
    if (auto status = cursor->Next(); !status) {
      return MakeError(status.error());
    }
  }
  return entries;
}

Result<std::vector<TableSchema>> Catalog::ListTables() const {
  return ListOfKind<TableSchema>(EntryKind::kTable, &Catalog::DecodeTable);
}

Status Catalog::CreateIndex(IndexSchema& schema) {
  if (schema.name.empty()) {
    return MakeError(ErrorCode::kInvalidArgument, "index name is empty");
  }
  if (schema.columns.empty()) {
    return MakeError(ErrorCode::kInvalidArgument,
                     "index " + schema.name + " names no columns");
  }

  auto table = GetTable(schema.table);
  if (!table) {
    return MakeError(table.error());
  }
  for (const std::string& column : schema.columns) {
    if (table->FindColumn(column) == nullptr) {
      return MakeError(
          ErrorCode::kColumnNotFound,
          "table " + schema.table + " has no column '" + column + "'");
    }
  }

  BTree catalog_tree = tree();
  auto exists =
      catalog_tree.Contains(MakeKey(EntryKind::kIndex, schema.name).bytes());
  if (!exists) {
    return MakeError(exists.error());
  }
  if (*exists) {
    return MakeError(ErrorCode::kTableAlreadyExists,
                     "index " + schema.name + " already exists");
  }

  auto index_tree = BTree::Create(*pager_);
  if (!index_tree) {
    return MakeError(index_tree.error());
  }
  schema.root = index_tree->root();

  auto fields = EncodeIndex(schema);
  if (!fields) {
    return MakeError(fields.error());
  }
  auto record = EncodeRecord(*fields);
  if (!record) {
    return MakeError(record.error());
  }
  return catalog_tree.Insert(MakeKey(EntryKind::kIndex, schema.name).bytes(),
                             *record);
}

Result<IndexSchema> Catalog::GetIndex(std::string_view name) const {
  BTree catalog_tree = tree();
  auto record = catalog_tree.Get(MakeKey(EntryKind::kIndex, name).bytes());
  if (!record) {
    return MakeError(record.error());
  }
  if (!record->has_value()) {
    return MakeError(ErrorCode::kIndexNotFound,
                     "no such index: " + std::string(name));
  }
  auto row = DecodeRecord(**record);
  if (!row) {
    return MakeError(row.error());
  }
  return DecodeIndex(*row);
}

Result<std::vector<IndexSchema>> Catalog::ListIndexes() const {
  return ListOfKind<IndexSchema>(EntryKind::kIndex, &Catalog::DecodeIndex);
}

Result<std::vector<IndexSchema>> Catalog::IndexesOnTable(
    std::string_view table) const {
  auto all = ListIndexes();
  if (!all) {
    return MakeError(all.error());
  }
  std::vector<IndexSchema> matching;
  for (IndexSchema& index : *all) {
    if (index.table == table) {
      matching.push_back(std::move(index));
    }
  }
  return matching;
}

}  // namespace vectorlite
