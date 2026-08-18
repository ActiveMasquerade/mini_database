#include "storage/database.hpp"

#include <functional>
#include <map>
#include <string>
#include <utility>
#include <variant>

#include "execution/table.hpp"

namespace vectorlite {

struct Database::Impl {
  std::unique_ptr<Pager> pager;
  // Catalog, engine, and transactions hold raw pointers into `pager`, which is
  // why they live together in this heap block: the pointers stay valid across
  // a move of the owning Database.
  std::optional<TransactionManager> transactions;
  std::optional<Catalog> catalog;
  std::optional<ExecutionEngine> engine;
  Parser parser;
  RecoveryReport recovery;
  // HNSW indexes by "table.column". Held here rather than in the catalog
  // because they are not persisted (RFC 0007): they belong to an open database,
  // not to the file.
  std::map<std::string, HnswIndex, std::less<>> vector_indexes;
};

namespace {

std::string VectorIndexKey(std::string_view table, std::string_view column) {
  return std::string(table) + "." + std::string(column);
}

}  // namespace

Database::Database(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Database::~Database() = default;
Database::Database(Database&&) noexcept = default;
Database& Database::operator=(Database&&) noexcept = default;

Result<Database> Database::OpenInternal(const std::filesystem::path& path,
                                        const DatabaseOptions& options,
                                        bool create_if_missing) {
  PagerOptions pager_options;
  pager_options.buffer_pool_pages = options.buffer_pool_pages;
  pager_options.create_if_missing = create_if_missing;
  pager_options.logger = options.logger;

  auto pager = Pager::Open(path, pager_options);
  if (!pager.has_value()) {
    return MakeError(pager.error());
  }

  auto impl = std::make_unique<Impl>();
  impl->pager = std::move(*pager);

  // Recovery runs before anything else reads the file: the catalog itself is
  // stored in pages the log may still have to redo or undo (SPEC 11).
  auto recovery = TransactionManager::Recover(*impl->pager);
  if (!recovery.has_value()) {
    return MakeError(recovery.error());
  }
  impl->recovery = *recovery;
  impl->transactions.emplace(*impl->pager);

  auto catalog = Catalog::Open(*impl->pager);
  if (!catalog.has_value()) {
    return MakeError(catalog.error());
  }
  impl->catalog = std::move(*catalog);
  impl->engine.emplace(*impl->pager, *impl->catalog);
  return Database(std::move(impl));
}

Result<Database> Database::Create(const std::filesystem::path& path,
                                  DatabaseOptions options) {
  return OpenInternal(path, options, /*create_if_missing=*/true);
}

Result<Database> Database::Open(const std::filesystem::path& path,
                                DatabaseOptions options) {
  return OpenInternal(path, options, /*create_if_missing=*/false);
}

Result<ResultSet> Database::Execute(std::string_view sql,
                                    std::span<const Value> parameters) {
  auto statement = impl_->parser.Parse(sql);
  if (!statement.has_value()) {
    return MakeError(statement.error());
  }

  // Transaction control never reaches the execution engine: it has no operator
  // tree, and the manager is the thing that knows what BEGIN means.
  if (const auto* transaction =
          std::get_if<TransactionStatement>(&(*statement)->node)) {
    Status status = Ok();
    switch (transaction->action) {
      case TransactionAction::kBegin:
        status = impl_->transactions->Begin();
        break;
      case TransactionAction::kCommit:
        status = impl_->transactions->Commit();
        break;
      case TransactionAction::kRollback:
        status = impl_->transactions->Rollback();
        break;
    }
    if (!status.has_value()) {
      return MakeError(status.error());
    }
    ResultSet result;
    result.column_names = {"rows_affected"};
    result.rows.push_back(Row{Value::Integer(0)});
    return result;
  }

  // Every other statement is atomic. Outside an explicit BEGIN that means one
  // statement per transaction (autocommit); inside one it joins the caller's.
  ExecutionEngine& engine = *impl_->engine;
  const Statement& parsed = **statement;
  return impl_->transactions->RunAtomically(
      [&engine, &parsed, parameters]() -> Result<ResultSet> {
        return engine.Execute(parsed, parameters);
      });
}

Result<std::string> Database::Explain(std::string_view sql) {
  auto statement = impl_->parser.Parse(sql);
  if (!statement.has_value()) {
    return MakeError(statement.error());
  }
  return impl_->engine->ExplainStatementText(**statement);
}

Status Database::InsertVector(std::string_view table, std::int64_t id,
                              std::span<const float> embedding) {
  auto handle = Table::Open(*impl_->pager, *impl_->catalog, table);
  if (!handle.has_value()) {
    return MakeError(handle.error());
  }
  const TableSchema& schema = handle->schema();

  // Find the single vector column. More than one is ambiguous, and guessing
  // would silently populate the wrong embedding.
  std::optional<std::uint16_t> vector_column;
  for (std::size_t i = 0; i < schema.columns.size(); ++i) {
    if (schema.columns[i].type.type != ValueType::kVector) {
      continue;
    }
    if (vector_column.has_value()) {
      return MakeError(ErrorCode::kInvalidArgument,
                       "table " + std::string(table) +
                           " has more than one vector column; use SQL to say "
                           "which one");
    }
    vector_column = static_cast<std::uint16_t>(i);
  }
  if (!vector_column.has_value()) {
    return MakeError(ErrorCode::kColumnNotFound,
                     "table " + std::string(table) + " has no vector column");
  }

  Row row(schema.columns.size(), Value::Null());
  row[*vector_column] =
      Value::Vector(std::vector<float>(embedding.begin(), embedding.end()));
  const auto primary = schema.primary_key_index();
  if (primary.has_value()) {
    row[*primary] = Value::Integer(id);
  }

  TransactionManager& transactions = *impl_->transactions;
  Table& target = *handle;
  const std::optional<std::int64_t> rowid =
      primary.has_value() ? std::nullopt : std::optional<std::int64_t>(id);
  return transactions.RunAtomically([&target, &row, rowid]() -> Status {
    return target.InsertRow(row, rowid);
  });
}

Result<std::vector<ScoredRow>> Database::VectorTopK(
    std::string_view table, std::string_view column,
    std::span<const float> query, std::size_t k) {
  auto handle = Table::Open(*impl_->pager, *impl_->catalog, table);
  if (!handle.has_value()) {
    return MakeError(handle.error());
  }
  auto resolved = ResolveVectorColumn(*handle, column, query.size());
  if (!resolved.has_value()) {
    return MakeError(resolved.error());
  }
  const auto [column_index, dimension] = *resolved;

  BTree tree = handle->tree();
  auto cursor = tree.SeekFirst();
  if (!cursor.has_value()) {
    return MakeError(cursor.error());
  }

  ExactVectorSearch search(query, k);
  // One scratch buffer reused for every candidate, so scanning the corpus
  // allocates nothing per row (SPEC 6).
  std::vector<float> candidate(dimension);
  while (cursor->valid()) {
    const std::span<const std::byte> record = cursor->value();
    // A row whose embedding is NULL simply has no place in a nearest-neighbour
    // result, so a failed decode here is skipped rather than fatal.
    if (DecodeVectorColumnInto(record, column_index, candidate).has_value()) {
      search.Consider(cursor->key(), candidate);
    }
    if (auto status = cursor->Next(); !status.has_value()) {
      return MakeError(status.error());
    }
  }
  return search.Take();
}

// Resolves a vector column and reports its declared dimension, which is the one
// check both the exact and the approximate path need before touching a row.
Result<std::pair<std::uint16_t, std::uint32_t>> Database::ResolveVectorColumn(
    const Table& handle, std::string_view column,
    std::size_t query_dimension) const {
  const auto index = handle.schema().ColumnIndex(column);
  if (!index.has_value()) {
    return MakeError(ErrorCode::kColumnNotFound,
                     "table " + handle.schema().name + " has no column '" +
                         std::string(column) + "'");
  }
  const ColumnType& type = handle.schema().columns[*index].type;
  if (type.type != ValueType::kVector) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "column '" + std::string(column) + "' is not a vector");
  }
  if (query_dimension != 0 && query_dimension != type.vector_dim) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "query has dimension " + std::to_string(query_dimension) +
                         " but the column is " + type.ToString());
  }
  return std::pair<std::uint16_t, std::uint32_t>{*index, type.vector_dim};
}

Status Database::BuildVectorIndex(std::string_view table,
                                  std::string_view column,
                                  HnswParameters parameters) {
  auto handle = Table::Open(*impl_->pager, *impl_->catalog, table);
  if (!handle.has_value()) {
    return MakeError(handle.error());
  }
  auto resolved = ResolveVectorColumn(*handle, column, 0);
  if (!resolved.has_value()) {
    return MakeError(resolved.error());
  }
  const auto [column_index, dimension] = *resolved;

  BTree tree = handle->tree();
  auto cursor = tree.SeekFirst();
  if (!cursor.has_value()) {
    return MakeError(cursor.error());
  }

  HnswIndex index(dimension, parameters);
  std::vector<float> embedding(dimension);
  while (cursor->valid()) {
    // A row with no embedding has no direction and therefore no place in a
    // nearest-neighbour graph; it is skipped rather than added as a zero
    // vector, which would make it a neighbour of everything.
    if (DecodeVectorColumnInto(cursor->value(), column_index, embedding)
            .has_value()) {
      const std::span<const std::byte> key = cursor->key();
      if (auto status = index.Add(
              std::vector<std::byte>(key.begin(), key.end()), embedding);
          !status.has_value()) {
        return status;
      }
    }
    if (auto status = cursor->Next(); !status.has_value()) {
      return status;
    }
  }

  impl_->vector_indexes.insert_or_assign(VectorIndexKey(table, column),
                                         std::move(index));
  return Ok();
}

bool Database::has_vector_index(std::string_view table,
                                std::string_view column) const {
  return impl_->vector_indexes.contains(VectorIndexKey(table, column));
}

Result<std::vector<ScoredRow>> Database::VectorTopKApprox(
    std::string_view table, std::string_view column,
    std::span<const float> query, std::size_t k, std::size_t ef) {
  const auto entry = impl_->vector_indexes.find(VectorIndexKey(table, column));
  if (entry == impl_->vector_indexes.end()) {
    return MakeError(ErrorCode::kIndexNotFound,
                     "no vector index on " + std::string(table) + "." +
                         std::string(column) + "; call BuildVectorIndex first");
  }
  return entry->second.Search(query, k, ef);
}

bool Database::in_transaction() const noexcept {
  return impl_->transactions->in_transaction();
}

const RecoveryReport& Database::recovery_report() const noexcept {
  return impl_->recovery;
}

void Database::set_crash_point(TransactionManager::CrashPoint point) noexcept {
  impl_->transactions->set_crash_point(point);
}

Status Database::Flush() { return impl_->pager->Flush(); }

Status Database::Close() { return impl_->pager->Close(); }

Pager& Database::pager() { return *impl_->pager; }

Catalog& Database::catalog() { return *impl_->catalog; }

}  // namespace vectorlite
