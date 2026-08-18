#include "pager/pager.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "common/encoding.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/buffer_pool.hpp"
#include "pager/file.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

constexpr std::string_view kSubsystem = "pager";

constexpr std::string_view kMagic = "VECTLITE";
constexpr std::size_t kMagicSize = 8;

// Offsets within the header page's payload; see the table in pager.hpp.
constexpr std::size_t kOffMagic = 0;
constexpr std::size_t kOffFormatVersion = 8;
constexpr std::size_t kOffPageSize = 12;
constexpr std::size_t kOffPageCount = 16;
constexpr std::size_t kOffFreeListHead = 20;
constexpr std::size_t kOffFreePageCount = 24;
constexpr std::size_t kOffCatalogRoot = 28;
constexpr std::size_t kOffWalHead = 32;

// A free page stores its successor in the first four bytes of its payload.
constexpr std::size_t kOffNextFreePage = 0;

bool MagicMatches(ConstPayloadSpan payload) {
  for (std::size_t i = 0; i < kMagicSize; ++i) {
    if (std::to_integer<char>(payload[kOffMagic + i]) != kMagic[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace

Pager::Pager(File file, const PagerOptions& options)
    : pool_(std::move(file), options.buffer_pool_pages, options.logger),
      logger_(options.logger) {}

Pager::~Pager() {
  const Status status = Close();
  if (!status.has_value()) {
    logger_.Error(kSubsystem, "close failed during shutdown: {}",
                  status.error().ToString());
  }
}

Result<std::unique_ptr<Pager>> Pager::Open(const std::filesystem::path& path,
                                           PagerOptions options) {
  const FileMode mode = options.create_if_missing ? FileMode::kOpenOrCreate
                                                  : FileMode::kOpenExisting;
  auto file = File::Open(path, mode);
  if (!file.has_value()) {
    return MakeError(file.error());
  }

  auto file_size = file->Size();
  if (!file_size.has_value()) {
    return MakeError(file_size.error());
  }

  // A file whose length is not a whole number of pages was truncated mid-write
  // or is not a VectorLite database at all.
  if (*file_size % kPageSize != 0) {
    return MakeError(ErrorCode::kCorruptPage,
                     "database '" + path.string() + "' is " +
                         std::to_string(*file_size) +
                         " bytes, not a multiple of the " +
                         std::to_string(kPageSize) + "-byte page size");
  }

  auto pager = std::unique_ptr<Pager>(new Pager(std::move(*file), options));
  const Status status = (*file_size == 0)
                            ? pager->InitializeNewDatabase()
                            : pager->LoadExistingDatabase(*file_size);
  if (!status.has_value()) {
    return MakeError(status.error());
  }
  return pager;
}

Status Pager::InitializeNewDatabase() {
  auto guard = pool_.FetchNew(kMetaPageId, PageType::kMeta);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  meta_guard_ = std::move(*guard);
  meta_ = Meta{};
  WriteMeta();

  // Sync immediately so a crash right after Open() leaves a valid empty
  // database rather than a zero-length file that the next Open() would happily
  // reinitialize.
  const Status synced = pool_.Sync();
  if (!synced.has_value()) {
    return synced;
  }
  logger_.Debug(kSubsystem, "initialized new database at '{}'",
                pool_.file().path().string());
  return Ok();
}

Status Pager::LoadExistingDatabase(std::uint64_t file_size) {
  auto guard = pool_.Fetch(kMetaPageId);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  meta_guard_ = std::move(*guard);

  const ConstPayloadSpan payload = Payload(meta_guard_.data());
  if (!MagicMatches(payload)) {
    return MakeError(ErrorCode::kCorruptPage,
                     "'" + pool_.file().path().string() +
                         "' is not a VectorLite database (bad magic)");
  }

  Meta meta;
  meta.format_version = LoadU32LE(payload, kOffFormatVersion);
  meta.page_size = LoadU32LE(payload, kOffPageSize);
  meta.page_count = LoadU32LE(payload, kOffPageCount);
  meta.free_list_head = PageId{LoadU32LE(payload, kOffFreeListHead)};
  meta.free_page_count = LoadU32LE(payload, kOffFreePageCount);
  meta.catalog_root = PageId{LoadU32LE(payload, kOffCatalogRoot)};
  meta.wal_head = PageId{LoadU32LE(payload, kOffWalHead)};

  if (meta.format_version != kFormatVersion) {
    return MakeError(ErrorCode::kCorruptPage,
                     "unsupported format version " +
                         std::to_string(meta.format_version) + ", expected " +
                         std::to_string(kFormatVersion));
  }
  if (meta.page_size != kPageSize) {
    return MakeError(ErrorCode::kCorruptPage,
                     "database page size " + std::to_string(meta.page_size) +
                         " does not match the built-in " +
                         std::to_string(kPageSize));
  }

  const std::uint64_t pages_on_disk = file_size / kPageSize;
  if (meta.page_count == 0 || meta.page_count > pages_on_disk) {
    return MakeError(ErrorCode::kCorruptPage,
                     "header claims " + std::to_string(meta.page_count) +
                         " pages but the file holds " +
                         std::to_string(pages_on_disk));
  }

  meta_ = meta;
  logger_.Debug(kSubsystem, "opened database with {} pages ({} free)",
                meta_.page_count, meta_.free_page_count);
  return Ok();
}

void Pager::WriteMeta() {
  const PayloadSpan payload = MutablePayload(meta_guard_.mutable_data());
  for (std::size_t i = 0; i < kMagicSize; ++i) {
    payload[kOffMagic + i] = static_cast<std::byte>(kMagic[i]);
  }
  StoreU32LE(payload, kOffFormatVersion, meta_.format_version);
  StoreU32LE(payload, kOffPageSize, meta_.page_size);
  StoreU32LE(payload, kOffPageCount, meta_.page_count);
  StoreU32LE(payload, kOffFreeListHead, meta_.free_list_head.value);
  StoreU32LE(payload, kOffFreePageCount, meta_.free_page_count);
  StoreU32LE(payload, kOffCatalogRoot, meta_.catalog_root.value);
  StoreU32LE(payload, kOffWalHead, meta_.wal_head.value);
}

Result<PageGuard> Pager::Fetch(PageId id) {
  if (!id.IsValid()) {
    return MakeError(ErrorCode::kInvalidArgument, "fetch of invalid page id");
  }
  if (id.value >= meta_.page_count) {
    return MakeError(ErrorCode::kOutOfRange,
                     "page " + std::to_string(id.value) +
                         " is past the end of the database (" +
                         std::to_string(meta_.page_count) + " pages)");
  }
  return pool_.Fetch(id);
}

Result<PageGuard> Pager::AllocatePage(PageType type) {
  if (type == PageType::kFree) {
    return MakeError(ErrorCode::kInvalidArgument,
                     "cannot allocate a page as Free");
  }

  if (meta_.free_list_head.IsValid()) {
    const PageId reused = meta_.free_list_head;

    // Read the successor before the page is reinitialized, which destroys it.
    PageId next = kInvalidPageId;
    {
      auto guard = pool_.Fetch(reused);
      if (!guard.has_value()) {
        return MakeError(guard.error());
      }
      const PageHeader header = guard->header();
      if (header.page_type != PageType::kFree) {
        return MakeError(ErrorCode::kInvariantViolation,
                         "free list head page " + std::to_string(reused.value) +
                             " has type " +
                             std::string(PageTypeName(header.page_type)));
      }
      next = PageId{LoadU32LE(Payload(guard->data()), kOffNextFreePage)};
    }

    auto guard = pool_.FetchNew(reused, type);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    meta_.free_list_head = next;
    --meta_.free_page_count;
    WriteMeta();
    logger_.Trace(kSubsystem, "reused free page {} as {}", reused.value,
                  PageTypeName(type));
    return guard;
  }

  const PageId fresh{meta_.page_count};
  auto guard = pool_.FetchNew(fresh, type);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  ++meta_.page_count;
  WriteMeta();
  logger_.Trace(kSubsystem, "extended database with page {} as {}", fresh.value,
                PageTypeName(type));
  return guard;
}

Status Pager::FreePage(PageId id) {
  if (!id.IsValid()) {
    return MakeError(ErrorCode::kInvalidArgument, "free of invalid page id");
  }
  if (id == kMetaPageId) {
    return MakeError(ErrorCode::kInvalidArgument,
                     "the database header page cannot be freed");
  }
  if (id.value >= meta_.page_count) {
    return MakeError(ErrorCode::kOutOfRange,
                     "page " + std::to_string(id.value) +
                         " is past the end of the database (" +
                         std::to_string(meta_.page_count) + " pages)");
  }

  // Double-freeing would splice the list onto itself and produce a cycle, so
  // check the current type before touching anything.
  {
    auto guard = pool_.Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    if (guard->header().page_type == PageType::kFree) {
      return MakeError(
          ErrorCode::kInvariantViolation,
          "page " + std::to_string(id.value) + " is already on the free list");
    }
  }

  auto guard = pool_.FetchNew(id, PageType::kFree);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  StoreU32LE(MutablePayload(guard->mutable_data()), kOffNextFreePage,
             meta_.free_list_head.value);

  meta_.free_list_head = id;
  ++meta_.free_page_count;
  WriteMeta();
  logger_.Trace(kSubsystem, "freed page {}", id.value);
  return Ok();
}

Status Pager::SetCatalogRoot(PageId root) {
  if (root.IsValid() && root.value >= meta_.page_count) {
    return MakeError(ErrorCode::kOutOfRange,
                     "catalog root " + std::to_string(root.value) +
                         " is past the end of the database");
  }
  meta_.catalog_root = root;
  WriteMeta();
  return Ok();
}

Status Pager::SetWalHead(PageId head) {
  if (head.IsValid() && head.value >= meta_.page_count) {
    return MakeError(ErrorCode::kOutOfRange,
                     "WAL head " + std::to_string(head.value) +
                         " is past the end of the database");
  }
  meta_.wal_head = head;
  WriteMeta();
  return Ok();
}

Status Pager::SyncMeta() {
  if (const Status status = pool_.FlushPage(kMetaPageId); !status.has_value()) {
    return status;
  }
  return pool_.file().Sync();
}

Status Pager::Flush() {
  if (closed_) {
    return MakeError(ErrorCode::kIoError, "flush on closed pager");
  }
  return pool_.Sync();
}

Status Pager::Close() {
  if (closed_) {
    return Ok();
  }
  closed_ = true;

  const Status flushed = pool_.Sync();
  // Release the header pin either way, so the file can be closed cleanly even
  // when the flush failed.
  meta_guard_.Unpin();
  const Status closed = pool_.file().Close();

  if (!flushed.has_value()) {
    return flushed;
  }
  return closed;
}

const std::filesystem::path& Pager::path() const noexcept {
  return pool_.file().path();
}

}  // namespace vectorlite
