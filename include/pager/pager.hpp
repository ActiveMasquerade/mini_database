// include/pager/pager.hpp
//
// The pager (SPEC 8): page allocation, the free page list, and the database
// header, layered on top of the buffer manager.
//
// SPEC 4.1 makes this the only module permitted to touch the filesystem.
// Everything above it — B+Tree, catalog, WAL, execution — addresses storage
// exclusively as PageIds handed out here.
//
// Database header, stored in the payload of page 0 (SPEC 16), little-endian:
//
//   offset  size  field
//   0       8     magic, "VECTLITE"
//   8       4     format_version
//   12      4     page_size
//   16      4     page_count        total pages in the file, header included
//   20      4     free_list_head    kInvalidPageId when the list is empty
//   24      4     free_page_count
//   28      4     catalog_root      kInvalidPageId until M4 creates it
//   32      4     wal_head          first page of the WAL chain, or
//                                   kInvalidPageId when the log is empty
//                                   (RFC 0005)
//
// A page on the free list stores the next free page's id in the first four
// bytes of its payload, so the list costs no space outside the pages it
// already owns.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/buffer_pool.hpp"
#include "storage/page.hpp"
#include "util/logging.hpp"

namespace vectorlite {

inline constexpr std::uint32_t kFormatVersion = 1;

struct PagerOptions {
  std::size_t buffer_pool_pages = BufferPool::kDefaultCapacityPages;
  // When false, opening a path that does not exist is an error rather than a
  // fresh database.
  bool create_if_missing = true;
  Logger logger{};
};

class Pager {
 public:
  // Returns a unique_ptr rather than a value: the pager keeps the database
  // header pinned for its whole lifetime, and that PageGuard holds a pointer
  // into the buffer pool, so the pager's address must not change.
  [[nodiscard]] static Result<std::unique_ptr<Pager>> Open(
      const std::filesystem::path& path, PagerOptions options = {});

  ~Pager();

  Pager(const Pager&) = delete;
  Pager& operator=(const Pager&) = delete;
  Pager(Pager&&) = delete;
  Pager& operator=(Pager&&) = delete;

  // Pins an existing page. Fails for the invalid id, for ids past the end of
  // the database, and for any page whose checksum or header does not verify.
  [[nodiscard]] Result<PageGuard> Fetch(PageId id);

  // Reuses the head of the free list when there is one, otherwise extends the
  // file. The returned page is zero-filled with a fresh header of `type`, so
  // it never exposes whatever previously occupied that block.
  [[nodiscard]] Result<PageGuard> AllocatePage(PageType type);

  // Pushes the page onto the free list. Fails if it is pinned, already free,
  // out of range, or is the header page.
  [[nodiscard]] Status FreePage(PageId id);

  // Writes every dirty page and fsyncs.
  [[nodiscard]] Status Flush();

  // Flush, then release the file. Idempotent; the destructor calls it
  // best-effort, but only an explicit call can report failure.
  [[nodiscard]] Status Close();

  [[nodiscard]] std::uint32_t page_count() const noexcept {
    return meta_.page_count;
  }
  [[nodiscard]] std::uint32_t free_page_count() const noexcept {
    return meta_.free_page_count;
  }
  // kInvalidPageId until the catalog is created (M4).
  [[nodiscard]] PageId catalog_root() const noexcept {
    return meta_.catalog_root;
  }
  [[nodiscard]] Status SetCatalogRoot(PageId root);

  // Head of the WAL page chain (RFC 0005), kInvalidPageId when the log is
  // empty. The pager stores it because the database header is the only place
  // recovery can find the log before any other subsystem has started.
  [[nodiscard]] PageId wal_head() const noexcept { return meta_.wal_head; }
  [[nodiscard]] Status SetWalHead(PageId head);

  // Writes the header page and fsyncs, without flushing anything else. The WAL
  // needs the chain head durable before its records are meaningful, and
  // flushing every dirty data page at that moment would defeat write-ahead.
  [[nodiscard]] Status SyncMeta();

  [[nodiscard]] const std::filesystem::path& path() const noexcept;
  [[nodiscard]] BufferPool& buffer_pool() noexcept { return pool_; }
  [[nodiscard]] const BufferPool& buffer_pool() const noexcept { return pool_; }

 private:
  struct Meta {
    std::uint32_t format_version = kFormatVersion;
    std::uint32_t page_size = static_cast<std::uint32_t>(kPageSize);
    std::uint32_t page_count = 1;
    PageId free_list_head = kInvalidPageId;
    std::uint32_t free_page_count = 0;
    PageId catalog_root = kInvalidPageId;
    PageId wal_head = kInvalidPageId;
  };

  Pager(File file, const PagerOptions& options);

  [[nodiscard]] Status InitializeNewDatabase();
  [[nodiscard]] Status LoadExistingDatabase(std::uint64_t file_size);
  // Copies meta_ into the pinned header page, marking it dirty.
  void WriteMeta();

  // Declaration order is load-bearing: members are destroyed in reverse, so
  // meta_guard_ releases its pin before ~BufferPool flushes.
  BufferPool pool_;
  Logger logger_;
  PageGuard meta_guard_;
  Meta meta_;
  bool closed_ = false;
};

}  // namespace vectorlite
