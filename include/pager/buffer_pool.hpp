// include/pager/buffer_pool.hpp
//
// The buffer manager (SPEC 9): a fixed set of frames mapping PageId to
// in-memory bytes, each with a pin count and a dirty bit, with LRU
// replacement. SPEC 9 defers the Clock algorithm until M10 profiling shows LRU
// is the bottleneck, so this is LRU and nothing more.
//
// Per the layering in SPEC 3 (Pager -> Buffer Manager -> Database File) the
// pool owns the File and performs the reads and writes; the Pager above it
// adds allocation, the free list, and the database header.
//
// Access is handed out as a PageGuard, which unpins on destruction. A raw
// Pin/Unpin pair would make every early return in the B+Tree a potential frame
// leak, and a leaked pin is unrecoverable: the frame can never be evicted.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/file.hpp"
#include "storage/page.hpp"
#include "util/logging.hpp"

namespace vectorlite {

class BufferPool;

// Move-only handle to a pinned frame. While it is alive the frame cannot be
// evicted; when it dies the pin is released.
class PageGuard {
 public:
  PageGuard() = default;
  ~PageGuard();

  PageGuard(const PageGuard&) = delete;
  PageGuard& operator=(const PageGuard&) = delete;
  PageGuard(PageGuard&& other) noexcept;
  PageGuard& operator=(PageGuard&& other) noexcept;

  [[nodiscard]] bool valid() const noexcept { return pool_ != nullptr; }
  [[nodiscard]] PageId page_id() const noexcept { return page_id_; }

  // Preconditions: valid(). Read-only access leaves the frame clean.
  [[nodiscard]] ConstPageSpan data() const;

  // Preconditions: valid(). Marks the frame dirty, so any access through this
  // costs a write at flush time; prefer data() when only reading.
  [[nodiscard]] PageSpan mutable_data();

  [[nodiscard]] PageHeader header() const { return DecodeHeader(data()); }

  // Releases the pin early. Idempotent; the destructor does the same.
  void Unpin() noexcept;

 private:
  friend class BufferPool;
  PageGuard(BufferPool* pool, std::size_t frame_index, PageId page_id) noexcept;

  BufferPool* pool_ = nullptr;
  std::size_t frame_index_ = 0;
  PageId page_id_{};
};

class BufferPool {
 public:
  // 1024 frames = 4 MiB, enough that the M3 B+Tree tests exercise eviction
  // without the pool becoming the thing under test.
  static constexpr std::size_t kDefaultCapacityPages = 1024;

  struct Statistics {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t writes = 0;
  };

  // `capacity_pages` must be at least 1. The frame array is allocated once and
  // never resized, which is what makes a frame index stable for a PageGuard's
  // lifetime.
  BufferPool(File file, std::size_t capacity_pages, Logger logger = Logger());
  ~BufferPool();

  // Non-movable: outstanding PageGuards hold a `this` pointer, and the Pager
  // keeps the meta page pinned for its whole lifetime. Pager::Open therefore
  // hands back a unique_ptr rather than a value.
  BufferPool(const BufferPool&) = delete;
  BufferPool& operator=(const BufferPool&) = delete;
  BufferPool(BufferPool&&) = delete;
  BufferPool& operator=(BufferPool&&) = delete;

  // Reads the page from disk on a miss and verifies its checksum, id, and type
  // (SPEC 17: a mismatch is fatal).
  [[nodiscard]] Result<PageGuard> Fetch(PageId id);

  // Claims a frame for a page that has just been allocated and therefore has
  // no meaningful on-disk contents yet. Skipping the read matters: reading a
  // page past end-of-file would fail, and reading a recycled page would
  // needlessly pull bytes that are about to be overwritten. The frame is
  // zero-filled, given a fresh header, and marked dirty.
  [[nodiscard]] Result<PageGuard> FetchNew(PageId id, PageType type);

  // Writes the page if dirty; a clean page is a no-op. Does not fsync.
  [[nodiscard]] Status FlushPage(PageId id);
  [[nodiscard]] Status FlushAll();

  // Flush everything, then fsync. This is the ordering the WAL protocol in
  // SPEC 11 depends on, so it lives in one place.
  [[nodiscard]] Status Sync();

  [[nodiscard]] std::size_t capacity() const noexcept { return frames_.size(); }
  // Frames currently holding a page, resident or pinned.
  [[nodiscard]] std::size_t resident_pages() const noexcept {
    return page_table_.size();
  }
  [[nodiscard]] std::size_t pinned_pages() const noexcept;
  [[nodiscard]] bool IsDirty(PageId id) const noexcept;
  [[nodiscard]] bool IsResident(PageId id) const noexcept;
  [[nodiscard]] const Statistics& stats() const noexcept { return stats_; }

  [[nodiscard]] File& file() noexcept { return file_; }
  [[nodiscard]] const File& file() const noexcept { return file_; }

  // Fired when a clean frame is about to become dirty, which is the last
  // moment a page's pre-modification contents exist anywhere. The WAL uses it
  // to capture before-images without every mutation site in the engine having
  // to remember to report itself (RFC 0005).
  using ModifyObserver =
      std::function<void(PageId, std::span<const std::byte>)>;
  // Fired before a dirty frame is written to disk. The WAL uses it to flush
  // the log first, which is what makes the protocol write-*ahead*: without it
  // an evicted uncommitted page could reach disk with no undo record behind
  // it.
  using WriteObserver = std::function<void(PageId)>;

  void set_modify_observer(ModifyObserver observer) {
    modify_observer_ = std::move(observer);
  }
  void set_write_observer(WriteObserver observer) {
    write_observer_ = std::move(observer);
  }
  // Recovery applies page images directly and must not log them, so it detaches
  // both observers for the duration.
  void ClearObservers() noexcept {
    modify_observer_ = nullptr;
    write_observer_ = nullptr;
  }

 private:
  friend class PageGuard;

  struct Frame {
    PageId page_id{};
    std::uint32_t pin_count = 0;
    bool dirty = false;
    std::array<std::byte, kPageSize> data{};
  };

  // Called by PageGuard.
  [[nodiscard]] PageSpan FrameData(std::size_t index) noexcept;
  void MarkDirty(std::size_t index) noexcept;
  void Unpin(std::size_t index) noexcept;

  // Returns a frame index that is free to reuse, evicting (and writing back)
  // the least recently used unpinned frame if necessary.
  [[nodiscard]] Result<std::size_t> AcquireFrame();
  [[nodiscard]] Status WriteFrame(Frame& frame);
  void TouchPinned(std::size_t index) noexcept;

  File file_;
  Logger logger_;
  std::vector<Frame> frames_;
  std::unordered_map<PageId, std::size_t> page_table_;
  // Frames never yet used. Preferred over eviction so a cold pool does not
  // write back garbage.
  std::vector<std::size_t> free_frames_;
  // Unpinned frames, most recently unpinned at the front. Eviction takes from
  // the back.
  std::list<std::size_t> lru_;
  std::unordered_map<std::size_t, std::list<std::size_t>::iterator> lru_pos_;
  Statistics stats_;
  ModifyObserver modify_observer_;
  WriteObserver write_observer_;
};

}  // namespace vectorlite
