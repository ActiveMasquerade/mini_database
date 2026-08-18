#include "pager/buffer_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <utility>

#include "common/result.hpp"
#include "common/types.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

constexpr std::string_view kSubsystem = "buffer_pool";

}  // namespace

// --- PageGuard --------------------------------------------------------------

PageGuard::PageGuard(BufferPool* pool, std::size_t frame_index,
                     PageId page_id) noexcept
    : pool_(pool), frame_index_(frame_index), page_id_(page_id) {}

PageGuard::~PageGuard() { Unpin(); }

PageGuard::PageGuard(PageGuard&& other) noexcept
    : pool_(std::exchange(other.pool_, nullptr)),
      frame_index_(other.frame_index_),
      page_id_(std::exchange(other.page_id_, PageId{})) {}

PageGuard& PageGuard::operator=(PageGuard&& other) noexcept {
  if (this != &other) {
    Unpin();
    pool_ = std::exchange(other.pool_, nullptr);
    frame_index_ = other.frame_index_;
    page_id_ = std::exchange(other.page_id_, PageId{});
  }
  return *this;
}

void PageGuard::Unpin() noexcept {
  if (pool_ != nullptr) {
    pool_->Unpin(frame_index_);
    pool_ = nullptr;
    page_id_ = PageId{};
  }
}

ConstPageSpan PageGuard::data() const {
  return ConstPageSpan(pool_->FrameData(frame_index_));
}

PageSpan PageGuard::mutable_data() {
  pool_->MarkDirty(frame_index_);
  return pool_->FrameData(frame_index_);
}

// --- BufferPool -------------------------------------------------------------

BufferPool::BufferPool(File file, std::size_t capacity_pages, Logger logger)
    : file_(std::move(file)),
      logger_(std::move(logger)),
      frames_(std::max<std::size_t>(capacity_pages, 1)) {
  free_frames_.reserve(frames_.size());
  // Filled back-to-front so the first AcquireFrame() pops frame 0, which keeps
  // frame indices in test failures readable.
  for (std::size_t i = frames_.size(); i > 0; --i) {
    free_frames_.push_back(i - 1);
  }
  page_table_.reserve(frames_.size());
}

BufferPool::~BufferPool() {
  // Best-effort: a destructor cannot report failure, so callers who care about
  // durability must call Sync() (Pager::Close() does). Losing a write here is
  // worth a loud complaint rather than silence.
  const Status status = FlushAll();
  if (!status.has_value()) {
    logger_.Error(kSubsystem, "dropped dirty pages during shutdown: {}",
                  status.error().ToString());
  }
}

PageSpan BufferPool::FrameData(std::size_t index) noexcept {
  return PageSpan(frames_[index].data);
}

void BufferPool::MarkDirty(std::size_t index) noexcept {
  Frame& frame = frames_[index];
  // Only the clean-to-dirty transition is interesting: the observer wants the
  // page as it was before this round of modifications, and a frame that is
  // already dirty no longer holds it (RFC 0005).
  if (!frame.dirty && modify_observer_ != nullptr) {
    modify_observer_(frame.page_id, frame.data);
  }
  frame.dirty = true;
}

void BufferPool::TouchPinned(std::size_t index) noexcept {
  // A pinned frame is not eviction-eligible, so it leaves the LRU list
  // entirely and rejoins it on the last unpin.
  const auto it = lru_pos_.find(index);
  if (it != lru_pos_.end()) {
    lru_.erase(it->second);
    lru_pos_.erase(it);
  }
}

void BufferPool::Unpin(std::size_t index) noexcept {
  Frame& frame = frames_[index];
  if (frame.pin_count == 0) {
    return;
  }
  --frame.pin_count;
  if (frame.pin_count == 0) {
    lru_.push_front(index);
    lru_pos_[index] = lru_.begin();
  }
}

std::size_t BufferPool::pinned_pages() const noexcept {
  return static_cast<std::size_t>(std::ranges::count_if(
      frames_, [](const Frame& frame) { return frame.pin_count > 0; }));
}

bool BufferPool::IsResident(PageId id) const noexcept {
  return page_table_.contains(id);
}

bool BufferPool::IsDirty(PageId id) const noexcept {
  const auto it = page_table_.find(id);
  return it != page_table_.end() && frames_[it->second].dirty;
}

Status BufferPool::WriteFrame(Frame& frame) {
  if (!frame.dirty) {
    return Ok();
  }
  // Write-ahead: the log must reach disk before the page it describes does.
  if (write_observer_ != nullptr) {
    write_observer_(frame.page_id);
  }
  // Sealing here, at the single point where a page leaves memory, is what lets
  // every other layer mutate payload bytes without thinking about checksums.
  SealPage(PageSpan(frame.data));
  const Status status = file_.WriteAt(PageOffset(frame.page_id), frame.data);
  if (!status.has_value()) {
    return status;
  }
  frame.dirty = false;
  ++stats_.writes;
  return Ok();
}

Result<std::size_t> BufferPool::AcquireFrame() {
  if (!free_frames_.empty()) {
    const std::size_t index = free_frames_.back();
    free_frames_.pop_back();
    return index;
  }

  if (lru_.empty()) {
    return MakeError(ErrorCode::kNoSpaceLeft,
                     "buffer pool exhausted: all " +
                         std::to_string(frames_.size()) + " frames are pinned");
  }

  const std::size_t victim = lru_.back();
  Frame& frame = frames_[victim];
  const Status status = WriteFrame(frame);
  if (!status.has_value()) {
    // Leave the victim in place: dropping it would lose the dirty page.
    return MakeError(status.error());
  }

  lru_.pop_back();
  lru_pos_.erase(victim);
  page_table_.erase(frame.page_id);
  ++stats_.evictions;
  logger_.Trace(kSubsystem, "evicted page {} from frame {}",
                frame.page_id.value, victim);
  return victim;
}

Result<PageGuard> BufferPool::Fetch(PageId id) {
  if (!id.IsValid()) {
    return MakeError(ErrorCode::kInvalidArgument, "fetch of invalid page id");
  }

  if (const auto it = page_table_.find(id); it != page_table_.end()) {
    const std::size_t index = it->second;
    TouchPinned(index);
    ++frames_[index].pin_count;
    ++stats_.hits;
    return PageGuard(this, index, id);
  }

  ++stats_.misses;
  auto index = AcquireFrame();
  if (!index.has_value()) {
    return MakeError(index.error());
  }

  Frame& frame = frames_[*index];
  const Status read = file_.ReadAt(PageOffset(id), frame.data);
  if (!read.has_value()) {
    free_frames_.push_back(*index);
    return MakeError(read.error());
  }

  const Status verified = VerifyPage(ConstPageSpan(frame.data), id);
  if (!verified.has_value()) {
    free_frames_.push_back(*index);
    logger_.Error(kSubsystem, "page {} failed verification: {}", id.value,
                  verified.error().ToString());
    return MakeError(verified.error());
  }

  frame.page_id = id;
  frame.dirty = false;
  frame.pin_count = 1;
  page_table_[id] = *index;
  return PageGuard(this, *index, id);
}

Result<PageGuard> BufferPool::FetchNew(PageId id, PageType type) {
  if (!id.IsValid()) {
    return MakeError(ErrorCode::kInvalidArgument,
                     "allocation of invalid page id");
  }

  // A page being (re)allocated may still be resident from a previous life. Its
  // old contents are dead, so reinitialize the frame in place rather than
  // handing back stale bytes.
  if (const auto it = page_table_.find(id); it != page_table_.end()) {
    const std::size_t index = it->second;
    Frame& frame = frames_[index];
    if (frame.pin_count > 0) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(id.value) +
                           " is pinned but is being allocated");
    }
    TouchPinned(index);
    // Through MarkDirty, and before the page is reinitialized, so the WAL sees
    // the bytes this page held before the allocation claimed it. A freshly
    // allocated page is a modification like any other: leaving it out of the
    // log would make it invisible to both redo and undo, which is exactly what
    // an unrecoverable page looks like.
    MarkDirty(index);
    InitializePage(PageSpan(frame.data), id, type);
    frame.pin_count = 1;
    ++stats_.hits;
    return PageGuard(this, index, id);
  }

  auto index = AcquireFrame();
  if (!index.has_value()) {
    return MakeError(index.error());
  }

  Frame& frame = frames_[*index];
  // page_id first: MarkDirty reports the frame's page to the observer, and an
  // unclaimed frame still names whatever previously lived in it.
  frame.page_id = id;
  MarkDirty(*index);
  InitializePage(PageSpan(frame.data), id, type);
  frame.pin_count = 1;
  page_table_[id] = *index;
  return PageGuard(this, *index, id);
}

Status BufferPool::FlushPage(PageId id) {
  const auto it = page_table_.find(id);
  if (it == page_table_.end()) {
    return Ok();
  }
  return WriteFrame(frames_[it->second]);
}

Status BufferPool::FlushAll() {
  // Ascending page order turns a scattered set of dirty pages into a mostly
  // sequential write pattern.
  std::vector<PageId> dirty;
  dirty.reserve(page_table_.size());
  for (const auto& [id, index] : page_table_) {
    if (frames_[index].dirty) {
      dirty.push_back(id);
    }
  }
  std::ranges::sort(
      dirty, [](PageId lhs, PageId rhs) { return lhs.value < rhs.value; });

  for (const PageId id : dirty) {
    const Status status = WriteFrame(frames_[page_table_[id]]);
    if (!status.has_value()) {
      return status;
    }
  }
  return Ok();
}

Status BufferPool::Sync() {
  const Status flushed = FlushAll();
  if (!flushed.has_value()) {
    return flushed;
  }
  return file_.Sync();
}

}  // namespace vectorlite
