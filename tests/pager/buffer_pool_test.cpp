#include "pager/buffer_pool.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/encoding.hpp"
#include "common/error.hpp"
#include "common/types.hpp"
#include "pager/file.hpp"
#include "storage/page.hpp"
#include "util/logging.hpp"

namespace vectorlite {
namespace {

class BufferPoolTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() /
           ("vectorlite_bufpool_test_" + std::string(info->name()));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "db";
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  [[nodiscard]] File OpenFile(FileMode mode = FileMode::kOpenOrCreate) const {
    auto file = File::Open(path_, mode);
    EXPECT_TRUE(file.has_value());
    return std::move(*file);
  }

  // Tests assert on behaviour, not log output, so keep the pool quiet.
  [[nodiscard]] static Logger QuietLogger() {
    return Logger(LogLevel::kOff, NullSink());
  }

  // Writes a recognizable byte into a page's payload.
  static void Stamp(PageGuard& guard, std::byte value) {
    MutablePayload(guard.mutable_data())[0] = value;
  }

  [[nodiscard]] static std::byte Peek(const PageGuard& guard) {
    return Payload(guard.data())[0];
  }

  std::filesystem::path dir_;
  std::filesystem::path path_;
};

TEST_F(BufferPoolTest, FetchNewProducesAZeroedInitializedPage) {
  BufferPool pool(OpenFile(), 8, QuietLogger());

  auto guard = pool.FetchNew(PageId{0}, PageType::kMeta);
  ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
  EXPECT_EQ(guard->page_id(), PageId{0});
  EXPECT_EQ(guard->header().page_type, PageType::kMeta);
  EXPECT_TRUE(pool.IsDirty(PageId{0}));
  for (const std::byte b : Payload(guard->data())) {
    EXPECT_EQ(b, std::byte{0});
  }
}

TEST_F(BufferPoolTest, WritesAreVisibleToLaterFetches) {
  BufferPool pool(OpenFile(), 8, QuietLogger());

  {
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    Stamp(*guard, std::byte{0x5A});
  }

  auto again = pool.Fetch(PageId{0});
  ASSERT_TRUE(again.has_value()) << again.error().ToString();
  EXPECT_EQ(Peek(*again), std::byte{0x5A});
  EXPECT_EQ(pool.stats().hits, 1U);
}

TEST_F(BufferPoolTest, ChecksumIsComputedOnFlushNotByCallers) {
  {
    BufferPool pool(OpenFile(), 8, QuietLogger());
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    Stamp(*guard, std::byte{0x11});
    guard->Unpin();
    ASSERT_TRUE(pool.Sync().has_value());
  }

  // Read the raw bytes back and verify them without the pool's help.
  auto file = OpenFile(FileMode::kOpenExisting);
  std::array<std::byte, kPageSize> raw{};
  ASSERT_TRUE(file.ReadAt(0, raw).has_value());
  EXPECT_TRUE(VerifyPage(ConstPageSpan(raw), PageId{0}).has_value());
}

TEST_F(BufferPoolTest, ReadOnlyAccessLeavesThePageClean) {
  BufferPool pool(OpenFile(), 8, QuietLogger());
  {
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
  }
  ASSERT_TRUE(pool.FlushAll().has_value());
  ASSERT_FALSE(pool.IsDirty(PageId{0}));

  auto guard = pool.Fetch(PageId{0});
  ASSERT_TRUE(guard.has_value());
  (void)guard->data();
  EXPECT_FALSE(pool.IsDirty(PageId{0}));

  (void)guard->mutable_data();
  EXPECT_TRUE(pool.IsDirty(PageId{0}));
}

TEST_F(BufferPoolTest, GuardReleasesPinOnDestruction) {
  BufferPool pool(OpenFile(), 8, QuietLogger());
  {
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    EXPECT_EQ(pool.pinned_pages(), 1U);
  }
  EXPECT_EQ(pool.pinned_pages(), 0U);
}

TEST_F(BufferPoolTest, PinsNestAndOnlyTheLastUnpinReleases) {
  BufferPool pool(OpenFile(), 8, QuietLogger());
  auto first = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  ASSERT_TRUE(first.has_value());
  auto second = pool.Fetch(PageId{0});
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(pool.pinned_pages(), 1U);

  second->Unpin();
  EXPECT_EQ(pool.pinned_pages(), 1U);
  first->Unpin();
  EXPECT_EQ(pool.pinned_pages(), 0U);
}

TEST_F(BufferPoolTest, MovedGuardTransfersThePin) {
  BufferPool pool(OpenFile(), 8, QuietLogger());
  auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  ASSERT_TRUE(guard.has_value());

  {
    PageGuard moved = std::move(*guard);
    EXPECT_TRUE(moved.valid());
    EXPECT_FALSE(guard->valid());  // NOLINT(bugprone-use-after-move)
    EXPECT_EQ(pool.pinned_pages(), 1U);
  }
  EXPECT_EQ(pool.pinned_pages(), 0U);
}

TEST_F(BufferPoolTest, UnpinIsIdempotent) {
  BufferPool pool(OpenFile(), 8, QuietLogger());
  auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  ASSERT_TRUE(guard.has_value());
  guard->Unpin();
  guard->Unpin();
  EXPECT_EQ(pool.pinned_pages(), 0U);
}

// The point of a bounded pool: more pages than frames must still work.
TEST_F(BufferPoolTest, EvictsAndReloadsBeyondCapacity) {
  constexpr std::size_t kCapacity = 4;
  constexpr std::uint32_t kPages = 32;
  BufferPool pool(OpenFile(), kCapacity, QuietLogger());

  for (std::uint32_t i = 0; i < kPages; ++i) {
    auto guard = pool.FetchNew(PageId{i}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
    Stamp(*guard, static_cast<std::byte>(i));
  }

  EXPECT_LE(pool.resident_pages(), kCapacity);
  EXPECT_GT(pool.stats().evictions, 0U);

  // Every page must come back with the byte it was stamped with, which only
  // holds if eviction wrote dirty frames out before reusing them.
  for (std::uint32_t i = 0; i < kPages; ++i) {
    auto guard = pool.Fetch(PageId{i});
    ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
    EXPECT_EQ(Peek(*guard), static_cast<std::byte>(i)) << "page " << i;
  }
}

TEST_F(BufferPoolTest, EvictsLeastRecentlyUsedFirst) {
  BufferPool pool(OpenFile(), 2, QuietLogger());
  { ASSERT_TRUE(pool.FetchNew(PageId{0}, PageType::kBTreeLeaf).has_value()); }
  { ASSERT_TRUE(pool.FetchNew(PageId{1}, PageType::kBTreeLeaf).has_value()); }

  // Touch page 0 so page 1 becomes the least recently used.
  { ASSERT_TRUE(pool.Fetch(PageId{0}).has_value()); }
  { ASSERT_TRUE(pool.FetchNew(PageId{2}, PageType::kBTreeLeaf).has_value()); }

  EXPECT_TRUE(pool.IsResident(PageId{0}));
  EXPECT_FALSE(pool.IsResident(PageId{1}));
  EXPECT_TRUE(pool.IsResident(PageId{2}));
}

TEST_F(BufferPoolTest, PinnedPagesAreNeverEvicted) {
  BufferPool pool(OpenFile(), 2, QuietLogger());
  auto pinned = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  ASSERT_TRUE(pinned.has_value());
  { ASSERT_TRUE(pool.FetchNew(PageId{1}, PageType::kBTreeLeaf).has_value()); }
  { ASSERT_TRUE(pool.FetchNew(PageId{2}, PageType::kBTreeLeaf).has_value()); }

  EXPECT_TRUE(pool.IsResident(PageId{0}));
}

// A leaked pin is unrecoverable, so exhaustion must be a clean error rather
// than a crash or a silent overwrite.
TEST_F(BufferPoolTest, ReportsExhaustionWhenEveryFrameIsPinned) {
  BufferPool pool(OpenFile(), 2, QuietLogger());
  auto a = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  auto b = pool.FetchNew(PageId{1}, PageType::kBTreeLeaf);
  ASSERT_TRUE(a.has_value());
  ASSERT_TRUE(b.has_value());

  auto c = pool.FetchNew(PageId{2}, PageType::kBTreeLeaf);
  ASSERT_FALSE(c.has_value());
  EXPECT_EQ(c.error().code(), ErrorCode::kNoSpaceLeft);

  // Releasing a pin makes the pool usable again.
  a->Unpin();
  EXPECT_TRUE(pool.FetchNew(PageId{2}, PageType::kBTreeLeaf).has_value());
}

TEST_F(BufferPoolTest, FetchingAnUnwrittenPageFails) {
  BufferPool pool(OpenFile(), 4, QuietLogger());
  auto guard = pool.Fetch(PageId{5});
  ASSERT_FALSE(guard.has_value());
  EXPECT_EQ(guard.error().code(), ErrorCode::kIoError);
}

TEST_F(BufferPoolTest, FetchingAnInvalidIdFails) {
  BufferPool pool(OpenFile(), 4, QuietLogger());
  auto guard = pool.Fetch(kInvalidPageId);
  ASSERT_FALSE(guard.has_value());
  EXPECT_EQ(guard.error().code(), ErrorCode::kInvalidArgument);
}

// Corruption on disk must surface as a fatal error, not as plausible garbage
// handed to the B+Tree.
TEST_F(BufferPoolTest, DetectsCorruptionOnRead) {
  {
    BufferPool pool(OpenFile(), 4, QuietLogger());
    { ASSERT_TRUE(pool.FetchNew(PageId{0}, PageType::kBTreeLeaf).has_value()); }
    ASSERT_TRUE(pool.Sync().has_value());
  }
  {
    auto file = OpenFile(FileMode::kOpenExisting);
    const std::array<std::byte, 1> flip{std::byte{0xFF}};
    ASSERT_TRUE(file.WriteAt(3000, flip).has_value());
    ASSERT_TRUE(file.Sync().has_value());
  }

  BufferPool pool(OpenFile(FileMode::kOpenExisting), 4, QuietLogger());
  auto guard = pool.Fetch(PageId{0});
  ASSERT_FALSE(guard.has_value());
  EXPECT_EQ(guard.error().code(), ErrorCode::kChecksumMismatch);
}

TEST_F(BufferPoolTest, FailedFetchDoesNotConsumeAFrame) {
  BufferPool pool(OpenFile(), 2, QuietLogger());
  for (int attempt = 0; attempt < 5; ++attempt) {
    EXPECT_FALSE(pool.Fetch(PageId{99}).has_value());
  }
  // All frames must still be available after the failures.
  auto a = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  auto b = pool.FetchNew(PageId{1}, PageType::kBTreeLeaf);
  EXPECT_TRUE(a.has_value());
  EXPECT_TRUE(b.has_value());
}

TEST_F(BufferPoolTest, ReallocatingAResidentPageDiscardsOldContents) {
  BufferPool pool(OpenFile(), 4, QuietLogger());
  {
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    Stamp(*guard, std::byte{0x77});
  }

  auto reused = pool.FetchNew(PageId{0}, PageType::kVector);
  ASSERT_TRUE(reused.has_value());
  EXPECT_EQ(reused->header().page_type, PageType::kVector);
  EXPECT_EQ(Peek(*reused), std::byte{0});
}

TEST_F(BufferPoolTest, ReallocatingAPinnedPageIsAnInvariantViolation) {
  BufferPool pool(OpenFile(), 4, QuietLogger());
  auto pinned = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
  ASSERT_TRUE(pinned.has_value());

  auto again = pool.FetchNew(PageId{0}, PageType::kVector);
  ASSERT_FALSE(again.has_value());
  EXPECT_EQ(again.error().code(), ErrorCode::kInvariantViolation);
}

TEST_F(BufferPoolTest, FlushClearsTheDirtyBit) {
  BufferPool pool(OpenFile(), 4, QuietLogger());
  {
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
  }
  EXPECT_TRUE(pool.IsDirty(PageId{0}));
  ASSERT_TRUE(pool.FlushPage(PageId{0}).has_value());
  EXPECT_FALSE(pool.IsDirty(PageId{0}));

  // A clean page must not be written again.
  const std::uint64_t writes = pool.stats().writes;
  ASSERT_TRUE(pool.FlushAll().has_value());
  EXPECT_EQ(pool.stats().writes, writes);
}

TEST_F(BufferPoolTest, FlushingANonResidentPageSucceeds) {
  BufferPool pool(OpenFile(), 4, QuietLogger());
  EXPECT_TRUE(pool.FlushPage(PageId{42}).has_value());
}

TEST_F(BufferPoolTest, DestructorFlushesDirtyPages) {
  {
    BufferPool pool(OpenFile(), 4, QuietLogger());
    auto guard = pool.FetchNew(PageId{0}, PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    Stamp(*guard, std::byte{0x33});
    // Deliberately no Sync(); the destructor must not drop the write.
  }

  BufferPool reopened(OpenFile(FileMode::kOpenExisting), 4, QuietLogger());
  auto guard = reopened.Fetch(PageId{0});
  ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
  EXPECT_EQ(Peek(*guard), std::byte{0x33});
}

TEST_F(BufferPoolTest, CapacityIsAtLeastOneFrame) {
  BufferPool pool(OpenFile(), 0, QuietLogger());
  EXPECT_GE(pool.capacity(), 1U);
  EXPECT_TRUE(pool.FetchNew(PageId{0}, PageType::kBTreeLeaf).has_value());
}

}  // namespace
}  // namespace vectorlite
