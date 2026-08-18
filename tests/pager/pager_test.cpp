#include "pager/pager.hpp"

#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/encoding.hpp"
#include "common/error.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/buffer_pool.hpp"
#include "pager/file.hpp"
#include "storage/page.hpp"
#include "util/logging.hpp"

#include <sys/wait.h>

namespace vectorlite {
namespace {

class PagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() /
           ("vectorlite_pager_test_" + std::string(info->name()));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "vectorlite.db";
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  [[nodiscard]] PagerOptions Options(std::size_t pool_pages = 16) const {
    PagerOptions options;
    options.buffer_pool_pages = pool_pages;
    options.logger = Logger(LogLevel::kOff, NullSink());
    return options;
  }

  [[nodiscard]] std::unique_ptr<Pager> OpenPager(std::size_t pool_pages = 16) {
    auto pager = Pager::Open(path_, Options(pool_pages));
    EXPECT_TRUE(pager.has_value())
        << (pager.has_value() ? "" : pager.error().ToString());
    return pager.has_value() ? std::move(*pager) : nullptr;
  }

  static void Stamp(PageGuard& guard, std::byte value) {
    MutablePayload(guard.mutable_data())[0] = value;
  }

  [[nodiscard]] static std::byte Peek(const PageGuard& guard) {
    return Payload(guard.data())[0];
  }

  std::filesystem::path dir_;
  std::filesystem::path path_;
};

// --- Open / header ---------------------------------------------------------

TEST_F(PagerTest, CreatesADatabaseWithOnlyTheHeaderPage) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  EXPECT_EQ(pager->page_count(), 1U);
  EXPECT_EQ(pager->free_page_count(), 0U);
  EXPECT_FALSE(pager->catalog_root().IsValid());
  EXPECT_EQ(std::filesystem::file_size(path_), kPageSize);
}

TEST_F(PagerTest, HeaderPageIsTypedAndVerifiable) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  auto meta = pager->Fetch(kMetaPageId);
  ASSERT_TRUE(meta.has_value()) << meta.error().ToString();
  EXPECT_EQ(meta->header().page_type, PageType::kMeta);
}

TEST_F(PagerTest, RefusesToCreateWhenCreateIfMissingIsFalse) {
  PagerOptions options = Options();
  options.create_if_missing = false;

  auto pager = Pager::Open(path_, options);
  ASSERT_FALSE(pager.has_value());
  EXPECT_EQ(pager.error().code(), ErrorCode::kIoError);
  EXPECT_FALSE(std::filesystem::exists(path_));
}

TEST_F(PagerTest, RejectsAFileThatIsNotAWholeNumberOfPages) {
  {
    auto file = File::Open(path_, FileMode::kCreateNew);
    ASSERT_TRUE(file.has_value());
    const std::array<std::byte, 100> junk{};
    ASSERT_TRUE(file->WriteAt(0, junk).has_value());
  }

  auto pager = Pager::Open(path_, Options());
  ASSERT_FALSE(pager.has_value());
  EXPECT_EQ(pager.error().code(), ErrorCode::kCorruptPage);
}

TEST_F(PagerTest, RejectsAFileThatIsNotAVectorLiteDatabase) {
  {
    // A page-sized file whose checksum happens to be right but whose magic is
    // absent: a foreign format, not a corrupt VectorLite file.
    std::array<std::byte, kPageSize> page{};
    InitializePage(PageSpan(page), kMetaPageId, PageType::kMeta);
    SealPage(PageSpan(page));
    auto file = File::Open(path_, FileMode::kCreateNew);
    ASSERT_TRUE(file.has_value());
    ASSERT_TRUE(file->WriteAt(0, page).has_value());
  }

  auto pager = Pager::Open(path_, Options());
  ASSERT_FALSE(pager.has_value());
  EXPECT_EQ(pager.error().code(), ErrorCode::kCorruptPage);
  EXPECT_NE(pager.error().message().find("magic"), std::string::npos);
}

TEST_F(PagerTest, RejectsAHeaderClaimingMorePagesThanTheFileHolds) {
  {
    auto pager = OpenPager();
    ASSERT_NE(pager, nullptr);
    ASSERT_TRUE(pager->Close().has_value());
  }
  {
    // Rewrite the header page with an inflated page_count and a valid
    // checksum, which is exactly what a truncated file would look like if the
    // checksum alone were trusted.
    auto file = File::Open(path_, FileMode::kOpenExisting);
    ASSERT_TRUE(file.has_value());
    std::array<std::byte, kPageSize> page{};
    ASSERT_TRUE(file->ReadAt(0, page).has_value());
    StoreU32LE(MutablePayload(PageSpan(page)), 16, 999);
    SealPage(PageSpan(page));
    ASSERT_TRUE(file->WriteAt(0, page).has_value());
  }

  auto pager = Pager::Open(path_, Options());
  ASSERT_FALSE(pager.has_value());
  EXPECT_EQ(pager.error().code(), ErrorCode::kCorruptPage);
}

// --- Allocation ------------------------------------------------------------

TEST_F(PagerTest, AllocatesSequentialPagesAfterTheHeader) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  for (std::uint32_t expected = 1; expected <= 5; ++expected) {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
    EXPECT_EQ(guard->page_id(), PageId{expected});
    EXPECT_EQ(guard->header().page_type, PageType::kBTreeLeaf);
  }
  EXPECT_EQ(pager->page_count(), 6U);
}

TEST_F(PagerTest, RefusesToAllocateAPageAsFree) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  auto guard = pager->AllocatePage(PageType::kFree);
  ASSERT_FALSE(guard.has_value());
  EXPECT_EQ(guard.error().code(), ErrorCode::kInvalidArgument);
}

TEST_F(PagerTest, RejectsFetchPastEndOfDatabase) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  auto guard = pager->Fetch(PageId{7});
  ASSERT_FALSE(guard.has_value());
  EXPECT_EQ(guard.error().code(), ErrorCode::kOutOfRange);
}

TEST_F(PagerTest, RejectsFetchOfTheInvalidPageId) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  EXPECT_EQ(pager->Fetch(kInvalidPageId).error().code(),
            ErrorCode::kInvalidArgument);
}

// A pool far smaller than the working set must not change any observable
// result, only the number of reads and writes.
TEST_F(PagerTest, AllocatesFarMorePagesThanTheBufferPoolHolds) {
  constexpr std::uint32_t kPages = 200;
  auto pager = OpenPager(/*pool_pages=*/4);
  ASSERT_NE(pager, nullptr);

  for (std::uint32_t i = 0; i < kPages; ++i) {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
    Stamp(*guard, static_cast<std::byte>(i % 251));
  }
  ASSERT_TRUE(pager->Flush().has_value());

  for (std::uint32_t i = 0; i < kPages; ++i) {
    auto guard = pager->Fetch(PageId{i + 1});
    ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
    EXPECT_EQ(Peek(*guard), static_cast<std::byte>(i % 251)) << "page " << i;
  }
}

// --- Free list -------------------------------------------------------------

TEST_F(PagerTest, FreedPagesAreReusedInsteadOfGrowingTheFile) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  PageId first{};
  {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    first = guard->page_id();
  }
  const std::uint32_t page_count = pager->page_count();

  ASSERT_TRUE(pager->FreePage(first).has_value());
  EXPECT_EQ(pager->free_page_count(), 1U);

  auto reused = pager->AllocatePage(PageType::kVector);
  ASSERT_TRUE(reused.has_value()) << reused.error().ToString();
  EXPECT_EQ(reused->page_id(), first);
  EXPECT_EQ(reused->header().page_type, PageType::kVector);
  EXPECT_EQ(pager->page_count(), page_count);
  EXPECT_EQ(pager->free_page_count(), 0U);
}

TEST_F(PagerTest, ReusedPageDoesNotLeakItsPreviousContents) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  PageId id{};
  {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    id = guard->page_id();
    Stamp(*guard, std::byte{0xDE});
  }
  ASSERT_TRUE(pager->FreePage(id).has_value());

  auto reused = pager->AllocatePage(PageType::kBTreeLeaf);
  ASSERT_TRUE(reused.has_value());
  ASSERT_EQ(reused->page_id(), id);
  for (const std::byte b : Payload(reused->data())) {
    EXPECT_EQ(b, std::byte{0});
  }
}

TEST_F(PagerTest, FreeListIsLastInFirstOut) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  std::vector<PageId> ids;
  for (int i = 0; i < 3; ++i) {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    ids.push_back(guard->page_id());
  }
  for (const PageId id : ids) {
    ASSERT_TRUE(pager->FreePage(id).has_value()) << id.value;
  }
  EXPECT_EQ(pager->free_page_count(), 3U);

  for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    EXPECT_EQ(guard->page_id(), *it);
  }
  EXPECT_EQ(pager->free_page_count(), 0U);
}

TEST_F(PagerTest, RefusesToFreeTheHeaderPage) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  const Status status = pager->FreePage(kMetaPageId);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kInvalidArgument);
}

TEST_F(PagerTest, RefusesToFreeAPagePastTheEndOfTheDatabase) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  EXPECT_EQ(pager->FreePage(PageId{99}).error().code(), ErrorCode::kOutOfRange);
}

// Double-freeing would splice the list onto itself and produce a cycle that
// silently corrupts every later allocation.
TEST_F(PagerTest, RefusesToFreeTheSamePageTwice) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  PageId id{};
  {
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    id = guard->page_id();
  }
  ASSERT_TRUE(pager->FreePage(id).has_value());

  const Status second = pager->FreePage(id);
  ASSERT_FALSE(second.has_value());
  EXPECT_EQ(second.error().code(), ErrorCode::kInvariantViolation);
  EXPECT_EQ(pager->free_page_count(), 1U);
}

TEST_F(PagerTest, RefusesToFreeAPinnedPage) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
  ASSERT_TRUE(guard.has_value());

  const Status status = pager->FreePage(guard->page_id());
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kInvariantViolation);
}

// --- Persistence -----------------------------------------------------------

TEST_F(PagerTest, PageContentsSurviveCloseAndReopen) {
  PageId id{};
  {
    auto pager = OpenPager();
    ASSERT_NE(pager, nullptr);
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    id = guard->page_id();
    Stamp(*guard, std::byte{0xA7});
    guard->Unpin();
    ASSERT_TRUE(pager->Close().has_value());
  }

  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  auto guard = pager->Fetch(id);
  ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
  EXPECT_EQ(Peek(*guard), std::byte{0xA7});
}

TEST_F(PagerTest, HeaderStateSurvivesReopen) {
  {
    auto pager = OpenPager();
    ASSERT_NE(pager, nullptr);
    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE(pager->AllocatePage(PageType::kBTreeLeaf).has_value());
    }
    ASSERT_TRUE(pager->FreePage(PageId{2}).has_value());
    ASSERT_TRUE(pager->SetCatalogRoot(PageId{1}).has_value());
    ASSERT_TRUE(pager->Close().has_value());
  }

  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  EXPECT_EQ(pager->page_count(), 5U);
  EXPECT_EQ(pager->free_page_count(), 1U);
  EXPECT_EQ(pager->catalog_root(), PageId{1});

  // The free list itself, not just the count, must have survived.
  auto reused = pager->AllocatePage(PageType::kBTreeLeaf);
  ASSERT_TRUE(reused.has_value());
  EXPECT_EQ(reused->page_id(), PageId{2});
}

TEST_F(PagerTest, DestructorPersistsWithoutAnExplicitClose) {
  PageId id{};
  {
    auto pager = OpenPager();
    ASSERT_NE(pager, nullptr);
    auto guard = pager->AllocatePage(PageType::kBTreeLeaf);
    ASSERT_TRUE(guard.has_value());
    id = guard->page_id();
    Stamp(*guard, std::byte{0x5C});
    // No Close(), no Flush(): destruction alone must not lose the write.
  }

  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  auto guard = pager->Fetch(id);
  ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
  EXPECT_EQ(Peek(*guard), std::byte{0x5C});
}

// The M2 exit criterion in SPEC 20: "a written page survives process restart".
// A close-and-reopen in one process cannot show that, because a page could sit
// in the buffer pool the whole time. Writing from a genuinely separate process
// forces the bytes through the filesystem.
TEST_F(PagerTest, WrittenPageSurvivesProcessRestart) {
  const pid_t pid = fork();
  ASSERT_NE(pid, -1) << "fork failed";

  if (pid == 0) {
    // Child: write the database, then leave without running any of the test
    // framework's teardown.
    int exit_code = 0;
    {
      auto pager = Pager::Open(path_, Options());
      if (!pager.has_value()) {
        _exit(10);
      }
      auto guard = (*pager)->AllocatePage(PageType::kBTreeLeaf);
      if (!guard.has_value()) {
        _exit(11);
      }
      MutablePayload(guard->mutable_data())[0] = std::byte{0x99};
      guard->Unpin();
      if (!(*pager)->Close().has_value()) {
        exit_code = 12;
      }
    }
    _exit(exit_code);
  }

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status)) << "writer process did not exit normally";
  ASSERT_EQ(WEXITSTATUS(status), 0) << "writer process failed";

  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  EXPECT_EQ(pager->page_count(), 2U);
  auto guard = pager->Fetch(PageId{1});
  ASSERT_TRUE(guard.has_value()) << guard.error().ToString();
  EXPECT_EQ(Peek(*guard), std::byte{0x99});
}

// --- Catalog root ----------------------------------------------------------

TEST_F(PagerTest, RejectsACatalogRootPastTheEndOfTheDatabase) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  EXPECT_EQ(pager->SetCatalogRoot(PageId{42}).error().code(),
            ErrorCode::kOutOfRange);
}

TEST_F(PagerTest, CatalogRootCanBeCleared) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);
  ASSERT_TRUE(pager->AllocatePage(PageType::kCatalog).has_value());
  ASSERT_TRUE(pager->SetCatalogRoot(PageId{1}).has_value());
  ASSERT_TRUE(pager->SetCatalogRoot(kInvalidPageId).has_value());
  EXPECT_FALSE(pager->catalog_root().IsValid());
}

// --- Lifecycle -------------------------------------------------------------

TEST_F(PagerTest, CloseIsIdempotentAndFlushAfterCloseFails) {
  auto pager = OpenPager();
  ASSERT_NE(pager, nullptr);

  EXPECT_TRUE(pager->Close().has_value());
  EXPECT_TRUE(pager->Close().has_value());
  EXPECT_FALSE(pager->Flush().has_value());
}

}  // namespace
}  // namespace vectorlite
