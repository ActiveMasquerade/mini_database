#include "pager/file.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/error.hpp"
#include "common/result.hpp"

namespace vectorlite {
namespace {

std::vector<std::byte> Bytes(std::string_view text) {
  std::vector<std::byte> out;
  out.reserve(text.size());
  for (const char c : text) {
    out.push_back(static_cast<std::byte>(c));
  }
  return out;
}

std::string ToString(std::span<const std::byte> bytes) {
  std::string out;
  out.reserve(bytes.size());
  for (const std::byte b : bytes) {
    out.push_back(static_cast<char>(b));
  }
  return out;
}

// Each test gets its own directory under the system temp dir, removed on
// teardown so a failed run cannot poison the next one.
class FileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() /
           ("vectorlite_file_test_" + std::string(info->name()));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  [[nodiscard]] std::filesystem::path PathFor(std::string_view name) const {
    return dir_ / name;
  }

  std::filesystem::path dir_;
};

TEST_F(FileTest, CreateNewSucceedsThenRefusesExistingPath) {
  const auto path = PathFor("db");

  auto created = File::Open(path, FileMode::kCreateNew);
  ASSERT_TRUE(created.has_value()) << created.error().ToString();
  EXPECT_TRUE(created->is_open());
  EXPECT_EQ(created->path(), path);

  auto again = File::Open(path, FileMode::kCreateNew);
  ASSERT_FALSE(again.has_value());
  EXPECT_EQ(again.error().code(), ErrorCode::kIoError);
}

TEST_F(FileTest, OpenExistingFailsWhenAbsent) {
  auto result = File::Open(PathFor("missing"), FileMode::kOpenExisting);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), ErrorCode::kIoError);
  // The message must name the path; a bare "cannot open" is useless in a log.
  EXPECT_NE(result.error().message().find("missing"), std::string::npos);
}

TEST_F(FileTest, OpenOrCreateWorksBothWays) {
  const auto path = PathFor("db");

  auto first = File::Open(path, FileMode::kOpenOrCreate);
  ASSERT_TRUE(first.has_value()) << first.error().ToString();
  ASSERT_TRUE(first->WriteAt(0, Bytes("hello")).has_value());
  ASSERT_TRUE(first->Close().has_value());

  auto second = File::Open(path, FileMode::kOpenOrCreate);
  ASSERT_TRUE(second.has_value()) << second.error().ToString();
  auto size = second->Size();
  ASSERT_TRUE(size.has_value());
  EXPECT_EQ(*size, 5U);
}

TEST_F(FileTest, RoundTripsBytesAtOffset) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value()) << file.error().ToString();

  const auto payload = Bytes("vectorlite");
  ASSERT_TRUE(file->WriteAt(4096, payload).has_value());

  std::vector<std::byte> read_back(payload.size());
  ASSERT_TRUE(file->ReadAt(4096, read_back).has_value());
  EXPECT_EQ(ToString(read_back), "vectorlite");
}

TEST_F(FileTest, WriteAtOffsetExtendsFile) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());

  ASSERT_TRUE(file->WriteAt(4096, Bytes("x")).has_value());

  auto size = file->Size();
  ASSERT_TRUE(size.has_value());
  EXPECT_EQ(*size, 4097U);
}

// A page-addressed file that returns fewer bytes than a full page is corrupt,
// so a short read is an error rather than a partial success (SPEC 17).
TEST_F(FileTest, ShortReadIsAnError) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());
  ASSERT_TRUE(file->WriteAt(0, Bytes("abc")).has_value());

  std::array<std::byte, 4096> page{};
  const Status status = file->ReadAt(0, page);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kIoError);
  EXPECT_NE(status.error().message().find("short read"), std::string::npos);
}

TEST_F(FileTest, ReadPastEndOfFileIsAnError) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());

  std::array<std::byte, 8> buffer{};
  EXPECT_FALSE(file->ReadAt(1'000'000, buffer).has_value());
}

TEST_F(FileTest, EmptyReadAndWriteSucceed) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());

  EXPECT_TRUE(file->WriteAt(0, std::span<const std::byte>{}).has_value());
  EXPECT_TRUE(file->ReadAt(0, std::span<std::byte>{}).has_value());
}

TEST_F(FileTest, ContentSurvivesCloseAndReopen) {
  const auto path = PathFor("db");
  const auto payload = Bytes("durable");
  {
    auto file = File::Open(path, FileMode::kCreateNew);
    ASSERT_TRUE(file.has_value());
    ASSERT_TRUE(file->WriteAt(0, payload).has_value());
    ASSERT_TRUE(file->Sync().has_value());
  }

  auto reopened = File::Open(path, FileMode::kOpenExisting);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().ToString();
  std::vector<std::byte> read_back(payload.size());
  ASSERT_TRUE(reopened->ReadAt(0, read_back).has_value());
  EXPECT_EQ(ToString(read_back), "durable");
}

TEST_F(FileTest, TruncateShrinksAndGrows) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());
  ASSERT_TRUE(file->WriteAt(0, Bytes("0123456789")).has_value());

  ASSERT_TRUE(file->Truncate(4).has_value());
  auto shrunk = file->Size();
  ASSERT_TRUE(shrunk.has_value());
  EXPECT_EQ(*shrunk, 4U);

  ASSERT_TRUE(file->Truncate(8192).has_value());
  auto grown = file->Size();
  ASSERT_TRUE(grown.has_value());
  EXPECT_EQ(*grown, 8192U);

  // Growth zero-fills, which the pager relies on for freshly allocated pages.
  std::array<std::byte, 4> tail{};
  ASSERT_TRUE(file->ReadAt(8188, tail).has_value());
  for (const std::byte b : tail) {
    EXPECT_EQ(b, std::byte{0});
  }
}

TEST_F(FileTest, MoveTransfersOwnership) {
  auto opened = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(opened.has_value());
  ASSERT_TRUE(opened->WriteAt(0, Bytes("moved")).has_value());

  File moved = std::move(*opened);
  EXPECT_TRUE(moved.is_open());
  EXPECT_FALSE(opened->is_open());  // NOLINT(bugprone-use-after-move)

  std::vector<std::byte> read_back(5);
  ASSERT_TRUE(moved.ReadAt(0, read_back).has_value());
  EXPECT_EQ(ToString(read_back), "moved");
}

TEST_F(FileTest, MoveAssignmentClosesPreviousDescriptor) {
  auto first = File::Open(PathFor("a"), FileMode::kCreateNew);
  auto second = File::Open(PathFor("b"), FileMode::kCreateNew);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  ASSERT_TRUE(second->WriteAt(0, Bytes("second")).has_value());

  *first = std::move(*second);
  EXPECT_EQ(first->path(), PathFor("b"));

  std::vector<std::byte> read_back(6);
  ASSERT_TRUE(first->ReadAt(0, read_back).has_value());
  EXPECT_EQ(ToString(read_back), "second");
}

TEST_F(FileTest, OperationsOnClosedFileFail) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());
  ASSERT_TRUE(file->Close().has_value());
  EXPECT_FALSE(file->is_open());

  std::array<std::byte, 4> buffer{};
  EXPECT_FALSE(file->ReadAt(0, buffer).has_value());
  EXPECT_FALSE(file->WriteAt(0, buffer).has_value());
  EXPECT_FALSE(file->Sync().has_value());
  EXPECT_FALSE(file->Size().has_value());
  EXPECT_FALSE(file->Truncate(0).has_value());
}

TEST_F(FileTest, CloseIsIdempotent) {
  auto file = File::Open(PathFor("db"), FileMode::kCreateNew);
  ASSERT_TRUE(file.has_value());
  EXPECT_TRUE(file->Close().has_value());
  EXPECT_TRUE(file->Close().has_value());
}

TEST_F(FileTest, DefaultConstructedFileIsClosed) {
  const File file;
  EXPECT_FALSE(file.is_open());
}

}  // namespace
}  // namespace vectorlite
