#include "storage/page.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include <gtest/gtest.h>

#include "common/error.hpp"
#include "common/types.hpp"

namespace vectorlite {
namespace {

using PageBuffer = std::array<std::byte, kPageSize>;

TEST(PageLayoutTest, HeaderLeavesTheDocumentedPayloadSize) {
  EXPECT_EQ(kPageSize, 4096U);
  EXPECT_EQ(kPageHeaderSize, 24U);
  EXPECT_EQ(kPagePayloadSize, 4096U - 24U);
}

TEST(PageTypeTest, EveryTypeHasAName) {
  EXPECT_EQ(PageTypeName(PageType::kFree), "Free");
  EXPECT_EQ(PageTypeName(PageType::kMeta), "Meta");
  EXPECT_EQ(PageTypeName(PageType::kBTreeInternal), "B+Internal");
  EXPECT_EQ(PageTypeName(PageType::kBTreeLeaf), "B+Leaf");
  EXPECT_EQ(PageTypeName(PageType::kOverflow), "Overflow");
  EXPECT_EQ(PageTypeName(PageType::kWal), "WAL");
  EXPECT_EQ(PageTypeName(PageType::kCatalog), "Catalog");
  EXPECT_EQ(PageTypeName(PageType::kVector), "Vector");
}

TEST(PageTypeTest, RejectsUnknownRawValues) {
  EXPECT_TRUE(IsKnownPageType(0));
  EXPECT_TRUE(IsKnownPageType(7));
  EXPECT_FALSE(IsKnownPageType(8));
  EXPECT_FALSE(IsKnownPageType(255));
}

// The polynomial and bit order are part of the file format: a change here
// makes every existing database unreadable.
TEST(Crc32Test, MatchesKnownVectors) {
  EXPECT_EQ(Crc32(std::span<const std::byte>{}), 0x0000'0000U);

  const std::string check = "123456789";
  const auto bytes = std::as_bytes(std::span(check));
  EXPECT_EQ(Crc32(bytes), 0xCBF4'3926U);
}

TEST(PageHeaderTest, RoundTripsEveryField) {
  PageBuffer buffer{};
  PageHeader written;
  written.page_id = PageId{7};
  written.lsn = 0x0102'0304'0506'0708ULL;
  written.page_type = PageType::kBTreeLeaf;
  written.free_space_offset = 1234;
  written.entry_count = 56;
  EncodeHeader(PageSpan(buffer), written);
  SealPage(PageSpan(buffer));

  const PageHeader read = DecodeHeader(ConstPageSpan(buffer));
  EXPECT_EQ(read.page_id, PageId{7});
  EXPECT_EQ(read.lsn, 0x0102'0304'0506'0708ULL);
  EXPECT_EQ(read.page_type, PageType::kBTreeLeaf);
  EXPECT_EQ(read.free_space_offset, 1234);
  EXPECT_EQ(read.entry_count, 56);
}

// The encoding must not depend on host byte order, so assert the actual bytes.
TEST(PageHeaderTest, EncodesLittleEndian) {
  PageBuffer buffer{};
  PageHeader header;
  header.page_id = PageId{0x0403'0201};
  header.page_type = PageType::kCatalog;
  EncodeHeader(PageSpan(buffer), header);

  EXPECT_EQ(buffer[4], std::byte{0x01});
  EXPECT_EQ(buffer[5], std::byte{0x02});
  EXPECT_EQ(buffer[6], std::byte{0x03});
  EXPECT_EQ(buffer[7], std::byte{0x04});
  EXPECT_EQ(buffer[16], std::byte{6});  // kCatalog
}

TEST(PageTest, InitializeZeroesPayloadAndSetsHeader) {
  PageBuffer buffer{};
  buffer.fill(std::byte{0xAB});

  InitializePage(PageSpan(buffer), PageId{3}, PageType::kVector);

  const PageHeader header = DecodeHeader(ConstPageSpan(buffer));
  EXPECT_EQ(header.page_id, PageId{3});
  EXPECT_EQ(header.page_type, PageType::kVector);
  EXPECT_EQ(header.lsn, kNoLsn);
  EXPECT_EQ(header.entry_count, 0);
  for (const std::byte b : Payload(ConstPageSpan(buffer))) {
    EXPECT_EQ(b, std::byte{0});
  }
}

TEST(PageTest, SealedPageVerifies) {
  PageBuffer buffer{};
  InitializePage(PageSpan(buffer), PageId{9}, PageType::kBTreeInternal);
  MutablePayload(PageSpan(buffer))[0] = std::byte{0x42};
  SealPage(PageSpan(buffer));

  EXPECT_TRUE(VerifyPage(ConstPageSpan(buffer), PageId{9}).has_value());
}

TEST(PageTest, DetectsSingleBitFlipInPayload) {
  PageBuffer buffer{};
  InitializePage(PageSpan(buffer), PageId{9}, PageType::kBTreeLeaf);
  SealPage(PageSpan(buffer));

  buffer[2000] ^= std::byte{0x01};

  const Status status = VerifyPage(ConstPageSpan(buffer), PageId{9});
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kChecksumMismatch);
  // SPEC 17 classifies a checksum mismatch as fatal.
  EXPECT_TRUE(status.error().is_fatal());
}

// The checksum sits in bytes [0,4) and covers [4, 4096), so header corruption
// is caught too.
TEST(PageTest, DetectsCorruptionInHeaderFields) {
  PageBuffer buffer{};
  InitializePage(PageSpan(buffer), PageId{9}, PageType::kBTreeLeaf);
  SealPage(PageSpan(buffer));

  buffer[20] ^= std::byte{0xFF};  // free_space_offset

  const Status status = VerifyPage(ConstPageSpan(buffer), PageId{9});
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kChecksumMismatch);
}

// Catches a page written to, or read from, the wrong offset even when its own
// bytes are internally consistent.
TEST(PageTest, DetectsPageIdMismatch) {
  PageBuffer buffer{};
  InitializePage(PageSpan(buffer), PageId{9}, PageType::kBTreeLeaf);
  SealPage(PageSpan(buffer));

  const Status status = VerifyPage(ConstPageSpan(buffer), PageId{10});
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kCorruptPage);
}

TEST(PageTest, DetectsUnknownPageType) {
  PageBuffer buffer{};
  InitializePage(PageSpan(buffer), PageId{9}, PageType::kBTreeLeaf);
  buffer[16] = std::byte{99};
  SealPage(PageSpan(buffer));

  const Status status = VerifyPage(ConstPageSpan(buffer), PageId{9});
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kInvalidPageType);
  EXPECT_TRUE(status.error().is_fatal());
}

TEST(PageTest, AllZeroPageDoesNotVerify) {
  // A hole in a sparse file, or a page never written, must not pass as a
  // legitimate page 0.
  const PageBuffer buffer{};
  EXPECT_FALSE(VerifyPage(ConstPageSpan(buffer), kMetaPageId).has_value());
}

TEST(PageTest, PayloadExcludesTheHeader) {
  PageBuffer buffer{};
  InitializePage(PageSpan(buffer), PageId{1}, PageType::kOverflow);
  MutablePayload(PageSpan(buffer))[0] = std::byte{0xEE};

  EXPECT_EQ(Payload(ConstPageSpan(buffer)).size(), kPagePayloadSize);
  EXPECT_EQ(buffer[kPageHeaderSize], std::byte{0xEE});
  // Writing at payload offset 0 must not have touched any header byte.
  EXPECT_EQ(DecodeHeader(ConstPageSpan(buffer)).page_id, PageId{1});
}

}  // namespace
}  // namespace vectorlite
