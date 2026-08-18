#include "storage/key.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/error.hpp"

namespace vectorlite {
namespace {

// The whole design rests on this: encoded order must equal logical order.
// Everything below is a way of stressing that one claim.

TEST(KeyTest, IntegerOrderIsPreservedAcrossZeroAndTheExtremes) {
  const std::vector<std::int64_t> ascending = {
      std::numeric_limits<std::int64_t>::min(),
      -1'000'000'000'000LL,
      -256,
      -1,
      0,
      1,
      255,
      256,
      1'000'000'000'000LL,
      std::numeric_limits<std::int64_t>::max(),
  };

  for (std::size_t i = 0; i + 1 < ascending.size(); ++i) {
    const Key lo = Key::FromInteger(ascending[i]);
    const Key hi = Key::FromInteger(ascending[i + 1]);
    EXPECT_LT(lo, hi) << ascending[i] << " should encode below "
                      << ascending[i + 1];
  }
}

// Two's complement compared as unsigned would sort every negative above every
// non-negative; this is the case that catches a missing sign flip.
TEST(KeyTest, NegativeIntegersSortBelowPositiveOnes) {
  EXPECT_LT(Key::FromInteger(-1), Key::FromInteger(0));
  EXPECT_LT(Key::FromInteger(std::numeric_limits<std::int64_t>::min()),
            Key::FromInteger(std::numeric_limits<std::int64_t>::max()));
}

TEST(KeyTest, IntegerKeysAreFixedWidth) {
  EXPECT_EQ(Key::FromInteger(0).size(), 8U);
  EXPECT_EQ(Key::FromInteger(std::numeric_limits<std::int64_t>::min()).size(),
            8U);
}

TEST(KeyTest, RandomIntegersSortIdenticallyEncodedAndLogically) {
  std::mt19937_64 rng(20260806);
  std::uniform_int_distribution<std::int64_t> dist(
      std::numeric_limits<std::int64_t>::min(),
      std::numeric_limits<std::int64_t>::max());

  std::vector<std::int64_t> values(500);
  std::ranges::generate(values, [&] { return dist(rng); });

  std::vector<std::int64_t> by_value = values;
  std::ranges::sort(by_value);

  std::vector<std::int64_t> by_encoding = values;
  std::ranges::sort(by_encoding, [](std::int64_t a, std::int64_t b) {
    return Key::FromInteger(a) < Key::FromInteger(b);
  });

  EXPECT_EQ(by_value, by_encoding);
}

TEST(KeyTest, TextOrderMatchesByteOrder) {
  EXPECT_LT(Key::FromText("apple"), Key::FromText("banana"));
  EXPECT_LT(Key::FromText("Apple"), Key::FromText("apple"));  // 'A' < 'a'
  EXPECT_LT(Key::FromText(""), Key::FromText("a"));
}

// A proper prefix must sort first. Without the two-byte terminator, "ab"
// against "abc" in a composite key would compare the next component's first
// byte against 'c' and could land either way.
TEST(KeyTest, PrefixSortsBeforeTheLongerString) {
  EXPECT_LT(Key::FromText("ab"), Key::FromText("abc"));
  EXPECT_LT(Key::FromText("ab"), Key::FromText("ab "));
}

TEST(KeyTest, TextWithEmbeddedNulSortsAndRoundTrips) {
  const std::string with_nul("a\0b", 3);
  const Key key = Key::FromText(with_nul);

  // The escape must not let an embedded NUL terminate the component early.
  EXPECT_LT(Key::FromText("a"), key);
  EXPECT_LT(key, Key::FromText("b"));

  const std::array<KeyType, 1> types = {KeyType::kText};
  auto decoded = DecodeKey(key.bytes(), types);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  ASSERT_EQ(decoded->size(), 1U);
  EXPECT_EQ((*decoded)[0].text, with_nul);
}

TEST(KeyTest, RandomTextSortsIdenticallyEncodedAndLogically) {
  std::mt19937_64 rng(99);
  std::uniform_int_distribution<int> length_dist(0, 12);
  // Includes 0x00 and 0xFF so escaping is exercised.
  std::uniform_int_distribution<int> byte_dist(0, 255);

  std::vector<std::string> values;
  values.reserve(400);
  for (int i = 0; i < 400; ++i) {
    std::string s;
    const int length = length_dist(rng);
    for (int j = 0; j < length; ++j) {
      s.push_back(static_cast<char>(byte_dist(rng)));
    }
    values.push_back(std::move(s));
  }

  std::vector<std::string> by_value = values;
  // std::string::operator< is signed-char-sensitive on some platforms, so
  // compare as unsigned bytes, which is what the encoding claims to preserve.
  const auto unsigned_less = [](const std::string& a, const std::string& b) {
    return std::lexicographical_compare(
        a.begin(), a.end(), b.begin(), b.end(), [](char x, char y) {
          return static_cast<unsigned char>(x) < static_cast<unsigned char>(y);
        });
  };
  std::ranges::sort(by_value, unsigned_less);

  std::vector<std::string> by_encoding = values;
  std::ranges::sort(by_encoding,
                    [](const std::string& a, const std::string& b) {
                      return Key::FromText(a) < Key::FromText(b);
                    });

  EXPECT_EQ(by_value, by_encoding);
}

TEST(KeyTest, CompositeOrderIsTupleOrder) {
  const auto make = [](std::int64_t a, std::string_view b) {
    return KeyBuilder().AddInteger(a).AddText(b).Build();
  };

  EXPECT_LT(make(1, "a"), make(1, "b"));
  EXPECT_LT(make(1, "z"), make(2, "a"));
  EXPECT_LT(make(-1, "z"), make(0, "a"));
  EXPECT_EQ(make(7, "x"), make(7, "x"));
}

// The ambiguous case for any concatenated encoding: ("a","b") against
// ("ab",""). Tuple order says the first is smaller because "a" < "ab".
TEST(KeyTest, CompositeComponentsCannotBleedIntoEachOther) {
  const Key split = KeyBuilder().AddText("a").AddText("b").Build();
  const Key joined = KeyBuilder().AddText("ab").AddText("").Build();
  EXPECT_LT(split, joined);
  EXPECT_NE(split, joined);
}

TEST(KeyTest, CompositeSortsIdenticallyToTupleSort) {
  std::mt19937_64 rng(4242);
  std::uniform_int_distribution<std::int64_t> int_dist(-20, 20);
  std::uniform_int_distribution<int> len_dist(0, 3);
  std::uniform_int_distribution<int> char_dist('a', 'd');

  std::vector<std::pair<std::int64_t, std::string>> values;
  values.reserve(300);
  for (int i = 0; i < 300; ++i) {
    std::string s;
    const int length = len_dist(rng);
    for (int j = 0; j < length; ++j) {
      s.push_back(static_cast<char>(char_dist(rng)));
    }
    values.emplace_back(int_dist(rng), std::move(s));
  }

  auto by_tuple = values;
  std::ranges::sort(by_tuple);

  auto by_encoding = values;
  std::ranges::sort(by_encoding, [](const auto& a, const auto& b) {
    return KeyBuilder().AddInteger(a.first).AddText(a.second).Build() <
           KeyBuilder().AddInteger(b.first).AddText(b.second).Build();
  });

  EXPECT_EQ(by_tuple, by_encoding);
}

TEST(KeyTest, DecodeRoundTripsEveryComponent) {
  const Key key =
      KeyBuilder().AddInteger(-42).AddText("hello").AddInteger(7).Build();
  const std::array<KeyType, 3> types = {KeyType::kInteger, KeyType::kText,
                                        KeyType::kInteger};

  auto decoded = DecodeKey(key.bytes(), types);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  ASSERT_EQ(decoded->size(), 3U);
  EXPECT_EQ((*decoded)[0].integer, -42);
  EXPECT_EQ((*decoded)[1].text, "hello");
  EXPECT_EQ((*decoded)[2].integer, 7);
}

TEST(KeyTest, DecodeRejectsATruncatedInteger) {
  const Key key = Key::FromInteger(5);
  const auto bytes = key.bytes().subspan(0, 4);
  const std::array<KeyType, 1> types = {KeyType::kInteger};

  auto decoded = DecodeKey(bytes, types);
  ASSERT_FALSE(decoded.has_value());
  EXPECT_EQ(decoded.error().code(), ErrorCode::kTypeMismatch);
}

TEST(KeyTest, DecodeRejectsAnUnterminatedText) {
  const std::vector<std::byte> bytes = {std::byte{'a'}, std::byte{'b'}};
  const std::array<KeyType, 1> types = {KeyType::kText};

  auto decoded = DecodeKey(bytes, types);
  ASSERT_FALSE(decoded.has_value());
  EXPECT_EQ(decoded.error().code(), ErrorCode::kTypeMismatch);
}

TEST(KeyTest, DecodeRejectsTrailingBytes) {
  const Key key = KeyBuilder().AddInteger(1).AddInteger(2).Build();
  const std::array<KeyType, 1> types = {KeyType::kInteger};

  auto decoded = DecodeKey(key.bytes(), types);
  ASSERT_FALSE(decoded.has_value());
  EXPECT_EQ(decoded.error().code(), ErrorCode::kTypeMismatch);
}

TEST(KeyTest, FromEncodedPreservesBytesExactly) {
  const Key original = KeyBuilder().AddInteger(9).AddText("x").Build();
  const Key copy = Key::FromEncoded(original.bytes());
  EXPECT_EQ(original, copy);
}

TEST(KeyTest, CompareKeysHandlesEmptyAndPrefixSpans) {
  const std::vector<std::byte> empty;
  const std::vector<std::byte> a = {std::byte{1}};
  const std::vector<std::byte> ab = {std::byte{1}, std::byte{2}};

  EXPECT_EQ(CompareKeys(empty, empty), std::strong_ordering::equal);
  EXPECT_EQ(CompareKeys(empty, a), std::strong_ordering::less);
  EXPECT_EQ(CompareKeys(ab, a), std::strong_ordering::greater);
  EXPECT_EQ(CompareKeys(a, a), std::strong_ordering::equal);
}

// Byte comparison must be unsigned: 0x80 is above 0x7F, not below it.
TEST(KeyTest, HighBitBytesCompareAsUnsigned) {
  const std::vector<std::byte> low = {std::byte{0x7F}};
  const std::vector<std::byte> high = {std::byte{0x80}};
  EXPECT_EQ(CompareKeys(low, high), std::strong_ordering::less);
}

TEST(KeyTest, DebugStringEscapesNonPrintableBytes) {
  const Key key = Key::FromText("a");
  EXPECT_EQ(key.ToDebugString(), "a\\x00\\x00");
}

}  // namespace
}  // namespace vectorlite
