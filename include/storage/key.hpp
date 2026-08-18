// include/storage/key.hpp
//
// Order-preserving key encoding (SPEC 7: integer, text, and composite keys).
//
// Keys are encoded to bytes such that lexicographic byte comparison equals
// logical comparison. That single property is what makes the B+Tree correct
// for every key type at once: the tree compares opaque byte strings and never
// learns what a key means, so ORDER BY, BETWEEN, and range scans over the leaf
// chain (SPEC 7) follow from the encoding rather than from type-aware
// comparison logic scattered through the tree.
//
// Encoding per component:
//
//   Integer (int64)  8 bytes, big-endian, with the sign bit flipped. Big-endian
//                    puts the most significant byte first so byte order matches
//                    magnitude order; flipping the sign bit maps [INT64_MIN,
//                    -1] below [0, INT64_MAX], which two's complement would
//                    otherwise sort above it.
//
//   Text             UTF-8 bytes with 0x00 escaped as 0x00 0xFF, terminated by
//                    0x00 0x00. The terminator is lower than any escaped byte,
//                    so a proper prefix sorts before the longer string ("ab" <
//                    "abc") — which naive concatenation gets wrong in a
//                    composite key.
//
//   Composite        The concatenation of its components' encodings. Because
//                    each component is self-delimiting, the concatenation is
//                    ordered by the first differing component, which is
//                    exactly lexicographic tuple order.
//
// This is a leaf header: it depends only on common/, so btree/, catalog/, and
// execution/ can all speak the same key vocabulary.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/result.hpp"

namespace vectorlite {

// Type tags exist for the catalog's benefit (SPEC 5.2 records column types);
// the encoding itself is unprefixed, since a key's shape is fixed by the
// schema of the index it belongs to.
enum class KeyType : std::uint8_t {
  kInteger = 1,
  kText = 2,
};

// The single ordering used by the whole engine: unsigned byte comparison,
// shorter-is-less on a shared prefix.
[[nodiscard]] std::strong_ordering CompareKeys(
    std::span<const std::byte> lhs, std::span<const std::byte> rhs) noexcept;

// An encoded key: owned bytes ordered by CompareKeys.
class Key {
 public:
  Key() = default;
  explicit Key(std::vector<std::byte> bytes) : bytes_(std::move(bytes)) {}

  [[nodiscard]] static Key FromInteger(std::int64_t value);
  [[nodiscard]] static Key FromText(std::string_view value);
  // Copies `bytes` verbatim; for keys read back out of a page.
  [[nodiscard]] static Key FromEncoded(std::span<const std::byte> bytes);

  [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
    return bytes_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }
  [[nodiscard]] bool empty() const noexcept { return bytes_.empty(); }

  // Renders the key for logs and test failures. Printable ASCII passes
  // through; anything else becomes \xNN.
  [[nodiscard]] std::string ToDebugString() const;

  friend bool operator==(const Key& lhs, const Key& rhs) = default;
  friend std::strong_ordering operator<=>(const Key& lhs, const Key& rhs) {
    return CompareKeys(lhs.bytes_, rhs.bytes_);
  }

 private:
  std::vector<std::byte> bytes_;
};

// Builds a composite key one component at a time (SPEC 7: composite keys are
// a v1 key type). A single-component build is the degenerate case, so
// Key::FromInteger and Key::FromText are just shorthands for it.
class KeyBuilder {
 public:
  KeyBuilder& AddInteger(std::int64_t value);
  KeyBuilder& AddText(std::string_view value);

  [[nodiscard]] Key Build() &&;
  [[nodiscard]] Key Build() const&;

  [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }

 private:
  std::vector<std::byte> bytes_;
};

// Splits an encoded key back into its components. `types` describes the
// expected shape, which the schema supplies. Fails with kCorruptPage if the
// bytes do not match that shape, and with kTypeMismatch on a truncated
// component.
struct KeyComponent {
  KeyType type = KeyType::kInteger;
  std::int64_t integer = 0;
  std::string text;
};

[[nodiscard]] Result<std::vector<KeyComponent>> DecodeKey(
    std::span<const std::byte> encoded, std::span<const KeyType> types);

}  // namespace vectorlite
