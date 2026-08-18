#include "storage/key.hpp"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/result.hpp"

namespace vectorlite {
namespace {

// Text components terminate with 0x00 0x00 and escape a literal 0x00 as
// 0x00 0xFF. The terminator's second byte is lower than the escape's, so a
// string that is a proper prefix of another sorts first.
constexpr std::byte kTextEscape{0x00};
constexpr std::byte kTextTerminator{0x00};
constexpr std::byte kTextEscapedZero{0xFF};

constexpr std::size_t kIntegerWidth = 8;

// Two's complement sorts negatives above non-negatives when compared as
// unsigned. Flipping the sign bit restores the intended order.
constexpr std::uint64_t kSignFlip = 0x8000'0000'0000'0000ULL;

void AppendInteger(std::vector<std::byte>& out, std::int64_t value) {
  const std::uint64_t biased = static_cast<std::uint64_t>(value) ^ kSignFlip;
  for (std::size_t i = 0; i < kIntegerWidth; ++i) {
    const unsigned shift = static_cast<unsigned>((kIntegerWidth - 1 - i) * 8);
    out.push_back(static_cast<std::byte>((biased >> shift) & 0xFFu));
  }
}

void AppendText(std::vector<std::byte>& out, std::string_view value) {
  for (const char c : value) {
    const auto b = static_cast<std::byte>(static_cast<unsigned char>(c));
    out.push_back(b);
    if (b == kTextEscape) {
      out.push_back(kTextEscapedZero);
    }
  }
  out.push_back(kTextTerminator);
  out.push_back(kTextTerminator);
}

}  // namespace

std::strong_ordering CompareKeys(std::span<const std::byte> lhs,
                                 std::span<const std::byte> rhs) noexcept {
  const std::size_t common = std::min(lhs.size(), rhs.size());
  for (std::size_t i = 0; i < common; ++i) {
    // std::byte comparison is unsigned, which is what the encoding assumes.
    if (lhs[i] != rhs[i]) {
      return lhs[i] < rhs[i] ? std::strong_ordering::less
                             : std::strong_ordering::greater;
    }
  }
  return lhs.size() <=> rhs.size();
}

Key Key::FromInteger(std::int64_t value) {
  return KeyBuilder().AddInteger(value).Build();
}

Key Key::FromText(std::string_view value) {
  return KeyBuilder().AddText(value).Build();
}

Key Key::FromEncoded(std::span<const std::byte> bytes) {
  return Key(std::vector<std::byte>(bytes.begin(), bytes.end()));
}

std::string Key::ToDebugString() const {
  static constexpr std::string_view kHex = "0123456789abcdef";
  std::string out;
  out.reserve(bytes_.size());
  for (const std::byte b : bytes_) {
    const auto value = std::to_integer<unsigned char>(b);
    if (value >= 0x20 && value < 0x7F) {
      out.push_back(static_cast<char>(value));
    } else {
      out += "\\x";
      out.push_back(kHex[value >> 4]);
      out.push_back(kHex[value & 0x0Fu]);
    }
  }
  return out;
}

KeyBuilder& KeyBuilder::AddInteger(std::int64_t value) {
  AppendInteger(bytes_, value);
  return *this;
}

KeyBuilder& KeyBuilder::AddText(std::string_view value) {
  AppendText(bytes_, value);
  return *this;
}

Key KeyBuilder::Build() && { return Key(std::move(bytes_)); }

Key KeyBuilder::Build() const& { return Key(bytes_); }

Result<std::vector<KeyComponent>> DecodeKey(std::span<const std::byte> encoded,
                                            std::span<const KeyType> types) {
  std::vector<KeyComponent> components;
  components.reserve(types.size());

  std::size_t pos = 0;
  for (const KeyType type : types) {
    KeyComponent component;
    component.type = type;

    switch (type) {
      case KeyType::kInteger: {
        if (pos + kIntegerWidth > encoded.size()) {
          return MakeError(ErrorCode::kTypeMismatch,
                           "truncated integer key component at offset " +
                               std::to_string(pos));
        }
        std::uint64_t biased = 0;
        for (std::size_t i = 0; i < kIntegerWidth; ++i) {
          biased =
              (biased << 8) | std::to_integer<std::uint64_t>(encoded[pos + i]);
        }
        component.integer = static_cast<std::int64_t>(biased ^ kSignFlip);
        pos += kIntegerWidth;
        break;
      }
      case KeyType::kText: {
        std::string text;
        bool terminated = false;
        while (pos < encoded.size()) {
          const std::byte b = encoded[pos];
          if (b != kTextEscape) {
            text.push_back(std::to_integer<char>(b));
            ++pos;
            continue;
          }
          if (pos + 1 >= encoded.size()) {
            return MakeError(ErrorCode::kCorruptPage,
                             "text key component ends mid-escape");
          }
          const std::byte next = encoded[pos + 1];
          if (next == kTextTerminator) {
            pos += 2;
            terminated = true;
            break;
          }
          if (next != kTextEscapedZero) {
            return MakeError(ErrorCode::kCorruptPage,
                             "invalid escape sequence in text key component");
          }
          text.push_back('\0');
          pos += 2;
        }
        if (!terminated) {
          return MakeError(ErrorCode::kTypeMismatch,
                           "unterminated text key component");
        }
        component.text = std::move(text);
        break;
      }
    }
    components.push_back(std::move(component));
  }

  if (pos != encoded.size()) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "key has " + std::to_string(encoded.size() - pos) +
                         " trailing bytes beyond the expected " +
                         std::to_string(types.size()) + " components");
  }
  return components;
}

}  // namespace vectorlite
