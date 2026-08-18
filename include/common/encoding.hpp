// include/common/encoding.hpp
//
// Little-endian fixed-width codecs for on-disk structures.
//
// The database file format is little-endian regardless of host byte order, so
// these are written as explicit shifts rather than memcpy of a host integer.
// That keeps a file written on one architecture readable on another, and keeps
// every accessor constexpr-evaluable for tests.
//
// Each function takes a buffer plus an offset instead of a pre-sliced span so
// call sites read like the layout tables in the format documentation.
// Preconditions (`offset + width <= buf.size()`) are the caller's to uphold.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace vectorlite {

constexpr void StoreU8(std::span<std::byte> buf, std::size_t offset,
                       std::uint8_t value) noexcept {
  buf[offset] = static_cast<std::byte>(value);
}

[[nodiscard]] constexpr std::uint8_t LoadU8(std::span<const std::byte> buf,
                                            std::size_t offset) noexcept {
  return std::to_integer<std::uint8_t>(buf[offset]);
}

constexpr void StoreU16LE(std::span<std::byte> buf, std::size_t offset,
                          std::uint16_t value) noexcept {
  buf[offset] = static_cast<std::byte>(value & 0xFFu);
  buf[offset + 1] = static_cast<std::byte>((value >> 8) & 0xFFu);
}

[[nodiscard]] constexpr std::uint16_t LoadU16LE(std::span<const std::byte> buf,
                                                std::size_t offset) noexcept {
  return static_cast<std::uint16_t>(
      std::to_integer<std::uint16_t>(buf[offset]) |
      static_cast<std::uint16_t>(std::to_integer<std::uint16_t>(buf[offset + 1])
                                 << 8));
}

constexpr void StoreU32LE(std::span<std::byte> buf, std::size_t offset,
                          std::uint32_t value) noexcept {
  buf[offset] = static_cast<std::byte>(value & 0xFFu);
  buf[offset + 1] = static_cast<std::byte>((value >> 8) & 0xFFu);
  buf[offset + 2] = static_cast<std::byte>((value >> 16) & 0xFFu);
  buf[offset + 3] = static_cast<std::byte>((value >> 24) & 0xFFu);
}

[[nodiscard]] constexpr std::uint32_t LoadU32LE(std::span<const std::byte> buf,
                                                std::size_t offset) noexcept {
  return std::to_integer<std::uint32_t>(buf[offset]) |
         (std::to_integer<std::uint32_t>(buf[offset + 1]) << 8) |
         (std::to_integer<std::uint32_t>(buf[offset + 2]) << 16) |
         (std::to_integer<std::uint32_t>(buf[offset + 3]) << 24);
}

constexpr void StoreU64LE(std::span<std::byte> buf, std::size_t offset,
                          std::uint64_t value) noexcept {
  for (std::size_t i = 0; i < 8; ++i) {
    buf[offset + i] = static_cast<std::byte>((value >> (i * 8)) & 0xFFu);
  }
}

[[nodiscard]] constexpr std::uint64_t LoadU64LE(std::span<const std::byte> buf,
                                                std::size_t offset) noexcept {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    value |= std::to_integer<std::uint64_t>(buf[offset + i]) << (i * 8);
  }
  return value;
}

}  // namespace vectorlite
