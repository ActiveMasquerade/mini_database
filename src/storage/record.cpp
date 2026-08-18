#include "storage/record.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <string>

#include "common/encoding.hpp"

namespace vectorlite {
namespace {

constexpr std::size_t kRecordHeaderSize = 4;
constexpr std::size_t kColumnCountOffset = 0;
constexpr std::size_t kFlagsOffset = 2;

[[nodiscard]] constexpr std::size_t NullBitmapBytes(std::size_t columns) {
  return (columns + 7) / 8;
}

// Where the payload starts, given the fixed-size prologue for `columns`.
[[nodiscard]] constexpr std::size_t PayloadOffset(std::size_t columns) {
  return kRecordHeaderSize + NullBitmapBytes(columns) + columns;
}

[[nodiscard]] std::unexpected<Error> Truncated(const char* what) {
  return MakeError(ErrorCode::kCorruptPage,
                   std::string("record truncated while reading ") + what);
}

// Encoded size of one non-NULL value's payload. NULLs occupy no payload bytes;
// the bitmap alone records them.
[[nodiscard]] Result<std::size_t> PayloadSizeOf(const Value& value) {
  switch (value.type()) {
    case ValueType::kNull:
      return std::size_t{0};
    case ValueType::kInteger:
    case ValueType::kReal:
      return std::size_t{8};
    case ValueType::kText:
      return sizeof(std::uint32_t) + value.text().size();
    case ValueType::kVector:
      return sizeof(std::uint32_t) + value.vector().size() * sizeof(float);
  }
  return MakeError(ErrorCode::kInternal, "value with an unknown type tag");
}

void StoreF64LE(std::span<std::byte> buf, std::size_t offset, double value) {
  StoreU64LE(buf, offset, std::bit_cast<std::uint64_t>(value));
}

[[nodiscard]] double LoadF64LE(std::span<const std::byte> buf,
                               std::size_t offset) {
  return std::bit_cast<double>(LoadU64LE(buf, offset));
}

void StoreF32LE(std::span<std::byte> buf, std::size_t offset, float value) {
  StoreU32LE(buf, offset, std::bit_cast<std::uint32_t>(value));
}

[[nodiscard]] float LoadF32LE(std::span<const std::byte> buf,
                              std::size_t offset) {
  return std::bit_cast<float>(LoadU32LE(buf, offset));
}

// Writes one value's payload at `offset`, returning the offset just past it.
std::size_t WriteValue(std::span<std::byte> buf, std::size_t offset,
                       const Value& value) {
  switch (value.type()) {
    case ValueType::kNull:
      return offset;
    case ValueType::kInteger:
      StoreU64LE(buf, offset, static_cast<std::uint64_t>(value.integer()));
      return offset + 8;
    case ValueType::kReal:
      StoreF64LE(buf, offset, value.real());
      return offset + 8;
    case ValueType::kText: {
      const std::string& text = value.text();
      StoreU32LE(buf, offset, static_cast<std::uint32_t>(text.size()));
      offset += sizeof(std::uint32_t);
      std::memcpy(buf.data() + offset, text.data(), text.size());
      return offset + text.size();
    }
    case ValueType::kVector: {
      const std::vector<float>& vec = value.vector();
      StoreU32LE(buf, offset, static_cast<std::uint32_t>(vec.size()));
      offset += sizeof(std::uint32_t);
      for (const float component : vec) {
        StoreF32LE(buf, offset, component);
        offset += sizeof(float);
      }
      return offset;
    }
  }
  return offset;
}

// The fixed-size prologue, validated. Returned by every decode entry point so
// bounds checks live in exactly one place.
struct Prologue {
  std::uint16_t column_count = 0;
  std::size_t bitmap_offset = 0;
  std::size_t types_offset = 0;
  std::size_t payload_offset = 0;
};

[[nodiscard]] Result<Prologue> ReadPrologue(std::span<const std::byte> bytes) {
  if (bytes.size() < kRecordHeaderSize) {
    return Truncated("the record header");
  }
  Prologue prologue;
  prologue.column_count = LoadU16LE(bytes, kColumnCountOffset);
  prologue.bitmap_offset = kRecordHeaderSize;
  prologue.types_offset =
      kRecordHeaderSize + NullBitmapBytes(prologue.column_count);
  prologue.payload_offset = PayloadOffset(prologue.column_count);
  if (bytes.size() < prologue.payload_offset) {
    return Truncated("the null bitmap and type tags");
  }
  return prologue;
}

[[nodiscard]] bool IsNullAt(std::span<const std::byte> bytes,
                            const Prologue& prologue, std::uint16_t index) {
  const std::uint8_t byte =
      LoadU8(bytes, prologue.bitmap_offset + (index / 8u));
  return (byte & (1u << (index % 8u))) != 0;
}

// Decodes the value at `offset`, advancing it past the value. `type` comes from
// the record's own type tags, not from a schema.
[[nodiscard]] Result<Value> ReadValue(std::span<const std::byte> bytes,
                                      ValueType type, std::size_t& offset) {
  switch (type) {
    case ValueType::kNull:
      return Value::Null();
    case ValueType::kInteger: {
      if (offset + 8 > bytes.size()) {
        return Truncated("an integer column");
      }
      const auto raw = LoadU64LE(bytes, offset);
      offset += 8;
      return Value::Integer(static_cast<std::int64_t>(raw));
    }
    case ValueType::kReal: {
      if (offset + 8 > bytes.size()) {
        return Truncated("a real column");
      }
      const double v = LoadF64LE(bytes, offset);
      offset += 8;
      return Value::Real(v);
    }
    case ValueType::kText: {
      if (offset + sizeof(std::uint32_t) > bytes.size()) {
        return Truncated("a text length");
      }
      const std::size_t length = LoadU32LE(bytes, offset);
      offset += sizeof(std::uint32_t);
      if (offset + length > bytes.size()) {
        return Truncated("text bytes");
      }
      std::string text(length, '\0');
      std::memcpy(text.data(), bytes.data() + offset, length);
      offset += length;
      return Value::Text(std::move(text));
    }
    case ValueType::kVector: {
      if (offset + sizeof(std::uint32_t) > bytes.size()) {
        return Truncated("a vector dimension");
      }
      const std::size_t dim = LoadU32LE(bytes, offset);
      offset += sizeof(std::uint32_t);
      if (offset + dim * sizeof(float) > bytes.size()) {
        return Truncated("vector components");
      }
      std::vector<float> components(dim);
      for (std::size_t i = 0; i < dim; ++i) {
        components[i] = LoadF32LE(bytes, offset);
        offset += sizeof(float);
      }
      return Value::Vector(std::move(components));
    }
  }
  return MakeError(ErrorCode::kCorruptPage, "record has an unknown type tag");
}

// Advances `offset` past the value of `type` without materializing it.
[[nodiscard]] Status SkipValue(std::span<const std::byte> bytes, ValueType type,
                               std::size_t& offset) {
  switch (type) {
    case ValueType::kNull:
      return Ok();
    case ValueType::kInteger:
    case ValueType::kReal:
      if (offset + 8 > bytes.size()) {
        return Truncated("a fixed-width column");
      }
      offset += 8;
      return Ok();
    case ValueType::kText:
    case ValueType::kVector: {
      if (offset + sizeof(std::uint32_t) > bytes.size()) {
        return Truncated("a length prefix");
      }
      const std::size_t count = LoadU32LE(bytes, offset);
      offset += sizeof(std::uint32_t);
      const std::size_t width = type == ValueType::kText ? 1 : sizeof(float);
      if (count > (bytes.size() - offset) / width) {
        return Truncated("a variable-width column");
      }
      offset += count * width;
      return Ok();
    }
  }
  return MakeError(ErrorCode::kCorruptPage, "record has an unknown type tag");
}

// Reads a record's type tag, rejecting values outside the enum rather than
// casting an arbitrary byte into a ValueType.
[[nodiscard]] Result<ValueType> ReadTypeTag(std::span<const std::byte> bytes,
                                            const Prologue& prologue,
                                            std::uint16_t index) {
  const std::uint8_t raw = LoadU8(bytes, prologue.types_offset + index);
  if (raw > static_cast<std::uint8_t>(ValueType::kVector)) {
    return MakeError(ErrorCode::kCorruptPage,
                     "record column " + std::to_string(index) +
                         " has an unknown type tag " + std::to_string(raw));
  }
  return static_cast<ValueType>(raw);
}

// Walks the payload to the start of `column_index`, returning its type and
// offset. Shared by the single-column decoders.
struct ColumnLocation {
  ValueType type = ValueType::kNull;
  std::size_t offset = 0;
};

[[nodiscard]] Result<ColumnLocation> LocateColumn(
    std::span<const std::byte> bytes, const Prologue& prologue,
    std::uint16_t column_index) {
  std::size_t offset = prologue.payload_offset;
  for (std::uint16_t i = 0; i < prologue.column_count; ++i) {
    auto type = ReadTypeTag(bytes, prologue, i);
    if (!type) {
      return MakeError(type.error());
    }
    if (i == column_index) {
      return ColumnLocation{*type, offset};
    }
    if (auto status = SkipValue(bytes, *type, offset); !status) {
      return MakeError(status.error());
    }
  }
  return MakeError(ErrorCode::kInternal, "column index passed bounds check");
}

}  // namespace

Result<std::vector<std::byte>> EncodeRecord(std::span<const Value> values) {
  if (values.size() > std::numeric_limits<std::uint16_t>::max()) {
    return MakeError(ErrorCode::kOutOfRange, "record has too many columns");
  }
  const auto column_count = static_cast<std::uint16_t>(values.size());

  std::size_t payload_size = 0;
  for (const Value& value : values) {
    auto size = PayloadSizeOf(value);
    if (!size) {
      return MakeError(size.error());
    }
    payload_size += *size;
  }

  const std::size_t prologue_size = PayloadOffset(column_count);
  std::vector<std::byte> bytes(prologue_size + payload_size, std::byte{0});
  StoreU16LE(bytes, kColumnCountOffset, column_count);
  StoreU16LE(bytes, kFlagsOffset, 0);

  const std::size_t bitmap_offset = kRecordHeaderSize;
  const std::size_t types_offset =
      bitmap_offset + NullBitmapBytes(column_count);
  std::size_t offset = prologue_size;
  for (std::uint16_t i = 0; i < column_count; ++i) {
    const Value& value = values[i];
    StoreU8(bytes, types_offset + i, static_cast<std::uint8_t>(value.type()));
    if (value.is_null()) {
      const std::size_t byte_index = bitmap_offset + (i / 8u);
      const auto mask = static_cast<std::uint8_t>(1u << (i % 8u));
      StoreU8(bytes, byte_index,
              static_cast<std::uint8_t>(LoadU8(bytes, byte_index) | mask));
      continue;
    }
    offset = WriteValue(bytes, offset, value);
  }
  return bytes;
}

Result<Row> DecodeRecord(std::span<const std::byte> bytes) {
  auto prologue = ReadPrologue(bytes);
  if (!prologue) {
    return MakeError(prologue.error());
  }

  Row row;
  row.reserve(prologue->column_count);
  std::size_t offset = prologue->payload_offset;
  for (std::uint16_t i = 0; i < prologue->column_count; ++i) {
    auto type = ReadTypeTag(bytes, *prologue, i);
    if (!type) {
      return MakeError(type.error());
    }
    // The bitmap and the type tag must agree; disagreement means the record
    // was not written by this codec.
    if (IsNullAt(bytes, *prologue, i) != (*type == ValueType::kNull)) {
      return MakeError(ErrorCode::kCorruptPage,
                       "record null bitmap disagrees with type tag at column " +
                           std::to_string(i));
    }
    auto value = ReadValue(bytes, *type, offset);
    if (!value) {
      return MakeError(value.error());
    }
    row.push_back(std::move(*value));
  }
  return row;
}

Result<Value> DecodeRecordColumn(std::span<const std::byte> bytes,
                                 std::uint16_t column_index) {
  auto prologue = ReadPrologue(bytes);
  if (!prologue) {
    return MakeError(prologue.error());
  }
  if (column_index >= prologue->column_count) {
    return MakeError(ErrorCode::kColumnNotFound,
                     "record has no column " + std::to_string(column_index));
  }
  auto location = LocateColumn(bytes, *prologue, column_index);
  if (!location) {
    return MakeError(location.error());
  }
  std::size_t offset = location->offset;
  return ReadValue(bytes, location->type, offset);
}

Result<std::uint16_t> RecordColumnCount(std::span<const std::byte> bytes) {
  auto prologue = ReadPrologue(bytes);
  if (!prologue) {
    return MakeError(prologue.error());
  }
  return prologue->column_count;
}

namespace {

// Shared prologue-plus-locate walk for the two vector accessors, which differ
// only in what they do once they have found the dimension.
struct VectorLocation {
  std::size_t components_offset = 0;
  std::uint32_t dimension = 0;
};

[[nodiscard]] Result<VectorLocation> LocateVector(
    std::span<const std::byte> bytes, std::uint16_t column_index) {
  auto prologue = ReadPrologue(bytes);
  if (!prologue) {
    return MakeError(prologue.error());
  }
  if (column_index >= prologue->column_count) {
    return MakeError(ErrorCode::kColumnNotFound,
                     "record has no column " + std::to_string(column_index));
  }
  auto location = LocateColumn(bytes, *prologue, column_index);
  if (!location) {
    return MakeError(location.error());
  }
  if (location->type == ValueType::kNull) {
    return MakeError(
        ErrorCode::kInvalidArgument,
        "vector column " + std::to_string(column_index) + " is NULL");
  }
  if (location->type != ValueType::kVector) {
    return MakeError(
        ErrorCode::kTypeMismatch,
        "column " + std::to_string(column_index) + " is not a vector");
  }
  std::size_t offset = location->offset;
  if (offset + sizeof(std::uint32_t) > bytes.size()) {
    return Truncated("a vector dimension");
  }
  const std::uint32_t dim = LoadU32LE(bytes, offset);
  offset += sizeof(std::uint32_t);
  if (dim > (bytes.size() - offset) / sizeof(float)) {
    return Truncated("vector components");
  }
  return VectorLocation{offset, dim};
}

}  // namespace

Status DecodeVectorColumnInto(std::span<const std::byte> bytes,
                              std::uint16_t column_index,
                              std::span<float> out) {
  auto location = LocateVector(bytes, column_index);
  if (!location) {
    return MakeError(location.error());
  }
  if (out.size() != location->dimension) {
    return MakeError(ErrorCode::kInvalidArgument,
                     "destination holds " + std::to_string(out.size()) +
                         " floats but the column has " +
                         std::to_string(location->dimension));
  }
  // memcpy rather than a reinterpret_cast view: the run sits at whatever offset
  // the preceding columns leave, so it is not reliably float-aligned. The
  // stored form is little-endian float32, which is the native layout on every
  // platform this builds for; a big-endian host would need byte swaps here.
  static_assert(std::endian::native == std::endian::little,
                "the record codec assumes a little-endian host");
  std::memcpy(out.data(), bytes.data() + location->components_offset,
              location->dimension * sizeof(float));
  return Ok();
}

Result<std::uint32_t> RecordVectorDimension(std::span<const std::byte> bytes,
                                            std::uint16_t column_index) {
  auto location = LocateVector(bytes, column_index);
  if (!location) {
    return MakeError(location.error());
  }
  return location->dimension;
}

Status ValidateRowAgainstTypes(std::span<const Value> values,
                               std::span<const ColumnType> types) {
  if (values.size() != types.size()) {
    return MakeError(ErrorCode::kConstraintViolation,
                     "row has " + std::to_string(values.size()) +
                         " values but the table has " +
                         std::to_string(types.size()) + " columns");
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    const Value& value = values[i];
    const ColumnType& type = types[i];
    if (value.is_null()) {
      continue;
    }
    if (value.type() == ValueType::kInteger && type.type == ValueType::kReal) {
      continue;  // widening an integer literal into a REAL column
    }
    if (value.type() != type.type) {
      return MakeError(ErrorCode::kTypeMismatch,
                       "column " + std::to_string(i) + " expects " +
                           type.ToString() + " but got " +
                           std::string(ValueTypeName(value.type())));
    }
    if (type.type == ValueType::kVector &&
        value.vector().size() != type.vector_dim) {
      return MakeError(ErrorCode::kTypeMismatch,
                       "column " + std::to_string(i) + " expects " +
                           type.ToString() + " but got a vector of dimension " +
                           std::to_string(value.vector().size()));
    }
  }
  return Ok();
}

}  // namespace vectorlite
