// include/storage/record.hpp
//
// The record codec (SPEC 12): `Record Header | Null Bitmap | Column Types |
// Payload`.
//
// A record is the byte string stored as a B+Tree leaf value (RFC 0002), so this
// is what turns a row of Values into storage and back. Variable-sized fields
// are stored inline, as SPEC 12 requires for v1; a record that exceeds the
// tree's per-entry limit fails with kOutOfRange rather than silently spilling,
// since overflow pages are deferred.
//
// Layout, all little-endian:
//
//   offset  size          field
//   0       2             column_count
//   2       2             flags (reserved, zero)
//   4       ceil(n/8)     null bitmap, bit i set == column i is NULL
//   ...     n             column type tags, one byte each
//   ...     variable      payload, non-NULL columns in column order
//
// Per-column payload encodings:
//
//   INTEGER  8 bytes, little-endian two's complement
//   REAL     8 bytes, IEEE-754 double, little-endian
//   TEXT     u32 byte length, then the bytes
//   VECTOR   u32 dimension, then dimension * 4 bytes of little-endian float32
//
// The type tags are stored even though the schema already knows them. That
// costs one byte per column and buys the ability to decode a record without
// consulting the catalog — which is what makes a corrupt or mismatched schema a
// decode error instead of a reinterpretation of the payload bytes.
//
// Vectors are stored as a contiguous run of float32 (SPEC 13) so a distance
// kernel can read them without a gather; DecodeVectorColumnInto copies that run
// into a caller-owned buffer for the search path.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "common/result.hpp"
#include "common/value.hpp"

namespace vectorlite {

// A decoded row. Always column_count wide, with NULLs present as null Values,
// so a column index from the schema indexes this directly.
using Row = std::vector<Value>;

// Encodes `values` into a fresh byte string.
[[nodiscard]] Result<std::vector<std::byte>> EncodeRecord(
    std::span<const Value> values);

// Decodes a whole record. Fails with kCorruptPage on a truncated or malformed
// record, which is what a checksum-clean but logically broken page looks like.
[[nodiscard]] Result<Row> DecodeRecord(std::span<const std::byte> bytes);

// Decodes a single column without materializing the rest of the record. The
// projection path uses this to skip columns it does not need, which matters
// when the skipped column is a 1536-dimensional vector.
[[nodiscard]] Result<Value> DecodeRecordColumn(std::span<const std::byte> bytes,
                                               std::uint16_t column_index);

[[nodiscard]] Result<std::uint16_t> RecordColumnCount(
    std::span<const std::byte> bytes);

// Copies a VECTOR column's components into `out`, which must be exactly the
// column's dimension wide. Fails with kTypeMismatch if the column is not a
// vector, kInvalidArgument if it is NULL or `out` is the wrong size.
//
// This exists so exact search can compute a distance without allocating per
// candidate (SPEC 6 rules that out on the hot path): the caller keeps one
// scratch buffer and reuses it for every row scanned.
//
// It copies rather than returning a view into the page because a record's
// float32 run sits at whatever offset the preceding columns leave it at, which
// is not guaranteed to be 4-byte aligned — and a misaligned float load is
// undefined behaviour, not merely slow.
[[nodiscard]] Status DecodeVectorColumnInto(std::span<const std::byte> bytes,
                                            std::uint16_t column_index,
                                            std::span<float> out);

// The declared dimension of a VECTOR column, for sizing that scratch buffer.
[[nodiscard]] Result<std::uint32_t> RecordVectorDimension(
    std::span<const std::byte> bytes, std::uint16_t column_index);

// Checks a row against a schema's declared column types before it is encoded.
// NULL satisfies any type; an INTEGER may widen into a REAL column; everything
// else must match exactly, and a vector must match the declared dimension.
[[nodiscard]] Status ValidateRowAgainstTypes(std::span<const Value> values,
                                             std::span<const ColumnType> types);

}  // namespace vectorlite
