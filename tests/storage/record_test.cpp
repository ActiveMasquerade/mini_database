// tests/storage/record_test.cpp
//
// The record codec (SPEC 12). The properties worth pinning are that a row
// survives the round trip unchanged, that NULLs are carried by the bitmap
// rather than by a payload placeholder, and that a malformed record is a clean
// kCorruptPage rather than a read past the end of the buffer.

#include "storage/record.hpp"

#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace vectorlite {
namespace {

std::vector<std::byte> Encode(const std::vector<Value>& values) {
  auto bytes = EncodeRecord(values);
  EXPECT_TRUE(bytes.has_value());
  return bytes.value_or(std::vector<std::byte>{});
}

TEST(RecordTest, RoundTripsEveryValueType) {
  const std::vector<Value> row = {
      Value::Integer(-42), Value::Real(1.5), Value::Text("hello"),
      Value::Vector({1.0F, 2.0F, 3.0F}), Value::Null()};

  const auto bytes = Encode(row);
  auto decoded = DecodeRecord(bytes);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  EXPECT_EQ(*decoded, row);
}

TEST(RecordTest, RoundTripsExtremeIntegers) {
  const std::vector<Value> row = {
      Value::Integer(std::numeric_limits<std::int64_t>::min()),
      Value::Integer(std::numeric_limits<std::int64_t>::max()),
      Value::Integer(0)};

  auto decoded = DecodeRecord(Encode(row));
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  EXPECT_EQ(*decoded, row);
}

TEST(RecordTest, EmptyTextIsDistinctFromNull) {
  const std::vector<Value> row = {Value::Text(""), Value::Null()};
  auto decoded = DecodeRecord(Encode(row));
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  ASSERT_EQ(decoded->size(), 2U);
  EXPECT_EQ((*decoded)[0].type(), ValueType::kText);
  EXPECT_TRUE((*decoded)[0].text().empty());
  EXPECT_TRUE((*decoded)[1].is_null());
}

TEST(RecordTest, NullsCostNoPayloadBytes) {
  // Nine columns forces a two-byte null bitmap, which is where an off-by-one
  // in the bitmap sizing would show up.
  std::vector<Value> nulls(9, Value::Null());
  std::vector<Value> integers;
  for (int i = 0; i < 9; ++i) {
    integers.push_back(Value::Integer(i));
  }

  const auto null_bytes = Encode(nulls);
  const auto integer_bytes = Encode(integers);
  EXPECT_EQ(integer_bytes.size(), null_bytes.size() + 9 * 8);

  auto decoded = DecodeRecord(null_bytes);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  EXPECT_EQ(*decoded, nulls);
}

TEST(RecordTest, RoundTripsAnEmptyRow) {
  auto decoded = DecodeRecord(Encode({}));
  ASSERT_TRUE(decoded.has_value()) << decoded.error().ToString();
  EXPECT_TRUE(decoded->empty());
}

TEST(RecordTest, DecodesASingleColumnWithoutTheRest) {
  const std::vector<Value> row = {Value::Integer(7), Value::Text("middle"),
                                  Value::Real(2.25), Value::Null(),
                                  Value::Text("last")};
  const auto bytes = Encode(row);

  for (std::uint16_t i = 0; i < row.size(); ++i) {
    auto value = DecodeRecordColumn(bytes, i);
    ASSERT_TRUE(value.has_value()) << value.error().ToString();
    EXPECT_EQ(*value, row[i]) << "column " << i;
  }
}

TEST(RecordTest, ReportsColumnCount) {
  const auto bytes = Encode({Value::Integer(1), Value::Null()});
  auto count = RecordColumnCount(bytes);
  ASSERT_TRUE(count.has_value()) << count.error().ToString();
  EXPECT_EQ(*count, 2U);
}

TEST(RecordTest, DecodingAColumnPastTheEndFails) {
  const auto bytes = Encode({Value::Integer(1)});
  auto value = DecodeRecordColumn(bytes, 5);
  ASSERT_FALSE(value.has_value());
  EXPECT_EQ(value.error().code(), ErrorCode::kColumnNotFound);
}

TEST(RecordTest, TruncatedRecordsFailCleanly) {
  const auto bytes =
      Encode({Value::Integer(1), Value::Text("some text"), Value::Real(3.0)});
  // Every proper prefix must be rejected rather than read past its end.
  for (std::size_t length = 0; length < bytes.size(); ++length) {
    auto decoded =
        DecodeRecord(std::span<const std::byte>(bytes).first(length));
    EXPECT_FALSE(decoded.has_value()) << "prefix of length " << length;
    if (!decoded) {
      EXPECT_EQ(decoded.error().code(), ErrorCode::kCorruptPage);
    }
  }
}

// --- Vector columns (SPEC 13) ---------------------------------------------

TEST(RecordTest, CopiesAVectorColumnIntoCallerStorage) {
  const std::vector<float> embedding = {0.5F, -0.25F, 1.0F, 0.0F};
  const std::vector<Value> row = {Value::Integer(1), Value::Vector(embedding),
                                  Value::Text("tail")};
  const auto bytes = Encode(row);

  auto dim = RecordVectorDimension(bytes, 1);
  ASSERT_TRUE(dim.has_value()) << dim.error().ToString();
  ASSERT_EQ(*dim, embedding.size());

  std::vector<float> out(*dim);
  auto status = DecodeVectorColumnInto(bytes, 1, out);
  ASSERT_TRUE(status.has_value()) << status.error().ToString();
  EXPECT_EQ(out, embedding);
}

TEST(RecordTest, VectorCopyRejectsAWrongSizedDestination) {
  const auto bytes = Encode({Value::Vector({1.0F, 2.0F})});
  std::vector<float> out(3);
  auto status = DecodeVectorColumnInto(bytes, 0, out);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kInvalidArgument);
}

TEST(RecordTest, VectorAccessorsRejectNonVectorColumns) {
  const auto bytes = Encode({Value::Integer(1), Value::Null()});

  std::vector<float> out(1);
  auto mismatched = DecodeVectorColumnInto(bytes, 0, out);
  ASSERT_FALSE(mismatched.has_value());
  EXPECT_EQ(mismatched.error().code(), ErrorCode::kTypeMismatch);

  auto null_column = DecodeVectorColumnInto(bytes, 1, out);
  ASSERT_FALSE(null_column.has_value());
  EXPECT_EQ(null_column.error().code(), ErrorCode::kInvalidArgument);
}

// --- Schema validation ------------------------------------------------------

TEST(RecordTest, ValidationAcceptsMatchingRows) {
  const std::vector<ColumnType> types = {
      ColumnType::Integer(), ColumnType::Text(), ColumnType::Vector(384)};
  const std::vector<Value> row = {Value::Integer(1), Value::Text("x"),
                                  Value::Vector(std::vector<float>(384, 0.0F))};
  EXPECT_TRUE(ValidateRowAgainstTypes(row, types).has_value());
}

TEST(RecordTest, ValidationAcceptsNullForAnyType) {
  const std::vector<ColumnType> types = {ColumnType::Vector(384)};
  const std::vector<Value> row = {Value::Null()};
  EXPECT_TRUE(ValidateRowAgainstTypes(row, types).has_value());
}

TEST(RecordTest, ValidationWidensIntegerIntoRealColumn) {
  const std::vector<ColumnType> types = {ColumnType::Real()};
  const std::vector<Value> row = {Value::Integer(3)};
  EXPECT_TRUE(ValidateRowAgainstTypes(row, types).has_value());
}

TEST(RecordTest, ValidationRejectsAWrongVectorDimension) {
  const std::vector<ColumnType> types = {ColumnType::Vector(768)};
  const std::vector<Value> row = {Value::Vector(std::vector<float>(384, 1.0F))};
  auto status = ValidateRowAgainstTypes(row, types);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kTypeMismatch);
}

TEST(RecordTest, ValidationRejectsAnArityMismatch) {
  const std::vector<ColumnType> types = {ColumnType::Integer()};
  const std::vector<Value> row = {Value::Integer(1), Value::Integer(2)};
  auto status = ValidateRowAgainstTypes(row, types);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kConstraintViolation);
}

}  // namespace
}  // namespace vectorlite
