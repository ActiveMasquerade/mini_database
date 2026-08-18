#include "common/value.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>

namespace vectorlite {
namespace {

// Ranks a real for the total order described in CompareValues: NaN below every
// number, everything else by value.
[[nodiscard]] std::strong_ordering CompareDoubles(double lhs,
                                                  double rhs) noexcept {
  const bool lhs_nan = std::isnan(lhs);
  const bool rhs_nan = std::isnan(rhs);
  if (lhs_nan || rhs_nan) {
    if (lhs_nan && rhs_nan) {
      return std::strong_ordering::equal;
    }
    return lhs_nan ? std::strong_ordering::less : std::strong_ordering::greater;
  }
  if (lhs < rhs) {
    return std::strong_ordering::less;
  }
  if (lhs > rhs) {
    return std::strong_ordering::greater;
  }
  return std::strong_ordering::equal;
}

// Integers are compared against reals by widening the integer. Beyond 2^53 that
// widening is lossy, so two distinct int64s can compare equal to the same
// double; comparing the integers directly first avoids that whenever both sides
// are integers, which is the case that actually occurs in a key comparison.
[[nodiscard]] std::strong_ordering CompareNumeric(const Value& lhs,
                                                  const Value& rhs) noexcept {
  if (lhs.type() == ValueType::kInteger && rhs.type() == ValueType::kInteger) {
    return lhs.integer() <=> rhs.integer();
  }
  const double lhs_d = lhs.type() == ValueType::kInteger
                           ? static_cast<double>(lhs.integer())
                           : lhs.real();
  const double rhs_d = rhs.type() == ValueType::kInteger
                           ? static_cast<double>(rhs.integer())
                           : rhs.real();
  return CompareDoubles(lhs_d, rhs_d);
}

}  // namespace

std::string_view ValueTypeName(ValueType type) noexcept {
  switch (type) {
    case ValueType::kNull:
      return "NULL";
    case ValueType::kInteger:
      return "INTEGER";
    case ValueType::kReal:
      return "REAL";
    case ValueType::kText:
      return "TEXT";
    case ValueType::kVector:
      return "VECTOR";
  }
  return "UNKNOWN";
}

std::string ColumnType::ToString() const {
  if (type == ValueType::kVector) {
    return "VECTOR(" + std::to_string(vector_dim) + ")";
  }
  return std::string(ValueTypeName(type));
}

Result<double> Value::AsDouble() const {
  switch (type()) {
    case ValueType::kInteger:
      return static_cast<double>(integer());
    case ValueType::kReal:
      return real();
    default:
      return MakeError(ErrorCode::kTypeMismatch,
                       "expected a numeric value, got " +
                           std::string(ValueTypeName(type())));
  }
}

Result<std::int64_t> Value::AsInteger() const {
  switch (type()) {
    case ValueType::kInteger:
      return integer();
    case ValueType::kReal: {
      const double v = real();
      // Rejecting a non-integral real rather than truncating keeps
      // `WHERE id = 1.5` from silently matching row 1.
      if (!std::isfinite(v) || v != std::trunc(v) ||
          v < static_cast<double>(std::numeric_limits<std::int64_t>::min()) ||
          v > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
        return MakeError(ErrorCode::kTypeMismatch,
                         "real value is not an exact integer");
      }
      return static_cast<std::int64_t>(v);
    }
    default:
      return MakeError(ErrorCode::kTypeMismatch,
                       "expected an integer value, got " +
                           std::string(ValueTypeName(type())));
  }
}

std::string Value::ToString() const {
  switch (type()) {
    case ValueType::kNull:
      return "NULL";
    case ValueType::kInteger:
      return std::to_string(integer());
    case ValueType::kReal: {
      // %g rather than std::to_string, which pads to six decimals and turns
      // 1.5 into "1.500000" in every EXPLAIN and test failure message.
      std::array<char, 32> buffer{};
      const int written =
          std::snprintf(buffer.data(), buffer.size(), "%g", real());
      return written > 0
                 ? std::string(buffer.data(), static_cast<std::size_t>(written))
                 : std::string("<real>");
    }
    case ValueType::kText:
      return "'" + text() + "'";
    case ValueType::kVector:
      return "VECTOR[" + std::to_string(vector().size()) + "]";
  }
  return "<invalid>";
}

std::strong_ordering CompareValues(const Value& lhs,
                                   const Value& rhs) noexcept {
  if (lhs.is_null() || rhs.is_null()) {
    return static_cast<std::uint8_t>(lhs.type()) <=>
           static_cast<std::uint8_t>(rhs.type());
  }
  if (lhs.IsNumeric() && rhs.IsNumeric()) {
    return CompareNumeric(lhs, rhs);
  }
  if (lhs.type() != rhs.type()) {
    return static_cast<std::uint8_t>(lhs.type()) <=>
           static_cast<std::uint8_t>(rhs.type());
  }
  if (lhs.type() == ValueType::kText) {
    const int cmp = lhs.text().compare(rhs.text());
    return cmp < 0   ? std::strong_ordering::less
           : cmp > 0 ? std::strong_ordering::greater
                     : std::strong_ordering::equal;
  }
  // Vectors: dimension first, then component-wise. Not a meaningful similarity
  // order, just a deterministic one so Sort stays well-defined.
  const auto& lhs_v = lhs.vector();
  const auto& rhs_v = rhs.vector();
  if (lhs_v.size() != rhs_v.size()) {
    return lhs_v.size() <=> rhs_v.size();
  }
  for (std::size_t i = 0; i < lhs_v.size(); ++i) {
    const auto cmp = CompareDoubles(static_cast<double>(lhs_v[i]),
                                    static_cast<double>(rhs_v[i]));
    if (cmp != std::strong_ordering::equal) {
      return cmp;
    }
  }
  return std::strong_ordering::equal;
}

}  // namespace vectorlite
