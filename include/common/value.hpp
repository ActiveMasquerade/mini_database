// include/common/value.hpp
//
// The engine's value vocabulary: the types a column can have (SPEC 12, SPEC 13)
// and the runtime values that flow through records, rows, and expressions.
//
// This lives in common/ because it is genuinely shared: the parser produces
// literals as Values, the catalog records ColumnTypes, the record codec encodes
// Values, and the execution engine evaluates expressions over them. Putting it
// anywhere else would make one of those subsystems depend on another purely to
// name a value, which SPEC 4.1 forbids.
//
// Values carry their own type tag rather than relying on the schema, so a
// decoded record is self-describing and a corrupt schema cannot be made to
// reinterpret payload bytes as the wrong type.

#pragma once

#include <compare>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "common/result.hpp"

namespace vectorlite {

// The tag order is part of the on-disk record format (SPEC 12 stores column
// types in the record header), so values are appended, never renumbered.
enum class ValueType : std::uint8_t {
  kNull = 0,
  kInteger = 1,
  kReal = 2,
  kText = 3,
  kVector = 4,
};

[[nodiscard]] std::string_view ValueTypeName(ValueType type) noexcept;

// SPEC 13 fixes the three permitted embedding widths; anything else needs an
// RFC, so the check is centralized here rather than repeated at each caller.
[[nodiscard]] constexpr bool IsSupportedVectorDim(std::uint32_t dim) noexcept {
  return dim == 384 || dim == 768 || dim == 1536;
}

// A column's declared type. Only vectors carry a parameter, so this is a tag
// plus a dimension rather than a variant.
struct ColumnType {
  ValueType type = ValueType::kNull;
  std::uint32_t vector_dim = 0;

  [[nodiscard]] static constexpr ColumnType Integer() noexcept {
    return {ValueType::kInteger, 0};
  }
  [[nodiscard]] static constexpr ColumnType Real() noexcept {
    return {ValueType::kReal, 0};
  }
  [[nodiscard]] static constexpr ColumnType Text() noexcept {
    return {ValueType::kText, 0};
  }
  [[nodiscard]] static constexpr ColumnType Vector(std::uint32_t dim) noexcept {
    return {ValueType::kVector, dim};
  }

  // "INTEGER", "TEXT", "VECTOR(384)" — the form used in EXPLAIN output and
  // error messages.
  [[nodiscard]] std::string ToString() const;

  friend bool operator==(const ColumnType&, const ColumnType&) = default;
};

// A single runtime value. NULL is a state of the value, not a separate type, so
// a row is always a full-width vector of Values and column indices stay stable.
class Value {
 public:
  Value() = default;  // NULL

  [[nodiscard]] static Value Null() noexcept { return Value(); }
  [[nodiscard]] static Value Integer(std::int64_t v) { return Value(v); }
  [[nodiscard]] static Value Real(double v) { return Value(v); }
  [[nodiscard]] static Value Text(std::string v) { return Value(std::move(v)); }
  [[nodiscard]] static Value Vector(std::vector<float> v) {
    return Value(std::move(v));
  }

  [[nodiscard]] ValueType type() const noexcept {
    return static_cast<ValueType>(data_.index());
  }
  [[nodiscard]] bool is_null() const noexcept {
    return type() == ValueType::kNull;
  }

  // Preconditions: type() matches. Callers that cannot guarantee that should
  // use the As* accessors below, which check.
  [[nodiscard]] std::int64_t integer() const { return std::get<1>(data_); }
  [[nodiscard]] double real() const { return std::get<2>(data_); }
  [[nodiscard]] const std::string& text() const { return std::get<3>(data_); }
  [[nodiscard]] const std::vector<float>& vector() const {
    return std::get<4>(data_);
  }

  // Numeric coercion for expression evaluation: an integer used where a real is
  // wanted widens, but text never silently becomes a number (SPEC 17 prefers a
  // kTypeMismatch over a surprising conversion).
  [[nodiscard]] bool IsNumeric() const noexcept {
    return type() == ValueType::kInteger || type() == ValueType::kReal;
  }
  [[nodiscard]] Result<double> AsDouble() const;
  [[nodiscard]] Result<std::int64_t> AsInteger() const;

  // Renders for EXPLAIN, logs, and test failure messages. Text is quoted so an
  // empty string is distinguishable from NULL.
  [[nodiscard]] std::string ToString() const;

  friend bool operator==(const Value& lhs, const Value& rhs) = default;

 private:
  template <typename T>
  explicit Value(T v) : data_(std::move(v)) {}

  // Alternative order defines ValueType's numeric values; see type().
  std::variant<std::monostate, std::int64_t, double, std::string,
               std::vector<float>>
      data_;
};

// The engine's single total order over values, used by ORDER BY, by comparison
// predicates, and by the index-key encoder.
//
// NULL sorts below every non-NULL value, and integers and reals compare
// numerically against each other so `WHERE price > 10` behaves the same for a
// REAL and an INTEGER column. Values of otherwise unrelated types fall back to
// comparing their type tags, which keeps the order total — a requirement for
// Sort, not a claim that comparing a text to a vector is meaningful.
//
// NaN is ordered below every other real. IEEE says NaN compares unequal to
// itself, which would make Sort's comparator non-transitive and its behaviour
// undefined; a total order that puts NaN somewhere definite is the standard fix
// and matches what SQLite does.
[[nodiscard]] std::strong_ordering CompareValues(const Value& lhs,
                                                 const Value& rhs) noexcept;

}  // namespace vectorlite
