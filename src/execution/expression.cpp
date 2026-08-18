#include "execution/expression.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <variant>

namespace vectorlite {
namespace {

[[nodiscard]] Result<Value> ApplyArithmetic(BinaryOp op, const Value& left,
                                            const Value& right) {
  if (left.is_null() || right.is_null()) {
    return Value::Null();
  }
  if (!left.IsNumeric() || !right.IsNumeric()) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "arithmetic requires numeric operands, got " +
                         std::string(ValueTypeName(left.type())) + " and " +
                         std::string(ValueTypeName(right.type())));
  }

  // Integer arithmetic stays integral; mixing in a real widens the result.
  // Doing it the other way would turn `id + 1` into a real and stop it from
  // matching an integer key.
  const bool integral =
      left.type() == ValueType::kInteger && right.type() == ValueType::kInteger;
  if (integral) {
    const std::int64_t a = left.integer();
    const std::int64_t b = right.integer();
    switch (op) {
      case BinaryOp::kAdd:
        return Value::Integer(a + b);
      case BinaryOp::kSubtract:
        return Value::Integer(a - b);
      case BinaryOp::kMultiply:
        return Value::Integer(a * b);
      case BinaryOp::kDivide:
        if (b == 0) {
          return MakeError(ErrorCode::kInvalidArgument, "division by zero");
        }
        return Value::Integer(a / b);
      default:
        break;
    }
  }

  auto a = left.AsDouble();
  auto b = right.AsDouble();
  if (!a.has_value()) {
    return MakeError(a.error());
  }
  if (!b.has_value()) {
    return MakeError(b.error());
  }
  switch (op) {
    case BinaryOp::kAdd:
      return Value::Real(*a + *b);
    case BinaryOp::kSubtract:
      return Value::Real(*a - *b);
    case BinaryOp::kMultiply:
      return Value::Real(*a * *b);
    case BinaryOp::kDivide:
      if (*b == 0.0) {
        return MakeError(ErrorCode::kInvalidArgument, "division by zero");
      }
      return Value::Real(*a / *b);
    default:
      break;
  }
  return MakeError(ErrorCode::kInternal, "not an arithmetic operator");
}

[[nodiscard]] Value ApplyComparison(BinaryOp op, const Value& left,
                                    const Value& right) {
  // Any comparison with NULL is unknown, which the boolean layer treats as
  // false. `IS NULL` exists precisely because `= NULL` cannot answer this.
  if (left.is_null() || right.is_null()) {
    return Value::Null();
  }
  const std::strong_ordering ordering = CompareValues(left, right);
  bool result = false;
  switch (op) {
    case BinaryOp::kEqual:
      result = ordering == std::strong_ordering::equal;
      break;
    case BinaryOp::kNotEqual:
      result = ordering != std::strong_ordering::equal;
      break;
    case BinaryOp::kLess:
      result = ordering == std::strong_ordering::less;
      break;
    case BinaryOp::kLessEqual:
      result = ordering != std::strong_ordering::greater;
      break;
    case BinaryOp::kGreater:
      result = ordering == std::strong_ordering::greater;
      break;
    case BinaryOp::kGreaterEqual:
      result = ordering != std::strong_ordering::less;
      break;
    default:
      break;
  }
  return Value::Integer(result ? 1 : 0);
}

// Cosine distance between two vectors of equal dimension, in [0, 2].
// The vector subsystem owns the optimized kernel (M8/M10); this is the
// fallback used when a distance appears in an ordinary expression rather than
// driving a VectorScan.
[[nodiscard]] Result<Value> ApplyVectorDistance(const Value& left,
                                                const Value& right) {
  if (left.is_null() || right.is_null()) {
    return Value::Null();
  }
  if (left.type() != ValueType::kVector || right.type() != ValueType::kVector) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "<=> requires two vectors, got " +
                         std::string(ValueTypeName(left.type())) + " and " +
                         std::string(ValueTypeName(right.type())));
  }
  const auto& a = left.vector();
  const auto& b = right.vector();
  if (a.size() != b.size()) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "<=> requires vectors of equal dimension, got " +
                         std::to_string(a.size()) + " and " +
                         std::to_string(b.size()));
  }

  double dot = 0.0;
  double norm_a = 0.0;
  double norm_b = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    norm_a += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    norm_b += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (norm_a == 0.0 || norm_b == 0.0) {
    // A zero vector has no direction, so cosine similarity is undefined.
    // Reporting maximum distance keeps such a row sortable and last.
    return Value::Real(1.0);
  }
  return Value::Real(1.0 - dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
}

}  // namespace

std::vector<ColumnBinding> BindingsFor(const TableSchema& schema) {
  std::vector<ColumnBinding> bindings;
  bindings.reserve(schema.columns.size());
  for (const ColumnSchema& column : schema.columns) {
    bindings.push_back(ColumnBinding{schema.name, column.name});
  }
  return bindings;
}

std::optional<std::uint16_t> ResolveColumn(
    const ColumnRefExpr& reference, std::span<const ColumnBinding> bindings) {
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    if (bindings[i].column != reference.column) {
      continue;
    }
    // An unqualified reference matches on column name; a qualified one must
    // also agree on the table.
    if (!reference.table.empty() && bindings[i].table != reference.table) {
      continue;
    }
    return static_cast<std::uint16_t>(i);
  }
  return std::nullopt;
}

Status ResolveExpression(const Expression& expression,
                         std::span<const ColumnBinding> bindings) {
  return std::visit(
      [&bindings](const auto& node) -> Status {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ColumnRefExpr>) {
          if (!ResolveColumn(node, bindings).has_value()) {
            const std::string name = node.table.empty()
                                         ? node.column
                                         : node.table + "." + node.column;
            return MakeError(ErrorCode::kColumnNotFound,
                             "no such column: " + name);
          }
          return Ok();
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          return ResolveExpression(*node.operand, bindings);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          if (auto status = ResolveExpression(*node.left, bindings);
              !status.has_value()) {
            return status;
          }
          return ResolveExpression(*node.right, bindings);
        } else if constexpr (std::is_same_v<T, IsNullExpr>) {
          return ResolveExpression(*node.operand, bindings);
        } else if constexpr (std::is_same_v<T, BetweenExpr>) {
          if (auto status = ResolveExpression(*node.operand, bindings);
              !status.has_value()) {
            return status;
          }
          if (auto status = ResolveExpression(*node.lower, bindings);
              !status.has_value()) {
            return status;
          }
          return ResolveExpression(*node.upper, bindings);
        } else {
          // Literals and parameters name nothing to resolve.
          return Ok();
        }
      },
      expression.node);
}

std::uint16_t CountParameters(const Expression& expression) {
  return std::visit(
      [](const auto& node) -> std::uint16_t {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ParameterExpr>) {
          return static_cast<std::uint16_t>(node.index + 1);
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          return CountParameters(*node.operand);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          return std::max(CountParameters(*node.left),
                          CountParameters(*node.right));
        } else if constexpr (std::is_same_v<T, IsNullExpr>) {
          return CountParameters(*node.operand);
        } else if constexpr (std::is_same_v<T, BetweenExpr>) {
          return std::max({CountParameters(*node.operand),
                           CountParameters(*node.lower),
                           CountParameters(*node.upper)});
        } else {
          return 0;
        }
      },
      expression.node);
}

bool IsTrue(const Value& value) noexcept {
  switch (value.type()) {
    case ValueType::kInteger:
      return value.integer() != 0;
    case ValueType::kReal:
      return value.real() != 0.0;
    case ValueType::kText:
      return !value.text().empty();
    case ValueType::kVector:
      return !value.vector().empty();
    case ValueType::kNull:
      return false;
  }
  return false;
}

Result<Value> EvaluateExpression(const Expression& expression,
                                 const EvalContext& context) {
  return std::visit(
      [&context](const auto& node) -> Result<Value> {
        using T = std::decay_t<decltype(node)>;

        if constexpr (std::is_same_v<T, LiteralExpr>) {
          return node.value;

        } else if constexpr (std::is_same_v<T, ColumnRefExpr>) {
          const auto index = ResolveColumn(node, context.bindings);
          if (!index.has_value() || *index >= context.row.size()) {
            const std::string name = node.table.empty()
                                         ? node.column
                                         : node.table + "." + node.column;
            return MakeError(ErrorCode::kColumnNotFound,
                             "no such column: " + name);
          }
          return context.row[*index];

        } else if constexpr (std::is_same_v<T, ParameterExpr>) {
          if (node.index >= context.parameters.size()) {
            return MakeError(
                ErrorCode::kInvalidArgument,
                "no value bound for parameter ?" + std::to_string(node.index));
          }
          return context.parameters[node.index];

        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          auto operand = EvaluateExpression(*node.operand, context);
          if (!operand.has_value()) {
            return operand;
          }
          if (node.op == UnaryOp::kNot) {
            if (operand->is_null()) {
              return Value::Null();
            }
            return Value::Integer(IsTrue(*operand) ? 0 : 1);
          }
          if (operand->is_null()) {
            return Value::Null();
          }
          if (operand->type() == ValueType::kInteger) {
            return Value::Integer(-operand->integer());
          }
          if (operand->type() == ValueType::kReal) {
            return Value::Real(-operand->real());
          }
          return MakeError(ErrorCode::kTypeMismatch,
                           "unary '-' requires a numeric operand");

        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          // AND and OR short-circuit, so their operands are evaluated lazily;
          // this also means `a = 0 AND 1/a > 1` does not divide by zero.
          if (node.op == BinaryOp::kAnd || node.op == BinaryOp::kOr) {
            auto left = EvaluateExpression(*node.left, context);
            if (!left.has_value()) {
              return left;
            }
            const bool left_true = IsTrue(*left);
            if (node.op == BinaryOp::kAnd && !left_true) {
              return Value::Integer(0);
            }
            if (node.op == BinaryOp::kOr && left_true) {
              return Value::Integer(1);
            }
            auto right = EvaluateExpression(*node.right, context);
            if (!right.has_value()) {
              return right;
            }
            return Value::Integer(IsTrue(*right) ? 1 : 0);
          }

          auto left = EvaluateExpression(*node.left, context);
          if (!left.has_value()) {
            return left;
          }
          auto right = EvaluateExpression(*node.right, context);
          if (!right.has_value()) {
            return right;
          }
          if (IsComparison(node.op)) {
            return ApplyComparison(node.op, *left, *right);
          }
          if (node.op == BinaryOp::kVectorDistance) {
            return ApplyVectorDistance(*left, *right);
          }
          return ApplyArithmetic(node.op, *left, *right);

        } else if constexpr (std::is_same_v<T, IsNullExpr>) {
          auto operand = EvaluateExpression(*node.operand, context);
          if (!operand.has_value()) {
            return operand;
          }
          const bool is_null = operand->is_null();
          return Value::Integer((is_null != node.negated) ? 1 : 0);

        } else {
          static_assert(std::is_same_v<T, BetweenExpr>);
          auto operand = EvaluateExpression(*node.operand, context);
          if (!operand.has_value()) {
            return operand;
          }
          auto lower = EvaluateExpression(*node.lower, context);
          if (!lower.has_value()) {
            return lower;
          }
          auto upper = EvaluateExpression(*node.upper, context);
          if (!upper.has_value()) {
            return upper;
          }
          if (operand->is_null() || lower->is_null() || upper->is_null()) {
            return Value::Null();
          }
          const bool within =
              CompareValues(*operand, *lower) != std::strong_ordering::less &&
              CompareValues(*operand, *upper) != std::strong_ordering::greater;
          return Value::Integer((within != node.negated) ? 1 : 0);
        }
      },
      expression.node);
}

}  // namespace vectorlite
