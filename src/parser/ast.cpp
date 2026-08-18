#include "parser/ast.hpp"

#include <string>
#include <variant>

namespace vectorlite {

std::string_view BinaryOpSymbol(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::kEqual:
      return "=";
    case BinaryOp::kNotEqual:
      return "<>";
    case BinaryOp::kLess:
      return "<";
    case BinaryOp::kLessEqual:
      return "<=";
    case BinaryOp::kGreater:
      return ">";
    case BinaryOp::kGreaterEqual:
      return ">=";
    case BinaryOp::kAnd:
      return "AND";
    case BinaryOp::kOr:
      return "OR";
    case BinaryOp::kAdd:
      return "+";
    case BinaryOp::kSubtract:
      return "-";
    case BinaryOp::kMultiply:
      return "*";
    case BinaryOp::kDivide:
      return "/";
    case BinaryOp::kVectorDistance:
      return "<=>";
  }
  return "?";
}

std::string_view UnaryOpSymbol(UnaryOp op) noexcept {
  switch (op) {
    case UnaryOp::kNot:
      return "NOT";
    case UnaryOp::kNegate:
      return "-";
  }
  return "?";
}

bool IsComparison(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::kEqual:
    case BinaryOp::kNotEqual:
    case BinaryOp::kLess:
    case BinaryOp::kLessEqual:
    case BinaryOp::kGreater:
    case BinaryOp::kGreaterEqual:
      return true;
    default:
      return false;
  }
}

std::string Expression::ToString() const {
  // Every composite node is fully parenthesized. That makes the rendering ugly
  // as SQL but unambiguous as a description of the parse, which is what the
  // precedence tests and the planner's golden files actually check.
  return std::visit(
      [](const auto& expression) -> std::string {
        using T = std::decay_t<decltype(expression)>;
        if constexpr (std::is_same_v<T, LiteralExpr>) {
          return expression.value.ToString();
        } else if constexpr (std::is_same_v<T, ColumnRefExpr>) {
          return expression.table.empty()
                     ? expression.column
                     : expression.table + "." + expression.column;
        } else if constexpr (std::is_same_v<T, ParameterExpr>) {
          return "?" + std::to_string(expression.index);
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          return "(" + std::string(UnaryOpSymbol(expression.op)) + " " +
                 expression.operand->ToString() + ")";
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          return "(" + expression.left->ToString() + " " +
                 std::string(BinaryOpSymbol(expression.op)) + " " +
                 expression.right->ToString() + ")";
        } else if constexpr (std::is_same_v<T, IsNullExpr>) {
          return "(" + expression.operand->ToString() +
                 (expression.negated ? " IS NOT NULL)" : " IS NULL)");
        } else {
          static_assert(std::is_same_v<T, BetweenExpr>);
          return "(" + expression.operand->ToString() +
                 (expression.negated ? " NOT BETWEEN " : " BETWEEN ") +
                 expression.lower->ToString() + " AND " +
                 expression.upper->ToString() + ")";
        }
      },
      node);
}

std::string_view Statement::KindName() const noexcept {
  return std::visit(
      [](const auto& statement) -> std::string_view {
        using T = std::decay_t<decltype(statement)>;
        if constexpr (std::is_same_v<T, CreateTableStatement>) {
          return "CREATE TABLE";
        } else if constexpr (std::is_same_v<T, CreateIndexStatement>) {
          return "CREATE INDEX";
        } else if constexpr (std::is_same_v<T, InsertStatement>) {
          return "INSERT";
        } else if constexpr (std::is_same_v<T, UpdateStatement>) {
          return "UPDATE";
        } else if constexpr (std::is_same_v<T, DeleteStatement>) {
          return "DELETE";
        } else if constexpr (std::is_same_v<T, SelectStatement>) {
          return "SELECT";
        } else if constexpr (std::is_same_v<T, TransactionStatement>) {
          return "transaction control";
        } else {
          static_assert(std::is_same_v<T, ExplainStatement>);
          return "EXPLAIN";
        }
      },
      node);
}

}  // namespace vectorlite
