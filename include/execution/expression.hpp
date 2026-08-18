// include/execution/expression.hpp
//
// Expression evaluation for the execution engine (SPEC 5.4).
//
// The parser produces expressions that name columns; an operator holds rows
// that are positional. Binding is what connects the two, and it happens once
// when the operator tree is built rather than per row — resolving a column name
// inside Next() would put a string comparison on the hot path of every scan.

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/result.hpp"
#include "common/value.hpp"
#include "parser/ast.hpp"
#include "storage/record.hpp"

namespace vectorlite {

// Names the columns of the rows an expression will be evaluated against, in
// row order. `table` is set so a qualified reference (`docs.id`) resolves, and
// an unqualified one matches on column name alone.
struct ColumnBinding {
  std::string table;
  std::string column;
};

// Builds the binding list for a table's rows.
[[nodiscard]] std::vector<ColumnBinding> BindingsFor(const TableSchema& schema);

// Resolves every column reference in `expression` against `bindings`, failing
// with kColumnNotFound for an unknown column and kInvalidArgument for an
// ambiguous one. Call this once at plan-build time; evaluation then assumes
// resolution already succeeded.
[[nodiscard]] Status ResolveExpression(const Expression& expression,
                                       std::span<const ColumnBinding> bindings);

struct EvalContext {
  std::span<const Value> row;
  std::span<const ColumnBinding> bindings;
  // Values bound to `?` placeholders, indexed by the parameter's position.
  std::span<const Value> parameters;
};

[[nodiscard]] Result<Value> EvaluateExpression(const Expression& expression,
                                               const EvalContext& context);

// SQL's three-valued logic collapsed to the two-valued question a WHERE clause
// actually asks: does this row qualify? NULL and unknown both answer no, which
// is why this is IsTrue rather than a tri-state — the caller never has a third
// branch to take.
[[nodiscard]] bool IsTrue(const Value& value) noexcept;

// Index of the column a reference names, or nullopt when it names none.
[[nodiscard]] std::optional<std::uint16_t> ResolveColumn(
    const ColumnRefExpr& reference, std::span<const ColumnBinding> bindings);

// Highest parameter index used by an expression, plus one; zero when it uses
// none. Lets a caller check it supplied enough parameters before executing.
[[nodiscard]] std::uint16_t CountParameters(const Expression& expression);

}  // namespace vectorlite
