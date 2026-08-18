// include/planner/plan.hpp
//
// The physical plan (SPEC 5.3): what the planner produces and the execution
// engine consumes.
//
// This is a separate representation rather than an operator tree because the
// architecture in SPEC 3 puts a physical plan between the two layers, and
// because SPEC 18 asks for golden-file comparison of plan shape — which needs a
// plan that can be built and printed without opening a table, allocating a
// cursor, or touching the pager. `ToString()` is that rendering, and it is a
// test contract: changing its wording changes the golden files.
//
// A node names AST expressions by pointer rather than owning them. The
// statement outlives the plan in every caller (both are locals of one Execute
// call), and copying the expression tree per plan would buy nothing.
//
// The variant-of-payloads shape mirrors parser/ast.hpp, so a reader who knows
// how a Statement is put together already knows how a PlanNode is.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "common/value.hpp"
#include "parser/ast.hpp"

namespace vectorlite {

// The part of a WHERE clause an access path absorbed, expressed as column
// values rather than encoded keys: the planner decides *what* to scan between,
// and the execution engine — which is where table and index schemas turn values
// into keys — decides how to encode it.
//
// `equality` pins the leading key columns. `lower` and `upper` bound the column
// immediately after them, and are inclusive: a strict inequality is either
// tightened to an inclusive one (integers, where the next value is known) or
// left in the residual predicate (text, where it is not).
struct ScanRange {
  std::vector<Value> equality;
  std::optional<Value> lower;
  std::optional<Value> upper;

  [[nodiscard]] bool unbounded() const noexcept {
    return equality.empty() && !lower.has_value() && !upper.has_value();
  }
  // True when the range names one point in the key space, which is what makes
  // a lookup on a unique index a single descent.
  [[nodiscard]] bool is_point() const noexcept {
    return !equality.empty() && !lower.has_value() && !upper.has_value();
  }
  [[nodiscard]] std::string ToString(
      std::span<const std::string> columns) const;
};

struct PlanProjection {
  // Null for `*`, which expands to the input's columns.
  const Expression* expression = nullptr;
  std::string name;
};

struct PlanSortKey {
  const Expression* expression = nullptr;
  bool descending = false;
};

struct PlanAssignment {
  std::uint16_t column = 0;
  // Carried alongside the index so a rendered plan reads as SQL does; the
  // execution engine uses the index.
  std::string column_name;
  const Expression* value = nullptr;
};

// --- Node payloads -----------------------------------------------------------

struct SeqScanPlan {
  std::string table;
};

// A range over the table's own B+Tree. Chosen when the predicate constrains the
// primary key, which needs no secondary-index indirection.
struct PrimaryKeyScanPlan {
  std::string table;
  ScanRange range;
};

struct IndexScanPlan {
  std::string table;
  std::string index;
  // Copied from the index schema so a plan renders its bounds by column name
  // without the printer having to reach back into the catalog.
  std::vector<std::string> index_columns;
  ScanRange range;
};

// Whatever the access path could not absorb.
struct FilterPlan {
  const Expression* predicate = nullptr;
};

struct ProjectionPlan {
  std::vector<PlanProjection> items;
};

struct SortPlan {
  std::vector<PlanSortKey> keys;
};

struct LimitPlan {
  std::optional<std::int64_t> limit;
  std::optional<std::int64_t> offset;
};

// Exact cosine top-K (SPEC 14 phase 1) over its child's rows. SPEC 15's rule is
// visible here as a structural fact: the child is whatever the relational
// filtering produced, so the distance computation cannot run first.
struct VectorScanPlan {
  std::string column;
  std::uint16_t column_index = 0;
  // The query vector, evaluated at execution time. Usually a `?` parameter.
  const Expression* query = nullptr;
  std::size_t k = 0;
};

struct InsertPlan {
  std::string table;
  // Which table column each supplied value belongs to.
  std::vector<std::uint16_t> targets;
  std::vector<std::vector<const Expression*>> rows;
};

struct DeletePlan {
  std::string table;
};

struct UpdatePlan {
  std::string table;
  std::vector<PlanAssignment> assignments;
};

struct PlanNode;
using PlanNodePtr = std::unique_ptr<PlanNode>;

struct PlanNode {
  std::variant<SeqScanPlan, PrimaryKeyScanPlan, IndexScanPlan, FilterPlan,
               ProjectionPlan, SortPlan, LimitPlan, VectorScanPlan, InsertPlan,
               DeletePlan, UpdatePlan>
      node;
  std::vector<PlanNodePtr> children;

  // One line naming this node and its parameters, without its children.
  [[nodiscard]] std::string Describe() const;

  // The whole subtree, one node per line, two spaces of indent per level. This
  // is what the golden-plan tests in SPEC 18 compare against.
  [[nodiscard]] std::string ToString() const;

  [[nodiscard]] std::string_view KindName() const noexcept;
};

// Builds a node with the given payload and children.
template <typename Payload>
[[nodiscard]] PlanNodePtr MakePlan(Payload payload) {
  auto node = std::make_unique<PlanNode>();
  node->node = std::move(payload);
  return node;
}

template <typename Payload>
[[nodiscard]] PlanNodePtr MakePlan(Payload payload, PlanNodePtr child) {
  auto node = MakePlan(std::move(payload));
  node->children.push_back(std::move(child));
  return node;
}

}  // namespace vectorlite
