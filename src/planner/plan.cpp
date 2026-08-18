#include "planner/plan.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace vectorlite {
namespace {

// Names the key column a bound applies to. The equality values pin the leading
// columns, so a range applies to the one after them.
std::string ColumnAt(std::span<const std::string> columns, std::size_t index) {
  return index < columns.size() ? columns[index] : "?";
}

void AppendItems(std::string& text, const std::vector<PlanProjection>& items) {
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i > 0) {
      text += ", ";
    }
    text += items[i].expression == nullptr ? "*" : items[i].name;
  }
}

}  // namespace

std::string ScanRange::ToString(std::span<const std::string> columns) const {
  if (unbounded()) {
    return "full";
  }
  std::string text;
  for (std::size_t i = 0; i < equality.size(); ++i) {
    if (i > 0) {
      text += " AND ";
    }
    text += ColumnAt(columns, i) + " = " + equality[i].ToString();
  }

  if (lower.has_value() || upper.has_value()) {
    if (!text.empty()) {
      text += " AND ";
    }
    const std::string column = ColumnAt(columns, equality.size());
    if (lower.has_value() && upper.has_value()) {
      text += lower->ToString() + " <= " + column + " <= " + upper->ToString();
    } else if (lower.has_value()) {
      text += column + " >= " + lower->ToString();
    } else {
      text += column + " <= " + upper->ToString();
    }
  }
  return text;
}

std::string_view PlanNode::KindName() const noexcept {
  return std::visit(
      [](const auto& payload) -> std::string_view {
        using T = std::decay_t<decltype(payload)>;
        if constexpr (std::is_same_v<T, SeqScanPlan>) {
          return "SeqScan";
        } else if constexpr (std::is_same_v<T, PrimaryKeyScanPlan>) {
          return "PrimaryKeyScan";
        } else if constexpr (std::is_same_v<T, IndexScanPlan>) {
          return "IndexScan";
        } else if constexpr (std::is_same_v<T, FilterPlan>) {
          return "Filter";
        } else if constexpr (std::is_same_v<T, ProjectionPlan>) {
          return "Projection";
        } else if constexpr (std::is_same_v<T, SortPlan>) {
          return "Sort";
        } else if constexpr (std::is_same_v<T, LimitPlan>) {
          return "Limit";
        } else if constexpr (std::is_same_v<T, VectorScanPlan>) {
          return "VectorScan";
        } else if constexpr (std::is_same_v<T, InsertPlan>) {
          return "Insert";
        } else if constexpr (std::is_same_v<T, DeletePlan>) {
          return "Delete";
        } else {
          return "Update";
        }
      },
      node);
}

std::string PlanNode::Describe() const {
  return std::visit(
      [](const auto& payload) -> std::string {
        using T = std::decay_t<decltype(payload)>;

        if constexpr (std::is_same_v<T, SeqScanPlan>) {
          return "SeqScan(" + payload.table + ")";

        } else if constexpr (std::is_same_v<T, PrimaryKeyScanPlan>) {
          // The primary key is one column, and its name is not carried here;
          // "pk" reads the same in every golden file regardless of what the
          // table happens to call it.
          const std::vector<std::string> columns{"pk"};
          return "PrimaryKeyScan(" + payload.table + ", " +
                 payload.range.ToString(columns) + ")";

        } else if constexpr (std::is_same_v<T, IndexScanPlan>) {
          return "IndexScan(" + payload.table + " USING " + payload.index +
                 ", " + payload.range.ToString(payload.index_columns) + ")";

        } else if constexpr (std::is_same_v<T, FilterPlan>) {
          return "Filter(" +
                 (payload.predicate == nullptr
                      ? std::string("true")
                      : payload.predicate->ToString()) +
                 ")";

        } else if constexpr (std::is_same_v<T, ProjectionPlan>) {
          std::string text = "Projection(";
          AppendItems(text, payload.items);
          return text + ")";

        } else if constexpr (std::is_same_v<T, SortPlan>) {
          std::string text = "Sort(";
          for (std::size_t i = 0; i < payload.keys.size(); ++i) {
            if (i > 0) {
              text += ", ";
            }
            text += payload.keys[i].expression->ToString();
            text += payload.keys[i].descending ? " DESC" : " ASC";
          }
          return text + ")";

        } else if constexpr (std::is_same_v<T, LimitPlan>) {
          std::string text = "Limit(";
          text += payload.limit.has_value()
                      ? "limit=" + std::to_string(*payload.limit)
                      : "limit=all";
          if (payload.offset.has_value()) {
            text += ", offset=" + std::to_string(*payload.offset);
          }
          return text + ")";

        } else if constexpr (std::is_same_v<T, VectorScanPlan>) {
          return "VectorScan(" + payload.column + " <=> " +
                 (payload.query == nullptr ? std::string("?")
                                           : payload.query->ToString()) +
                 ", k=" + std::to_string(payload.k) + ")";

        } else if constexpr (std::is_same_v<T, InsertPlan>) {
          return "Insert(" + payload.table + ", " +
                 std::to_string(payload.rows.size()) + " rows)";

        } else if constexpr (std::is_same_v<T, DeletePlan>) {
          return "Delete(" + payload.table + ")";

        } else {
          std::string text = "Update(" + payload.table + ", ";
          for (std::size_t i = 0; i < payload.assignments.size(); ++i) {
            if (i > 0) {
              text += ", ";
            }
            text += payload.assignments[i].column_name + " = " +
                    payload.assignments[i].value->ToString();
          }
          return text + ")";
        }
      },
      node);
}

std::string PlanNode::ToString() const {
  std::string text;
  // An explicit stack of (node, depth) rather than recursion: a plan is shallow
  // enough that either works, but this keeps the traversal in one place and
  // makes the ordering — parent, then children left to right — obvious.
  struct Frame {
    const PlanNode* node;
    std::size_t depth;
  };
  std::vector<Frame> stack{{this, 0}};
  while (!stack.empty()) {
    const Frame frame = stack.back();
    stack.pop_back();
    text.append(frame.depth * 2, ' ');
    text += frame.node->Describe();
    text += "\n";
    for (std::size_t i = frame.node->children.size(); i > 0; --i) {
      stack.push_back(
          Frame{frame.node->children[i - 1].get(), frame.depth + 1});
    }
  }
  return text;
}

}  // namespace vectorlite
