#include "parser/parser.hpp"

#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vectorlite {
namespace {

// Comparison operators map one-to-one onto BinaryOp; everything else in the
// expression grammar is handled by its own level.
[[nodiscard]] std::optional<BinaryOp> ComparisonOpFor(TokenType type) noexcept {
  switch (type) {
    case TokenType::kEqual:
      return BinaryOp::kEqual;
    case TokenType::kNotEqual:
      return BinaryOp::kNotEqual;
    case TokenType::kLess:
      return BinaryOp::kLess;
    case TokenType::kLessEqual:
      return BinaryOp::kLessEqual;
    case TokenType::kGreater:
      return BinaryOp::kGreater;
    case TokenType::kGreaterEqual:
      return BinaryOp::kGreaterEqual;
    default:
      return std::nullopt;
  }
}

[[nodiscard]] ExpressionPtr MakeBinary(BinaryOp op, ExpressionPtr left,
                                       ExpressionPtr right) {
  BinaryExpr binary;
  binary.op = op;
  binary.left = std::move(left);
  binary.right = std::move(right);
  return MakeExpression(std::move(binary));
}

}  // namespace

// --- Token plumbing ----------------------------------------------------------

Status Parser::Advance(State& state) {
  auto token = state.lexer.Next();
  if (!token.has_value()) {
    return MakeError(token.error());
  }
  state.current = std::move(*token);
  return Ok();
}

bool Parser::Check(const State& state, TokenType type) noexcept {
  return state.current.type == type;
}

Result<bool> Parser::Match(State& state, TokenType type) {
  if (!Check(state, type)) {
    return false;
  }
  if (auto status = Advance(state); !status.has_value()) {
    return MakeError(status.error());
  }
  return true;
}

std::unexpected<Error> Parser::SyntaxError(const State& state,
                                           std::string_view message) {
  return MakeError(ErrorCode::kSyntaxError,
                   FormatSyntaxError(state.sql, state.current.offset, message));
}

Status Parser::Expect(State& state, TokenType type, std::string_view what) {
  if (!Check(state, type)) {
    return SyntaxError(state,
                       std::string("expected ").append(what) + ", found " +
                           std::string(TokenTypeName(state.current.type)));
  }
  return Advance(state);
}

Result<std::string> Parser::ExpectIdentifier(State& state,
                                             std::string_view what) {
  if (!Check(state, TokenType::kIdentifier)) {
    // Naming the keyword explicitly turns "syntax error near select" into
    // something the user can act on.
    return SyntaxError(state,
                       std::string("expected ").append(what) + ", found " +
                           std::string(TokenTypeName(state.current.type)) +
                           " (keywords cannot be used as identifiers)");
  }
  std::string name = state.current.text;
  if (auto status = Advance(state); !status.has_value()) {
    return MakeError(status.error());
  }
  return name;
}

// --- Entry point -------------------------------------------------------------

Result<StatementPtr> Parser::Parse(std::string_view sql) {
  State state(sql);
  if (auto status = Advance(state); !status.has_value()) {
    return MakeError(status.error());
  }

  auto statement = ParseStatement(state);
  if (!statement.has_value()) {
    return statement;
  }

  // A trailing semicolon is optional, but anything after it is not: silently
  // ignoring trailing text would let a typo truncate a statement.
  auto semicolon = Match(state, TokenType::kSemicolon);
  if (!semicolon.has_value()) {
    return MakeError(semicolon.error());
  }
  if (!Check(state, TokenType::kEndOfInput)) {
    return SyntaxError(state, "unexpected trailing input after the statement");
  }
  return statement;
}

Result<StatementPtr> Parser::ParseStatement(State& state) {
  switch (state.current.type) {
    case TokenType::kCreate:
      return ParseCreate(state);
    case TokenType::kInsert:
      return ParseInsert(state);
    case TokenType::kUpdate:
      return ParseUpdate(state);
    case TokenType::kDelete:
      return ParseDelete(state);
    case TokenType::kSelect:
      return ParseSelect(state);
    case TokenType::kExplain:
      return ParseExplain(state);
    case TokenType::kBegin:
    case TokenType::kCommit:
    case TokenType::kRollback: {
      TransactionStatement transaction;
      transaction.action = state.current.type == TokenType::kBegin
                               ? TransactionAction::kBegin
                           : state.current.type == TokenType::kCommit
                               ? TransactionAction::kCommit
                               : TransactionAction::kRollback;
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return MakeStatement(transaction);
    }
    case TokenType::kEndOfInput:
      return SyntaxError(state, "expected a statement, found end of input");
    default:
      return SyntaxError(
          state,
          "expected the start of a statement (CREATE, INSERT, UPDATE, DELETE, "
          "SELECT, BEGIN, COMMIT, ROLLBACK, or EXPLAIN)");
  }
}

Result<StatementPtr> Parser::ParseExplain(State& state) {
  if (auto status = Expect(state, TokenType::kExplain, "EXPLAIN");
      !status.has_value()) {
    return MakeError(status.error());
  }
  auto inner = ParseStatement(state);
  if (!inner.has_value()) {
    return inner;
  }
  ExplainStatement explain;
  explain.statement = std::move(*inner);
  return MakeStatement(std::move(explain));
}

// --- CREATE ------------------------------------------------------------------

Result<StatementPtr> Parser::ParseCreate(State& state) {
  if (auto status = Expect(state, TokenType::kCreate, "CREATE");
      !status.has_value()) {
    return MakeError(status.error());
  }

  auto unique = Match(state, TokenType::kUnique);
  if (!unique.has_value()) {
    return MakeError(unique.error());
  }

  // UNIQUE only qualifies an index, so it settles which branch this is.
  if (*unique || Check(state, TokenType::kIndex)) {
    if (auto status = Expect(state, TokenType::kIndex, "INDEX");
        !status.has_value()) {
      return MakeError(status.error());
    }
    CreateIndexStatement create;
    create.unique = *unique;

    if (Check(state, TokenType::kIf)) {
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      if (auto status = Expect(state, TokenType::kNot, "NOT after IF");
          !status.has_value()) {
        return MakeError(status.error());
      }
      if (auto status =
              Expect(state, TokenType::kExists, "EXISTS after IF NOT");
          !status.has_value()) {
        return MakeError(status.error());
      }
      create.if_not_exists = true;
    }

    auto index_name = ExpectIdentifier(state, "an index name");
    if (!index_name.has_value()) {
      return MakeError(index_name.error());
    }
    create.index = std::move(*index_name);

    if (auto status = Expect(state, TokenType::kOn, "ON");
        !status.has_value()) {
      return MakeError(status.error());
    }
    auto table_name = ExpectIdentifier(state, "a table name");
    if (!table_name.has_value()) {
      return MakeError(table_name.error());
    }
    create.table = std::move(*table_name);

    auto columns = ParseIdentifierList(state);
    if (!columns.has_value()) {
      return MakeError(columns.error());
    }
    create.columns = std::move(*columns);
    return MakeStatement(std::move(create));
  }

  if (auto status = Expect(state, TokenType::kTable, "TABLE or INDEX");
      !status.has_value()) {
    return MakeError(status.error());
  }

  CreateTableStatement create;
  if (Check(state, TokenType::kIf)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    if (auto status = Expect(state, TokenType::kNot, "NOT after IF");
        !status.has_value()) {
      return MakeError(status.error());
    }
    if (auto status = Expect(state, TokenType::kExists, "EXISTS after IF NOT");
        !status.has_value()) {
      return MakeError(status.error());
    }
    create.if_not_exists = true;
  }

  auto table_name = ExpectIdentifier(state, "a table name");
  if (!table_name.has_value()) {
    return MakeError(table_name.error());
  }
  create.table = std::move(*table_name);

  if (auto status = Expect(state, TokenType::kLeftParen,
                           "'(' before the column definitions");
      !status.has_value()) {
    return MakeError(status.error());
  }
  if (Check(state, TokenType::kRightParen)) {
    return SyntaxError(state, "a table must declare at least one column");
  }
  while (true) {
    auto column = ParseColumnDefinition(state);
    if (!column.has_value()) {
      return MakeError(column.error());
    }
    create.columns.push_back(std::move(*column));

    auto comma = Match(state, TokenType::kComma);
    if (!comma.has_value()) {
      return MakeError(comma.error());
    }
    if (!*comma) {
      break;
    }
  }
  if (auto status = Expect(state, TokenType::kRightParen,
                           "')' after the column definitions");
      !status.has_value()) {
    return MakeError(status.error());
  }
  return MakeStatement(std::move(create));
}

Result<ColumnDefinition> Parser::ParseColumnDefinition(State& state) {
  auto name = ExpectIdentifier(state, "a column name");
  if (!name.has_value()) {
    return MakeError(name.error());
  }

  ColumnDefinition column;
  column.name = std::move(*name);

  auto type = ParseColumnType(state);
  if (!type.has_value()) {
    return MakeError(type.error());
  }
  column.type = *type;

  // Constraints may appear in either order, so this is a loop rather than two
  // sequential optional matches.
  while (true) {
    if (Check(state, TokenType::kPrimary)) {
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      if (auto status = Expect(state, TokenType::kKey, "KEY after PRIMARY");
          !status.has_value()) {
        return MakeError(status.error());
      }
      column.primary_key = true;
      // A primary key is implicitly NOT NULL; recording it here keeps the
      // catalog from having to re-derive it.
      column.not_null = true;
      continue;
    }
    if (Check(state, TokenType::kNot)) {
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      if (auto status = Expect(state, TokenType::kNull, "NULL after NOT");
          !status.has_value()) {
        return MakeError(status.error());
      }
      column.not_null = true;
      continue;
    }
    break;
  }
  return column;
}

Result<ColumnType> Parser::ParseColumnType(State& state) {
  switch (state.current.type) {
    case TokenType::kInteger:
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return ColumnType::Integer();
    case TokenType::kReal:
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return ColumnType::Real();
    case TokenType::kText:
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return ColumnType::Text();
    case TokenType::kVector: {
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      if (auto status = Expect(state, TokenType::kLeftParen,
                               "'(' and a dimension after VECTOR");
          !status.has_value()) {
        return MakeError(status.error());
      }
      if (!Check(state, TokenType::kNumber) ||
          state.current.value.type() != ValueType::kInteger) {
        return SyntaxError(state, "VECTOR requires an integer dimension");
      }
      const std::int64_t dimension = state.current.value.integer();
      if (dimension <= 0 ||
          dimension > std::numeric_limits<std::uint32_t>::max()) {
        return SyntaxError(state, "VECTOR dimension is out of range");
      }
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      if (auto status =
              Expect(state, TokenType::kRightParen, "')' after the dimension");
          !status.has_value()) {
        return MakeError(status.error());
      }
      // Whether this dimension is one SPEC 13 permits is a catalog decision,
      // not a syntactic one; the parser only checks the shape.
      return ColumnType::Vector(static_cast<std::uint32_t>(dimension));
    }
    default:
      return SyntaxError(
          state, "expected a column type (INTEGER, REAL, TEXT, or VECTOR(n))");
  }
}

Result<std::vector<std::string>> Parser::ParseIdentifierList(State& state) {
  if (auto status =
          Expect(state, TokenType::kLeftParen, "'(' before the column list");
      !status.has_value()) {
    return MakeError(status.error());
  }

  std::vector<std::string> names;
  while (true) {
    auto name = ExpectIdentifier(state, "a column name");
    if (!name.has_value()) {
      return MakeError(name.error());
    }
    names.push_back(std::move(*name));

    auto comma = Match(state, TokenType::kComma);
    if (!comma.has_value()) {
      return MakeError(comma.error());
    }
    if (!*comma) {
      break;
    }
  }
  if (auto status =
          Expect(state, TokenType::kRightParen, "')' after the column list");
      !status.has_value()) {
    return MakeError(status.error());
  }
  return names;
}

// --- INSERT / UPDATE / DELETE ------------------------------------------------

Result<StatementPtr> Parser::ParseInsert(State& state) {
  if (auto status = Expect(state, TokenType::kInsert, "INSERT");
      !status.has_value()) {
    return MakeError(status.error());
  }
  if (auto status = Expect(state, TokenType::kInto, "INTO after INSERT");
      !status.has_value()) {
    return MakeError(status.error());
  }

  InsertStatement insert;
  auto table = ExpectIdentifier(state, "a table name");
  if (!table.has_value()) {
    return MakeError(table.error());
  }
  insert.table = std::move(*table);

  if (Check(state, TokenType::kLeftParen)) {
    auto columns = ParseIdentifierList(state);
    if (!columns.has_value()) {
      return MakeError(columns.error());
    }
    insert.columns = std::move(*columns);
  }

  if (auto status = Expect(state, TokenType::kValues, "VALUES");
      !status.has_value()) {
    return MakeError(status.error());
  }

  while (true) {
    if (auto status =
            Expect(state, TokenType::kLeftParen, "'(' before a VALUES tuple");
        !status.has_value()) {
      return MakeError(status.error());
    }
    std::vector<ExpressionPtr> row;
    while (true) {
      auto value = ParseExpression(state);
      if (!value.has_value()) {
        return MakeError(value.error());
      }
      row.push_back(std::move(*value));

      auto comma = Match(state, TokenType::kComma);
      if (!comma.has_value()) {
        return MakeError(comma.error());
      }
      if (!*comma) {
        break;
      }
    }
    if (auto status =
            Expect(state, TokenType::kRightParen, "')' after a VALUES tuple");
        !status.has_value()) {
      return MakeError(status.error());
    }
    insert.rows.push_back(std::move(row));

    auto comma = Match(state, TokenType::kComma);
    if (!comma.has_value()) {
      return MakeError(comma.error());
    }
    if (!*comma) {
      break;
    }
  }
  return MakeStatement(std::move(insert));
}

Result<StatementPtr> Parser::ParseUpdate(State& state) {
  if (auto status = Expect(state, TokenType::kUpdate, "UPDATE");
      !status.has_value()) {
    return MakeError(status.error());
  }

  UpdateStatement update;
  auto table = ExpectIdentifier(state, "a table name");
  if (!table.has_value()) {
    return MakeError(table.error());
  }
  update.table = std::move(*table);

  if (auto status = Expect(state, TokenType::kSet, "SET");
      !status.has_value()) {
    return MakeError(status.error());
  }

  while (true) {
    auto column = ExpectIdentifier(state, "a column name");
    if (!column.has_value()) {
      return MakeError(column.error());
    }
    if (auto status = Expect(state, TokenType::kEqual, "'=' after the column");
        !status.has_value()) {
      return MakeError(status.error());
    }
    auto value = ParseExpression(state);
    if (!value.has_value()) {
      return MakeError(value.error());
    }

    Assignment assignment;
    assignment.column = std::move(*column);
    assignment.value = std::move(*value);
    update.assignments.push_back(std::move(assignment));

    auto comma = Match(state, TokenType::kComma);
    if (!comma.has_value()) {
      return MakeError(comma.error());
    }
    if (!*comma) {
      break;
    }
  }

  auto has_where = Match(state, TokenType::kWhere);
  if (!has_where.has_value()) {
    return MakeError(has_where.error());
  }
  if (*has_where) {
    auto where = ParseExpression(state);
    if (!where.has_value()) {
      return MakeError(where.error());
    }
    update.where = std::move(*where);
  }
  return MakeStatement(std::move(update));
}

Result<StatementPtr> Parser::ParseDelete(State& state) {
  if (auto status = Expect(state, TokenType::kDelete, "DELETE");
      !status.has_value()) {
    return MakeError(status.error());
  }
  if (auto status = Expect(state, TokenType::kFrom, "FROM after DELETE");
      !status.has_value()) {
    return MakeError(status.error());
  }

  DeleteStatement remove;
  auto table = ExpectIdentifier(state, "a table name");
  if (!table.has_value()) {
    return MakeError(table.error());
  }
  remove.table = std::move(*table);

  auto has_where = Match(state, TokenType::kWhere);
  if (!has_where.has_value()) {
    return MakeError(has_where.error());
  }
  if (*has_where) {
    auto where = ParseExpression(state);
    if (!where.has_value()) {
      return MakeError(where.error());
    }
    remove.where = std::move(*where);
  }
  return MakeStatement(std::move(remove));
}

// --- SELECT ------------------------------------------------------------------

Result<StatementPtr> Parser::ParseSelect(State& state) {
  if (auto status = Expect(state, TokenType::kSelect, "SELECT");
      !status.has_value()) {
    return MakeError(status.error());
  }

  SelectStatement select;
  while (true) {
    SelectItem item;
    if (Check(state, TokenType::kStar)) {
      item.is_star = true;
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
    } else {
      auto expression = ParseExpression(state);
      if (!expression.has_value()) {
        return MakeError(expression.error());
      }
      item.expression = std::move(*expression);

      auto has_as = Match(state, TokenType::kAs);
      if (!has_as.has_value()) {
        return MakeError(has_as.error());
      }
      if (*has_as) {
        auto alias = ExpectIdentifier(state, "an alias after AS");
        if (!alias.has_value()) {
          return MakeError(alias.error());
        }
        item.alias = std::move(*alias);
      }
    }
    select.columns.push_back(std::move(item));

    auto comma = Match(state, TokenType::kComma);
    if (!comma.has_value()) {
      return MakeError(comma.error());
    }
    if (!*comma) {
      break;
    }
  }

  if (auto status = Expect(state, TokenType::kFrom, "FROM");
      !status.has_value()) {
    return MakeError(status.error());
  }
  auto table = ExpectIdentifier(state, "a table name");
  if (!table.has_value()) {
    return MakeError(table.error());
  }
  select.table = std::move(*table);

  auto has_where = Match(state, TokenType::kWhere);
  if (!has_where.has_value()) {
    return MakeError(has_where.error());
  }
  if (*has_where) {
    auto where = ParseExpression(state);
    if (!where.has_value()) {
      return MakeError(where.error());
    }
    select.where = std::move(*where);
  }

  auto has_order = Match(state, TokenType::kOrder);
  if (!has_order.has_value()) {
    return MakeError(has_order.error());
  }
  if (*has_order) {
    if (auto status = Expect(state, TokenType::kBy, "BY after ORDER");
        !status.has_value()) {
      return MakeError(status.error());
    }
    while (true) {
      auto expression = ParseExpression(state);
      if (!expression.has_value()) {
        return MakeError(expression.error());
      }
      OrderByItem item;
      item.expression = std::move(*expression);

      if (Check(state, TokenType::kDesc)) {
        item.descending = true;
        if (auto status = Advance(state); !status.has_value()) {
          return MakeError(status.error());
        }
      } else if (Check(state, TokenType::kAsc)) {
        if (auto status = Advance(state); !status.has_value()) {
          return MakeError(status.error());
        }
      }
      select.order_by.push_back(std::move(item));

      auto comma = Match(state, TokenType::kComma);
      if (!comma.has_value()) {
        return MakeError(comma.error());
      }
      if (!*comma) {
        break;
      }
    }
  }

  // LIMIT and OFFSET take literal counts, not expressions: a parameterised
  // limit would have to be bound before planning, which v1 does not do.
  const auto parse_count =
      [&state](std::string_view what) -> Result<std::int64_t> {
    if (!Check(state, TokenType::kNumber) ||
        state.current.value.type() != ValueType::kInteger) {
      return SyntaxError(
          state, std::string(what) + " requires a non-negative integer");
    }
    const std::int64_t count = state.current.value.integer();
    if (count < 0) {
      return SyntaxError(state, std::string(what) + " cannot be negative");
    }
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    return count;
  };

  auto has_limit = Match(state, TokenType::kLimit);
  if (!has_limit.has_value()) {
    return MakeError(has_limit.error());
  }
  if (*has_limit) {
    auto limit = parse_count("LIMIT");
    if (!limit.has_value()) {
      return MakeError(limit.error());
    }
    select.limit = *limit;

    auto has_offset = Match(state, TokenType::kOffset);
    if (!has_offset.has_value()) {
      return MakeError(has_offset.error());
    }
    if (*has_offset) {
      auto offset = parse_count("OFFSET");
      if (!offset.has_value()) {
        return MakeError(offset.error());
      }
      select.offset = *offset;
    }
  }

  return MakeStatement(std::move(select));
}

// --- Expressions -------------------------------------------------------------

Result<ExpressionPtr> Parser::ParseExpression(State& state) {
  return ParseOr(state);
}

Result<ExpressionPtr> Parser::ParseOr(State& state) {
  auto left = ParseAnd(state);
  if (!left.has_value()) {
    return left;
  }
  while (Check(state, TokenType::kOr)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto right = ParseAnd(state);
    if (!right.has_value()) {
      return right;
    }
    left = MakeBinary(BinaryOp::kOr, std::move(*left), std::move(*right));
  }
  return left;
}

Result<ExpressionPtr> Parser::ParseAnd(State& state) {
  auto left = ParseNot(state);
  if (!left.has_value()) {
    return left;
  }
  while (Check(state, TokenType::kAnd)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto right = ParseNot(state);
    if (!right.has_value()) {
      return right;
    }
    left = MakeBinary(BinaryOp::kAnd, std::move(*left), std::move(*right));
  }
  return left;
}

Result<ExpressionPtr> Parser::ParseNot(State& state) {
  if (Check(state, TokenType::kNot)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto operand = ParseNot(state);
    if (!operand.has_value()) {
      return operand;
    }
    UnaryExpr unary;
    unary.op = UnaryOp::kNot;
    unary.operand = std::move(*operand);
    return MakeExpression(std::move(unary));
  }
  return ParseComparison(state);
}

Result<ExpressionPtr> Parser::ParseComparison(State& state) {
  auto left = ParseVectorDistance(state);
  if (!left.has_value()) {
    return left;
  }

  // IS [NOT] NULL and BETWEEN are postfix forms at comparison precedence.
  if (Check(state, TokenType::kIs)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto negated = Match(state, TokenType::kNot);
    if (!negated.has_value()) {
      return MakeError(negated.error());
    }
    if (auto status = Expect(state, TokenType::kNull, "NULL after IS");
        !status.has_value()) {
      return MakeError(status.error());
    }
    IsNullExpr is_null;
    is_null.operand = std::move(*left);
    is_null.negated = *negated;
    return MakeExpression(std::move(is_null));
  }

  bool between_negated = false;
  if (Check(state, TokenType::kNot)) {
    // Only `NOT BETWEEN` is valid here; a bare NOT was already consumed by
    // ParseNot at a looser precedence.
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    if (!Check(state, TokenType::kBetween)) {
      return SyntaxError(state, "expected BETWEEN after NOT");
    }
    between_negated = true;
  }
  if (Check(state, TokenType::kBetween)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    // The bounds are parsed at the level *below* AND, so BETWEEN's own AND is
    // not mistaken for the boolean connective and `x BETWEEN 1 AND 2 AND y = 3`
    // parses as a conjunction of two predicates.
    auto lower = ParseVectorDistance(state);
    if (!lower.has_value()) {
      return lower;
    }
    if (auto status =
            Expect(state, TokenType::kAnd, "AND after BETWEEN's lower bound");
        !status.has_value()) {
      return MakeError(status.error());
    }
    auto upper = ParseVectorDistance(state);
    if (!upper.has_value()) {
      return upper;
    }
    BetweenExpr between;
    between.operand = std::move(*left);
    between.lower = std::move(*lower);
    between.upper = std::move(*upper);
    between.negated = between_negated;
    return MakeExpression(std::move(between));
  }

  while (const auto op = ComparisonOpFor(state.current.type)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto right = ParseVectorDistance(state);
    if (!right.has_value()) {
      return right;
    }
    left = MakeBinary(*op, std::move(*left), std::move(*right));
  }
  return left;
}

Result<ExpressionPtr> Parser::ParseVectorDistance(State& state) {
  auto left = ParseAdditive(state);
  if (!left.has_value()) {
    return left;
  }
  while (Check(state, TokenType::kVectorDistance)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto right = ParseAdditive(state);
    if (!right.has_value()) {
      return right;
    }
    left = MakeBinary(BinaryOp::kVectorDistance, std::move(*left),
                      std::move(*right));
  }
  return left;
}

Result<ExpressionPtr> Parser::ParseAdditive(State& state) {
  auto left = ParseMultiplicative(state);
  if (!left.has_value()) {
    return left;
  }
  while (Check(state, TokenType::kPlus) || Check(state, TokenType::kMinus)) {
    const BinaryOp op =
        Check(state, TokenType::kPlus) ? BinaryOp::kAdd : BinaryOp::kSubtract;
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto right = ParseMultiplicative(state);
    if (!right.has_value()) {
      return right;
    }
    left = MakeBinary(op, std::move(*left), std::move(*right));
  }
  return left;
}

Result<ExpressionPtr> Parser::ParseMultiplicative(State& state) {
  auto left = ParseUnary(state);
  if (!left.has_value()) {
    return left;
  }
  while (Check(state, TokenType::kStar) || Check(state, TokenType::kSlash)) {
    const BinaryOp op = Check(state, TokenType::kStar) ? BinaryOp::kMultiply
                                                       : BinaryOp::kDivide;
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto right = ParseUnary(state);
    if (!right.has_value()) {
      return right;
    }
    left = MakeBinary(op, std::move(*left), std::move(*right));
  }
  return left;
}

Result<ExpressionPtr> Parser::ParseUnary(State& state) {
  if (Check(state, TokenType::kMinus)) {
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    auto operand = ParseUnary(state);
    if (!operand.has_value()) {
      return operand;
    }
    UnaryExpr unary;
    unary.op = UnaryOp::kNegate;
    unary.operand = std::move(*operand);
    return MakeExpression(std::move(unary));
  }
  if (Check(state, TokenType::kPlus)) {
    // Unary plus is a no-op; dropping it here keeps it out of the AST.
    if (auto status = Advance(state); !status.has_value()) {
      return MakeError(status.error());
    }
    return ParseUnary(state);
  }
  return ParsePrimary(state);
}

Result<ExpressionPtr> Parser::ParsePrimary(State& state) {
  switch (state.current.type) {
    case TokenType::kNumber:
    case TokenType::kString: {
      LiteralExpr literal;
      literal.value = state.current.value;
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return MakeExpression(std::move(literal));
    }
    case TokenType::kNull: {
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return MakeExpression(LiteralExpr{Value::Null()});
    }
    case TokenType::kParameter: {
      ParameterExpr parameter;
      parameter.index = state.next_parameter++;
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      return MakeExpression(parameter);
    }
    case TokenType::kIdentifier: {
      ColumnRefExpr reference;
      reference.column = state.current.text;
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      // `table.column`: what was read first turns out to be the qualifier.
      if (Check(state, TokenType::kDot)) {
        if (auto status = Advance(state); !status.has_value()) {
          return MakeError(status.error());
        }
        auto column = ExpectIdentifier(state, "a column name after '.'");
        if (!column.has_value()) {
          return MakeError(column.error());
        }
        reference.table = std::move(reference.column);
        reference.column = std::move(*column);
      }
      return MakeExpression(std::move(reference));
    }
    case TokenType::kLeftParen: {
      if (auto status = Advance(state); !status.has_value()) {
        return MakeError(status.error());
      }
      auto inner = ParseExpression(state);
      if (!inner.has_value()) {
        return inner;
      }
      if (auto status = Expect(state, TokenType::kRightParen,
                               "')' to close the parenthesized expression");
          !status.has_value()) {
        return MakeError(status.error());
      }
      return inner;
    }
    default:
      return SyntaxError(state,
                         "expected a value, a column, or '(', found " +
                             std::string(TokenTypeName(state.current.type)));
  }
}

}  // namespace vectorlite
