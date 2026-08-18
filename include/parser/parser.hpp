// include/parser/parser.hpp
//
// The SQL parser (SPEC 5.1): text in, logical AST out.
//
// Recursive descent with precedence climbing for expressions. The v1 grammar is
// small and mostly LL(1), so a hand-written parser stays readable and — more to
// the point — produces error messages that name what was expected, which a
// generated parser makes hard.
//
// Grammar (v1, SPEC 5.1):
//
//   statement    := ( create_table | create_index | insert | update | delete
//                   | select | transaction | explain ) [ ';' ]
//   create_table := CREATE TABLE [IF NOT EXISTS] ident '(' column_def
//                   { ',' column_def } ')'
//   column_def   := ident type [ PRIMARY KEY ] [ NOT NULL ]
//   type         := INTEGER | REAL | TEXT | VECTOR '(' number ')'
//   create_index := CREATE [UNIQUE] INDEX [IF NOT EXISTS] ident ON ident
//                   '(' ident { ',' ident } ')'
//   insert       := INSERT INTO ident [ '(' ident { ',' ident } ')' ]
//                   VALUES tuple { ',' tuple }
//   update       := UPDATE ident SET assign { ',' assign } [ WHERE expr ]
//   delete       := DELETE FROM ident [ WHERE expr ]
//   select       := SELECT select_list FROM ident [ WHERE expr ]
//                   [ ORDER BY order_item { ',' order_item } ]
//                   [ LIMIT number [ OFFSET number ] ]
//   transaction  := BEGIN | COMMIT | ROLLBACK
//   explain      := EXPLAIN statement
//
// Expression precedence, loosest to tightest:
//
//   OR < AND < NOT < comparison (= <> < <= > >= BETWEEN IS NULL)
//      < <=> < additive (+ -) < multiplicative (* /) < unary - < primary
//
// `<=>` binds tighter than comparison so `embedding <=> ? < 0.5` groups as
// `(embedding <=> ?) < 0.5`, which is the only reading that type-checks.

#pragma once

#include <string>
#include <string_view>

#include "common/result.hpp"
#include "parser/ast.hpp"
#include "parser/lexer.hpp"

namespace vectorlite {

class Parser {
 public:
  Parser() = default;

  // Parses exactly one statement, which must consume the whole input apart from
  // a trailing semicolon and whitespace. Trailing junk is an error rather than
  // being ignored, so a typo cannot silently truncate a statement.
  [[nodiscard]] Result<StatementPtr> Parse(std::string_view sql);

 private:
  // Parser state lives in a per-call struct rather than in members so that
  // Parser itself is stateless and one instance can be reused — including
  // concurrently, which the benchmark harness does.
  struct State {
    std::string_view sql;
    Lexer lexer;
    Token current;
    std::uint16_t next_parameter = 0;

    explicit State(std::string_view text) : sql(text), lexer(text) {}
  };

  [[nodiscard]] static Status Advance(State& state);
  [[nodiscard]] static bool Check(const State& state, TokenType type) noexcept;
  // Consumes the token if it matches, reporting whether it did.
  [[nodiscard]] static Result<bool> Match(State& state, TokenType type);
  // Consumes a token of the required type or fails naming what was expected.
  [[nodiscard]] static Status Expect(State& state, TokenType type,
                                     std::string_view what);
  [[nodiscard]] static Result<std::string> ExpectIdentifier(
      State& state, std::string_view what);

  [[nodiscard]] static std::unexpected<Error> SyntaxError(
      const State& state, std::string_view message);

  [[nodiscard]] static Result<StatementPtr> ParseStatement(State& state);
  [[nodiscard]] static Result<StatementPtr> ParseCreate(State& state);
  [[nodiscard]] static Result<StatementPtr> ParseInsert(State& state);
  [[nodiscard]] static Result<StatementPtr> ParseUpdate(State& state);
  [[nodiscard]] static Result<StatementPtr> ParseDelete(State& state);
  [[nodiscard]] static Result<StatementPtr> ParseSelect(State& state);
  [[nodiscard]] static Result<StatementPtr> ParseExplain(State& state);

  [[nodiscard]] static Result<ColumnDefinition> ParseColumnDefinition(
      State& state);
  [[nodiscard]] static Result<ColumnType> ParseColumnType(State& state);
  [[nodiscard]] static Result<std::vector<std::string>> ParseIdentifierList(
      State& state);

  // Precedence-climbing expression parser; each level parses the tighter one
  // and then folds while it sees its own operators.
  [[nodiscard]] static Result<ExpressionPtr> ParseExpression(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseOr(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseAnd(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseNot(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseComparison(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseVectorDistance(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseAdditive(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseMultiplicative(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParseUnary(State& state);
  [[nodiscard]] static Result<ExpressionPtr> ParsePrimary(State& state);
};

}  // namespace vectorlite
