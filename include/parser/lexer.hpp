// include/parser/lexer.hpp
//
// SQL tokenization (SPEC 5.1). Separated from the parser so token-level
// concerns — string escapes, the `<=` / `<=>` ambiguity, keyword recognition —
// are testable without a grammar in the way.
//
// The lexer is on-demand rather than producing a token vector up front: the
// parser needs one token of lookahead and never backtracks further, so
// buffering the whole statement would allocate for nothing.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "common/result.hpp"
#include "common/value.hpp"

namespace vectorlite {

enum class TokenType : std::uint8_t {
  kEndOfInput,

  kIdentifier,
  kNumber,  // integer or real; the Value carries which
  kString,

  // Keywords. Recognized by the lexer rather than the parser so that a keyword
  // used as an identifier fails at the point it is written.
  kSelect,
  kFrom,
  kWhere,
  kInsert,
  kInto,
  kValues,
  kUpdate,
  kSet,
  kDelete,
  kCreate,
  kTable,
  kIndex,
  kOn,
  kUnique,
  kPrimary,
  kKey,
  kNot,
  kNull,
  kAnd,
  kOr,
  kOrder,
  kBy,
  kAsc,
  kDesc,
  kLimit,
  kOffset,
  kBetween,
  kIs,
  kAs,
  kBegin,
  kCommit,
  kRollback,
  kExplain,
  kIf,
  kExists,
  kInteger,
  kReal,
  kText,
  kVector,

  // Punctuation and operators.
  kComma,
  kSemicolon,
  kLeftParen,
  kRightParen,
  kStar,
  kPlus,
  kMinus,
  kSlash,
  kDot,
  kEqual,
  kNotEqual,
  kLess,
  kLessEqual,
  kGreater,
  kGreaterEqual,
  kVectorDistance,  // <=>
  kParameter,       // ?
};

[[nodiscard]] std::string_view TokenTypeName(TokenType type) noexcept;

struct Token {
  TokenType type = TokenType::kEndOfInput;
  // The exact source text, used for identifiers and for error messages.
  std::string text;
  // Set for kNumber and kString; NULL otherwise.
  Value value;
  // Byte offset of the token's first character, for error reporting.
  std::size_t offset = 0;
};

class Lexer {
 public:
  explicit Lexer(std::string_view sql) : sql_(sql) {}

  // Returns the next token, or a kSyntaxError describing what was unparseable
  // and where. End of input is a token, not an error, so the parser's loops
  // terminate on a value rather than on a failure.
  [[nodiscard]] Result<Token> Next();

  [[nodiscard]] std::size_t position() const noexcept { return position_; }

 private:
  void SkipWhitespaceAndComments();
  [[nodiscard]] Result<Token> LexNumber();
  [[nodiscard]] Result<Token> LexString();
  [[nodiscard]] Token LexIdentifierOrKeyword();
  [[nodiscard]] Result<Token> LexOperator();

  [[nodiscard]] char Peek(std::size_t ahead = 0) const noexcept;
  [[nodiscard]] bool AtEnd() const noexcept { return position_ >= sql_.size(); }

  std::string_view sql_;
  std::size_t position_ = 0;
};

// Maps an identifier to its keyword token, or kIdentifier when it is not a
// keyword. Case-insensitive, since SQL keywords are.
[[nodiscard]] TokenType KeywordFor(std::string_view identifier) noexcept;

// Renders "at offset N: message" with the offending line excerpted, so a syntax
// error points at the text the user wrote (SPEC 18 requires syntax-error
// reporting to be tested, which means it has to be worth reading).
[[nodiscard]] std::string FormatSyntaxError(std::string_view sql,
                                            std::size_t offset,
                                            std::string_view message);

}  // namespace vectorlite
