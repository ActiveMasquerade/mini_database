#include "parser/lexer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <string>
#include <unordered_map>
#include <utility>

namespace vectorlite {
namespace {

[[nodiscard]] bool IsIdentifierStart(char c) noexcept {
  return (std::isalpha(static_cast<unsigned char>(c)) != 0) || c == '_';
}

[[nodiscard]] bool IsIdentifierPart(char c) noexcept {
  return (std::isalnum(static_cast<unsigned char>(c)) != 0) || c == '_';
}

[[nodiscard]] bool IsDigit(char c) noexcept {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

[[nodiscard]] std::string ToUpper(std::string_view text) {
  std::string upper(text);
  std::ranges::transform(upper, upper.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  return upper;
}

}  // namespace

std::string_view TokenTypeName(TokenType type) noexcept {
  switch (type) {
    case TokenType::kEndOfInput:
      return "end of input";
    case TokenType::kIdentifier:
      return "an identifier";
    case TokenType::kNumber:
      return "a number";
    case TokenType::kString:
      return "a string";
    case TokenType::kSelect:
      return "SELECT";
    case TokenType::kFrom:
      return "FROM";
    case TokenType::kWhere:
      return "WHERE";
    case TokenType::kInsert:
      return "INSERT";
    case TokenType::kInto:
      return "INTO";
    case TokenType::kValues:
      return "VALUES";
    case TokenType::kUpdate:
      return "UPDATE";
    case TokenType::kSet:
      return "SET";
    case TokenType::kDelete:
      return "DELETE";
    case TokenType::kCreate:
      return "CREATE";
    case TokenType::kTable:
      return "TABLE";
    case TokenType::kIndex:
      return "INDEX";
    case TokenType::kOn:
      return "ON";
    case TokenType::kUnique:
      return "UNIQUE";
    case TokenType::kPrimary:
      return "PRIMARY";
    case TokenType::kKey:
      return "KEY";
    case TokenType::kNot:
      return "NOT";
    case TokenType::kNull:
      return "NULL";
    case TokenType::kAnd:
      return "AND";
    case TokenType::kOr:
      return "OR";
    case TokenType::kOrder:
      return "ORDER";
    case TokenType::kBy:
      return "BY";
    case TokenType::kAsc:
      return "ASC";
    case TokenType::kDesc:
      return "DESC";
    case TokenType::kLimit:
      return "LIMIT";
    case TokenType::kOffset:
      return "OFFSET";
    case TokenType::kBetween:
      return "BETWEEN";
    case TokenType::kIs:
      return "IS";
    case TokenType::kAs:
      return "AS";
    case TokenType::kBegin:
      return "BEGIN";
    case TokenType::kCommit:
      return "COMMIT";
    case TokenType::kRollback:
      return "ROLLBACK";
    case TokenType::kExplain:
      return "EXPLAIN";
    case TokenType::kIf:
      return "IF";
    case TokenType::kExists:
      return "EXISTS";
    case TokenType::kInteger:
      return "INTEGER";
    case TokenType::kReal:
      return "REAL";
    case TokenType::kText:
      return "TEXT";
    case TokenType::kVector:
      return "VECTOR";
    case TokenType::kComma:
      return "','";
    case TokenType::kSemicolon:
      return "';'";
    case TokenType::kLeftParen:
      return "'('";
    case TokenType::kRightParen:
      return "')'";
    case TokenType::kStar:
      return "'*'";
    case TokenType::kPlus:
      return "'+'";
    case TokenType::kMinus:
      return "'-'";
    case TokenType::kSlash:
      return "'/'";
    case TokenType::kDot:
      return "'.'";
    case TokenType::kEqual:
      return "'='";
    case TokenType::kNotEqual:
      return "'<>'";
    case TokenType::kLess:
      return "'<'";
    case TokenType::kLessEqual:
      return "'<='";
    case TokenType::kGreater:
      return "'>'";
    case TokenType::kGreaterEqual:
      return "'>='";
    case TokenType::kVectorDistance:
      return "'<=>'";
    case TokenType::kParameter:
      return "'?'";
  }
  return "an unknown token";
}

TokenType KeywordFor(std::string_view identifier) noexcept {
  // Built once; the table is pure data and never mutated after construction.
  static const std::unordered_map<std::string, TokenType> kKeywords = {
      {"SELECT", TokenType::kSelect},   {"FROM", TokenType::kFrom},
      {"WHERE", TokenType::kWhere},     {"INSERT", TokenType::kInsert},
      {"INTO", TokenType::kInto},       {"VALUES", TokenType::kValues},
      {"UPDATE", TokenType::kUpdate},   {"SET", TokenType::kSet},
      {"DELETE", TokenType::kDelete},   {"CREATE", TokenType::kCreate},
      {"TABLE", TokenType::kTable},     {"INDEX", TokenType::kIndex},
      {"ON", TokenType::kOn},           {"UNIQUE", TokenType::kUnique},
      {"PRIMARY", TokenType::kPrimary}, {"KEY", TokenType::kKey},
      {"NOT", TokenType::kNot},         {"NULL", TokenType::kNull},
      {"AND", TokenType::kAnd},         {"OR", TokenType::kOr},
      {"ORDER", TokenType::kOrder},     {"BY", TokenType::kBy},
      {"ASC", TokenType::kAsc},         {"DESC", TokenType::kDesc},
      {"LIMIT", TokenType::kLimit},     {"OFFSET", TokenType::kOffset},
      {"BETWEEN", TokenType::kBetween}, {"IS", TokenType::kIs},
      {"AS", TokenType::kAs},           {"BEGIN", TokenType::kBegin},
      {"COMMIT", TokenType::kCommit},   {"ROLLBACK", TokenType::kRollback},
      {"EXPLAIN", TokenType::kExplain}, {"IF", TokenType::kIf},
      {"EXISTS", TokenType::kExists},   {"INTEGER", TokenType::kInteger},
      {"INT", TokenType::kInteger},     {"REAL", TokenType::kReal},
      {"FLOAT", TokenType::kReal},      {"DOUBLE", TokenType::kReal},
      {"TEXT", TokenType::kText},       {"VARCHAR", TokenType::kText},
      {"VECTOR", TokenType::kVector},
  };
  const auto it = kKeywords.find(ToUpper(identifier));
  return it == kKeywords.end() ? TokenType::kIdentifier : it->second;
}

std::string FormatSyntaxError(std::string_view sql, std::size_t offset,
                              std::string_view message) {
  std::string formatted = "at offset " + std::to_string(offset) + ": ";
  formatted.append(message);
  if (offset > sql.size()) {
    return formatted;
  }
  // A short excerpt around the offset, so the message names the text the user
  // wrote rather than only its index.
  constexpr std::size_t kContext = 20;
  const std::size_t begin = offset > kContext ? offset - kContext : 0;
  const std::size_t end = std::min(sql.size(), offset + kContext);
  std::string excerpt(sql.substr(begin, end - begin));
  std::ranges::replace(excerpt, '\n', ' ');
  formatted.append(" (near \"").append(excerpt).append("\")");
  return formatted;
}

char Lexer::Peek(std::size_t ahead) const noexcept {
  const std::size_t index = position_ + ahead;
  return index < sql_.size() ? sql_[index] : '\0';
}

void Lexer::SkipWhitespaceAndComments() {
  while (!AtEnd()) {
    const char c = Peek();
    if (std::isspace(static_cast<unsigned char>(c)) != 0) {
      ++position_;
      continue;
    }
    if (c == '-' && Peek(1) == '-') {
      while (!AtEnd() && Peek() != '\n') {
        ++position_;
      }
      continue;
    }
    if (c == '/' && Peek(1) == '*') {
      position_ += 2;
      while (!AtEnd() && !(Peek() == '*' && Peek(1) == '/')) {
        ++position_;
      }
      // An unterminated block comment simply runs to end of input, which the
      // parser then reports as an unexpected end rather than as a lexer error.
      if (!AtEnd()) {
        position_ += 2;
      }
      continue;
    }
    return;
  }
}

Result<Token> Lexer::LexNumber() {
  const std::size_t start = position_;
  while (IsDigit(Peek())) {
    ++position_;
  }

  // A '.' only continues the number when a digit follows it; otherwise it is
  // the qualified-name separator, as in `docs.id`.
  bool is_real = false;
  if (Peek() == '.' && IsDigit(Peek(1))) {
    is_real = true;
    ++position_;
    while (IsDigit(Peek())) {
      ++position_;
    }
  }
  if (Peek() == 'e' || Peek() == 'E') {
    const std::size_t exponent_start = position_;
    ++position_;
    if (Peek() == '+' || Peek() == '-') {
      ++position_;
    }
    if (IsDigit(Peek())) {
      is_real = true;
      while (IsDigit(Peek())) {
        ++position_;
      }
    } else {
      position_ = exponent_start;  // not an exponent after all
    }
  }

  const std::string_view text = sql_.substr(start, position_ - start);
  Token token;
  token.type = TokenType::kNumber;
  token.text = std::string(text);
  token.offset = start;

  if (is_real) {
    double parsed = 0.0;
    const auto [ptr, ec] =
        std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (ec != std::errc() || ptr != text.data() + text.size()) {
      return MakeError(ErrorCode::kSyntaxError,
                       FormatSyntaxError(sql_, start,
                                         "'" + std::string(text) +
                                             "' is not a valid number"));
    }
    token.value = Value::Real(parsed);
    return token;
  }

  std::int64_t parsed = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (ec != std::errc() || ptr != text.data() + text.size()) {
    // Out of int64 range is the realistic case here, and silently widening it
    // to a double would change what the value means.
    return MakeError(
        ErrorCode::kSyntaxError,
        FormatSyntaxError(sql_, start,
                          "integer literal '" + std::string(text) +
                              "' does not fit in a 64-bit integer"));
  }
  token.value = Value::Integer(parsed);
  return token;
}

Result<Token> Lexer::LexString() {
  const std::size_t start = position_;
  ++position_;  // opening quote

  std::string text;
  while (true) {
    if (AtEnd()) {
      return MakeError(
          ErrorCode::kSyntaxError,
          FormatSyntaxError(sql_, start, "unterminated string literal"));
    }
    const char c = sql_[position_];
    if (c == '\'') {
      // SQL escapes a quote by doubling it; a lone quote ends the string.
      if (Peek(1) == '\'') {
        text.push_back('\'');
        position_ += 2;
        continue;
      }
      ++position_;
      break;
    }
    text.push_back(c);
    ++position_;
  }

  Token token;
  token.type = TokenType::kString;
  token.text = text;
  token.value = Value::Text(text);
  token.offset = start;
  return token;
}

Token Lexer::LexIdentifierOrKeyword() {
  const std::size_t start = position_;
  while (IsIdentifierPart(Peek())) {
    ++position_;
  }
  const std::string_view text = sql_.substr(start, position_ - start);

  Token token;
  token.type = KeywordFor(text);
  // Identifiers keep their source case; keywords are matched case-insensitively
  // but their text is retained for error messages.
  token.text = std::string(text);
  token.offset = start;
  return token;
}

Result<Token> Lexer::LexOperator() {
  const std::size_t start = position_;
  const char c = sql_[position_];

  Token token;
  token.offset = start;

  // Longest match first: `<=>` must not be read as `<=` followed by `>`.
  const auto emit = [&](TokenType type, std::size_t length) {
    token.type = type;
    token.text = std::string(sql_.substr(start, length));
    position_ += length;
  };

  switch (c) {
    case ',':
      emit(TokenType::kComma, 1);
      return token;
    case ';':
      emit(TokenType::kSemicolon, 1);
      return token;
    case '(':
      emit(TokenType::kLeftParen, 1);
      return token;
    case ')':
      emit(TokenType::kRightParen, 1);
      return token;
    case '*':
      emit(TokenType::kStar, 1);
      return token;
    case '+':
      emit(TokenType::kPlus, 1);
      return token;
    case '-':
      emit(TokenType::kMinus, 1);
      return token;
    case '/':
      emit(TokenType::kSlash, 1);
      return token;
    case '.':
      emit(TokenType::kDot, 1);
      return token;
    case '?':
      emit(TokenType::kParameter, 1);
      return token;
    case '=':
      emit(TokenType::kEqual, 1);
      return token;
    case '<':
      if (Peek(1) == '=' && Peek(2) == '>') {
        emit(TokenType::kVectorDistance, 3);
      } else if (Peek(1) == '=') {
        emit(TokenType::kLessEqual, 2);
      } else if (Peek(1) == '>') {
        emit(TokenType::kNotEqual, 2);
      } else {
        emit(TokenType::kLess, 1);
      }
      return token;
    case '>':
      if (Peek(1) == '=') {
        emit(TokenType::kGreaterEqual, 2);
      } else {
        emit(TokenType::kGreater, 1);
      }
      return token;
    case '!':
      if (Peek(1) == '=') {
        emit(TokenType::kNotEqual, 2);
        return token;
      }
      break;
    default:
      break;
  }

  return MakeError(
      ErrorCode::kSyntaxError,
      FormatSyntaxError(sql_, start,
                        "unexpected character '" + std::string(1, c) + "'"));
}

Result<Token> Lexer::Next() {
  SkipWhitespaceAndComments();
  if (AtEnd()) {
    Token token;
    token.type = TokenType::kEndOfInput;
    token.offset = position_;
    return token;
  }

  const char c = sql_[position_];
  if (IsDigit(c)) {
    return LexNumber();
  }
  if (c == '\'') {
    return LexString();
  }
  if (IsIdentifierStart(c)) {
    return LexIdentifierOrKeyword();
  }
  return LexOperator();
}

}  // namespace vectorlite
