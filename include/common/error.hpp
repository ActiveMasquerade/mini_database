// include/common/error.hpp
//
// The single error type carried by every public API's Result<T> (SPEC 17).
// No exceptions cross a subsystem boundary; fatal conditions are reported
// through this type up to main()/the embedding application rather than by
// calling std::abort().

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace vectorlite {

// SPEC 17 splits errors into two classes. The split is encoded in the numeric
// value so IsFatal() stays a constant-time comparison and new codes can be
// appended to either class without renumbering the other.
//
// Recoverable: the caller can reasonably continue (retry, report to the user,
// abort just this statement). Fatal: the database is in a state no higher
// layer can repair; the connection must be torn down.
enum class ErrorCode : std::uint16_t {
  kOk = 0,

  // --- Recoverable (SPEC 17) ---
  kSyntaxError = 1,
  kUnsupportedSyntax,
  kTableNotFound,
  kColumnNotFound,
  kIndexNotFound,
  kTableAlreadyExists,
  kConstraintViolation,
  kDuplicateKey,
  kKeyNotFound,
  kTypeMismatch,
  kInvalidArgument,
  kOutOfRange,
  kIoError,
  kWalCorruption,
  kTransactionConflict,
  kNoSpaceLeft,

  // --- Fatal (SPEC 17) ---
  kFatalBoundary = 1000,
  kChecksumMismatch = kFatalBoundary,
  kInvalidPageType,
  kCorruptPage,
  kInvariantViolation,
  kInternal,
};

// Fatal codes compare >= kFatalBoundary; see the enum comment.
[[nodiscard]] constexpr bool IsFatal(ErrorCode code) noexcept {
  return static_cast<std::uint16_t>(code) >=
         static_cast<std::uint16_t>(ErrorCode::kFatalBoundary);
}

[[nodiscard]] std::string_view ErrorCodeName(ErrorCode code) noexcept;

// An error code plus human-readable context. Cheap to move, never thrown.
class Error {
 public:
  Error(ErrorCode code, std::string message)
      : code_(code), message_(std::move(message)) {}

  explicit Error(ErrorCode code) : code_(code) {}

  [[nodiscard]] ErrorCode code() const noexcept { return code_; }
  [[nodiscard]] const std::string& message() const noexcept { return message_; }
  [[nodiscard]] bool is_fatal() const noexcept { return IsFatal(code_); }

  // "kTableNotFound: no such table: docs" — the form written to logs and
  // surfaced to the embedding application.
  [[nodiscard]] std::string ToString() const;

  friend bool operator==(const Error& lhs, const Error& rhs) = default;

 private:
  ErrorCode code_;
  std::string message_;
};

}  // namespace vectorlite
