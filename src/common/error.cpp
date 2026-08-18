#include "common/error.hpp"

#include <string>
#include <string_view>

namespace vectorlite {

std::string_view ErrorCodeName(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::kOk:
      return "kOk";
    case ErrorCode::kSyntaxError:
      return "kSyntaxError";
    case ErrorCode::kUnsupportedSyntax:
      return "kUnsupportedSyntax";
    case ErrorCode::kTableNotFound:
      return "kTableNotFound";
    case ErrorCode::kColumnNotFound:
      return "kColumnNotFound";
    case ErrorCode::kIndexNotFound:
      return "kIndexNotFound";
    case ErrorCode::kTableAlreadyExists:
      return "kTableAlreadyExists";
    case ErrorCode::kConstraintViolation:
      return "kConstraintViolation";
    case ErrorCode::kDuplicateKey:
      return "kDuplicateKey";
    case ErrorCode::kKeyNotFound:
      return "kKeyNotFound";
    case ErrorCode::kTypeMismatch:
      return "kTypeMismatch";
    case ErrorCode::kInvalidArgument:
      return "kInvalidArgument";
    case ErrorCode::kOutOfRange:
      return "kOutOfRange";
    case ErrorCode::kIoError:
      return "kIoError";
    case ErrorCode::kWalCorruption:
      return "kWalCorruption";
    case ErrorCode::kTransactionConflict:
      return "kTransactionConflict";
    case ErrorCode::kNoSpaceLeft:
      return "kNoSpaceLeft";
    case ErrorCode::kChecksumMismatch:
      return "kChecksumMismatch";
    case ErrorCode::kInvalidPageType:
      return "kInvalidPageType";
    case ErrorCode::kCorruptPage:
      return "kCorruptPage";
    case ErrorCode::kInvariantViolation:
      return "kInvariantViolation";
    case ErrorCode::kInternal:
      return "kInternal";
  }
  return "kUnknown";
}

std::string Error::ToString() const {
  std::string out(ErrorCodeName(code_));
  if (!message_.empty()) {
    out += ": ";
    out += message_;
  }
  return out;
}

}  // namespace vectorlite
