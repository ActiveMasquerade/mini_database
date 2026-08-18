// include/common/result.hpp
//
// Result<T> is the return type of every public API in the engine (SPEC 17).
// It is a thin alias over std::expected so callers get the standard monadic
// operations (and_then/transform/or_else) for free rather than a bespoke
// vocabulary.

#pragma once

#include <expected>
#include <string>
#include <utility>

#include "common/error.hpp"

namespace vectorlite {

template <typename T>
using Result = std::expected<T, Error>;

// The value-less form, for APIs that either succeed or fail. Spelled Status so
// call sites read as `Status s = pager.Flush();` rather than Result<void>.
using Status = Result<void>;

// Builds the error alternative. Deduces to std::unexpected so it can be
// returned from any Result<T> without naming T:
//   return MakeError(ErrorCode::kTableNotFound, "no such table: docs");
[[nodiscard]] inline std::unexpected<Error> MakeError(ErrorCode code,
                                                      std::string message) {
  return std::unexpected(Error(code, std::move(message)));
}

[[nodiscard]] inline std::unexpected<Error> MakeError(Error error) {
  return std::unexpected(std::move(error));
}

// Explicit success for Status-returning functions. `return {};` also works;
// this exists so success is greppable.
[[nodiscard]] inline Status Ok() noexcept { return Status{}; }

}  // namespace vectorlite
