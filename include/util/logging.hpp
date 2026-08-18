// include/util/logging.hpp
//
// Structured logging for the engine.
//
// SPEC 1 forbids global mutable state, so there is deliberately no singleton
// logger and no VL_LOG macro (SPEC 19 also bans macros). A Logger is an
// ordinary value that a subsystem receives at construction and stores by
// reference or by value; tests inject a capturing sink instead of scraping
// stderr.

#pragma once

#include <cstdint>
#include <format>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

namespace vectorlite {

enum class LogLevel : std::uint8_t {
  kTrace = 0,
  kDebug,
  kInfo,
  kWarn,
  kError,
  kOff,
};

[[nodiscard]] std::string_view LogLevelName(LogLevel level) noexcept;

struct LogRecord {
  LogLevel level = LogLevel::kInfo;
  // Which subsystem emitted this ("btree", "pager", "wal", ...). A view into
  // the caller's storage; sinks must not retain it past the call.
  std::string_view subsystem;
  std::string_view message;
};

using LogSink = std::function<void(const LogRecord&)>;

// Writes "LEVEL [subsystem] message" to stderr, one line per record.
[[nodiscard]] LogSink StderrSink();

// Discards every record. The default for tests that do not assert on logs.
[[nodiscard]] LogSink NullSink();

class Logger {
 public:
  // Defaults to kInfo on stderr.
  Logger();
  Logger(LogLevel min_level, LogSink sink);

  [[nodiscard]] LogLevel min_level() const noexcept { return min_level_; }

  [[nodiscard]] bool enabled(LogLevel level) const noexcept {
    return static_cast<std::uint8_t>(level) >=
               static_cast<std::uint8_t>(min_level_) &&
           min_level_ != LogLevel::kOff;
  }

  // Emits an already-formatted message.
  void LogMessage(LogLevel level, std::string_view subsystem,
                  std::string_view message) const;

  // Formatting overload. The level check happens before std::format runs, so
  // a disabled call site costs one comparison.
  template <typename... Args>
  void Log(LogLevel level, std::string_view subsystem,
           std::format_string<Args...> fmt, Args&&... args) const {
    if (!enabled(level)) {
      return;
    }
    LogMessage(level, subsystem, std::format(fmt, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void Trace(std::string_view subsystem, std::format_string<Args...> fmt,
             Args&&... args) const {
    Log(LogLevel::kTrace, subsystem, fmt, std::forward<Args>(args)...);
  }

  template <typename... Args>
  void Debug(std::string_view subsystem, std::format_string<Args...> fmt,
             Args&&... args) const {
    Log(LogLevel::kDebug, subsystem, fmt, std::forward<Args>(args)...);
  }

  template <typename... Args>
  void Info(std::string_view subsystem, std::format_string<Args...> fmt,
            Args&&... args) const {
    Log(LogLevel::kInfo, subsystem, fmt, std::forward<Args>(args)...);
  }

  template <typename... Args>
  void Warn(std::string_view subsystem, std::format_string<Args...> fmt,
            Args&&... args) const {
    Log(LogLevel::kWarn, subsystem, fmt, std::forward<Args>(args)...);
  }

  template <typename... Args>
  void Error(std::string_view subsystem, std::format_string<Args...> fmt,
             Args&&... args) const {
    Log(LogLevel::kError, subsystem, fmt, std::forward<Args>(args)...);
  }

 private:
  LogLevel min_level_;
  LogSink sink_;
};

}  // namespace vectorlite
