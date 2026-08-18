#include "util/logging.hpp"

#include <cstdio>
#include <string_view>
#include <utility>

namespace vectorlite {

std::string_view LogLevelName(LogLevel level) noexcept {
  switch (level) {
    case LogLevel::kTrace:
      return "TRACE";
    case LogLevel::kDebug:
      return "DEBUG";
    case LogLevel::kInfo:
      return "INFO";
    case LogLevel::kWarn:
      return "WARN";
    case LogLevel::kError:
      return "ERROR";
    case LogLevel::kOff:
      return "OFF";
  }
  return "UNKNOWN";
}

LogSink StderrSink() {
  return [](const LogRecord& record) {
    // Written with a single fwrite-style call per record so interleaved output
    // from concurrent loggers stays line-atomic on POSIX.
    const std::string_view level = LogLevelName(record.level);
    std::fprintf(stderr, "%-5.*s [%.*s] %.*s\n", static_cast<int>(level.size()),
                 level.data(), static_cast<int>(record.subsystem.size()),
                 record.subsystem.data(),
                 static_cast<int>(record.message.size()),
                 record.message.data());
  };
}

LogSink NullSink() {
  return [](const LogRecord&) {};
}

Logger::Logger() : min_level_(LogLevel::kInfo), sink_(StderrSink()) {}

Logger::Logger(LogLevel min_level, LogSink sink)
    : min_level_(min_level), sink_(std::move(sink)) {}

void Logger::LogMessage(LogLevel level, std::string_view subsystem,
                        std::string_view message) const {
  if (!enabled(level) || !sink_) {
    return;
  }
  sink_(LogRecord{.level = level, .subsystem = subsystem, .message = message});
}

}  // namespace vectorlite
