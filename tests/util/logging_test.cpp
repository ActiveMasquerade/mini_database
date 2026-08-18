#include "util/logging.hpp"

#include <format>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace vectorlite::testing_support {

// Counts how many times std::format actually formatted it, so a test can
// prove a below-threshold call site never reaches std::format at all.
struct CountingArg {
  static inline int format_calls = 0;
};

}  // namespace vectorlite::testing_support

template <>
struct std::formatter<vectorlite::testing_support::CountingArg>
    : std::formatter<const char*> {
  auto format(const vectorlite::testing_support::CountingArg& /*arg*/,
              std::format_context& ctx) const {
    ++vectorlite::testing_support::CountingArg::format_calls;
    return std::formatter<const char*>::format("counted", ctx);
  }
};

namespace vectorlite {
namespace {

using testing_support::CountingArg;

struct CapturedRecord {
  LogLevel level;
  std::string subsystem;
  std::string message;
};

// Sinks receive string_views into the caller's storage, so a capturing sink
// must copy. Returns a sink bound to `out`, which must outlive the Logger.
LogSink CapturingSink(std::vector<CapturedRecord>& out) {
  return [&out](const LogRecord& record) {
    out.push_back(CapturedRecord{.level = record.level,
                                 .subsystem = std::string(record.subsystem),
                                 .message = std::string(record.message)});
  };
}

TEST(LogLevelTest, NamesAreStable) {
  EXPECT_EQ(LogLevelName(LogLevel::kTrace), "TRACE");
  EXPECT_EQ(LogLevelName(LogLevel::kInfo), "INFO");
  EXPECT_EQ(LogLevelName(LogLevel::kError), "ERROR");
}

TEST(LoggerTest, ForwardsRecordToSink) {
  std::vector<CapturedRecord> captured;
  const Logger logger(LogLevel::kTrace, CapturingSink(captured));

  logger.Info("pager", "opened {} pages", 12);

  ASSERT_EQ(captured.size(), 1U);
  EXPECT_EQ(captured[0].level, LogLevel::kInfo);
  EXPECT_EQ(captured[0].subsystem, "pager");
  EXPECT_EQ(captured[0].message, "opened 12 pages");
}

TEST(LoggerTest, DropsRecordsBelowMinLevel) {
  std::vector<CapturedRecord> captured;
  const Logger logger(LogLevel::kWarn, CapturingSink(captured));

  logger.Trace("btree", "descend");
  logger.Debug("btree", "split");
  logger.Info("btree", "inserted");
  logger.Warn("btree", "node nearly full");
  logger.Error("btree", "invariant violated");

  ASSERT_EQ(captured.size(), 2U);
  EXPECT_EQ(captured[0].level, LogLevel::kWarn);
  EXPECT_EQ(captured[1].level, LogLevel::kError);
}

TEST(LoggerTest, LevelOffDropsEverything) {
  std::vector<CapturedRecord> captured;
  const Logger logger(LogLevel::kOff, CapturingSink(captured));

  logger.Error("wal", "commit failed");

  EXPECT_TRUE(captured.empty());
  EXPECT_FALSE(logger.enabled(LogLevel::kError));
}

// A disabled call site must not pay for formatting. This is the guarantee that
// makes Trace() calls acceptable on the page-traversal hot path.
TEST(LoggerTest, DoesNotFormatArgumentsWhenDisabled) {
  std::vector<CapturedRecord> captured;
  const Logger logger(LogLevel::kError, CapturingSink(captured));

  CountingArg::format_calls = 0;
  logger.Debug("btree", "value {}", CountingArg{});
  EXPECT_EQ(CountingArg::format_calls, 0);
  EXPECT_TRUE(captured.empty());

  logger.Error("btree", "value {}", CountingArg{});
  EXPECT_EQ(CountingArg::format_calls, 1);
  ASSERT_EQ(captured.size(), 1U);
  EXPECT_EQ(captured[0].message, "value counted");
}

TEST(LoggerTest, EnabledReflectsThreshold) {
  const Logger logger(LogLevel::kInfo, NullSink());
  EXPECT_FALSE(logger.enabled(LogLevel::kTrace));
  EXPECT_FALSE(logger.enabled(LogLevel::kDebug));
  EXPECT_TRUE(logger.enabled(LogLevel::kInfo));
  EXPECT_TRUE(logger.enabled(LogLevel::kError));
}

TEST(LoggerTest, DefaultLoggerIsInfoLevel) {
  const Logger logger;
  EXPECT_EQ(logger.min_level(), LogLevel::kInfo);
}

TEST(LoggerTest, LogMessageAcceptsPreformattedText) {
  std::vector<CapturedRecord> captured;
  const Logger logger(LogLevel::kTrace, CapturingSink(captured));

  logger.LogMessage(LogLevel::kWarn, "wal", "checksum mismatch on record 4");

  ASSERT_EQ(captured.size(), 1U);
  EXPECT_EQ(captured[0].message, "checksum mismatch on record 4");
}

// Two loggers with independent sinks confirm there is no shared global state
// (SPEC 1).
TEST(LoggerTest, LoggersAreIndependent) {
  std::vector<CapturedRecord> a_records;
  std::vector<CapturedRecord> b_records;
  const Logger a(LogLevel::kTrace, CapturingSink(a_records));
  const Logger b(LogLevel::kError, CapturingSink(b_records));

  a.Info("pager", "from a");
  b.Info("pager", "from b");

  ASSERT_EQ(a_records.size(), 1U);
  EXPECT_EQ(a_records[0].message, "from a");
  EXPECT_TRUE(b_records.empty());
}

}  // namespace
}  // namespace vectorlite
