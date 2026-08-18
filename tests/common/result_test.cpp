#include "common/result.hpp"

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "common/error.hpp"

namespace vectorlite {
namespace {

TEST(ErrorCodeTest, RecoverableCodesAreNotFatal) {
  EXPECT_FALSE(IsFatal(ErrorCode::kSyntaxError));
  EXPECT_FALSE(IsFatal(ErrorCode::kTableNotFound));
  EXPECT_FALSE(IsFatal(ErrorCode::kConstraintViolation));
  // SPEC 17 lists WAL corruption as recoverable: it is repaired by redo/undo,
  // not silently ignored and not fatal.
  EXPECT_FALSE(IsFatal(ErrorCode::kWalCorruption));
}

TEST(ErrorCodeTest, FatalCodesAreFatal) {
  EXPECT_TRUE(IsFatal(ErrorCode::kChecksumMismatch));
  EXPECT_TRUE(IsFatal(ErrorCode::kInvalidPageType));
  EXPECT_TRUE(IsFatal(ErrorCode::kInvariantViolation));
}

TEST(ErrorCodeTest, EveryCodeHasAName) {
  // A missing switch arm would return "kUnknown" and make a log line useless.
  EXPECT_EQ(ErrorCodeName(ErrorCode::kOk), "kOk");
  EXPECT_EQ(ErrorCodeName(ErrorCode::kSyntaxError), "kSyntaxError");
  EXPECT_EQ(ErrorCodeName(ErrorCode::kNoSpaceLeft), "kNoSpaceLeft");
  EXPECT_EQ(ErrorCodeName(ErrorCode::kChecksumMismatch), "kChecksumMismatch");
  EXPECT_EQ(ErrorCodeName(ErrorCode::kInternal), "kInternal");
}

TEST(ErrorTest, ToStringIncludesCodeAndMessage) {
  const Error err(ErrorCode::kTableNotFound, "no such table: docs");
  EXPECT_EQ(err.ToString(), "kTableNotFound: no such table: docs");
}

TEST(ErrorTest, ToStringOmitsSeparatorWhenMessageEmpty) {
  const Error err(ErrorCode::kCorruptPage);
  EXPECT_EQ(err.ToString(), "kCorruptPage");
}

TEST(ErrorTest, IsFatalMatchesCode) {
  EXPECT_TRUE(Error(ErrorCode::kChecksumMismatch, "page 7").is_fatal());
  EXPECT_FALSE(Error(ErrorCode::kSyntaxError, "near ','").is_fatal());
}

TEST(ResultTest, HoldsValueOnSuccess) {
  const Result<int> result = 42;
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, 42);
}

TEST(ResultTest, MakeErrorConvertsToAnyResultType) {
  const auto make = []() -> Result<std::string> {
    return MakeError(ErrorCode::kColumnNotFound, "no column 'embedding'");
  };
  const Result<std::string> result = make();
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), ErrorCode::kColumnNotFound);
  EXPECT_EQ(result.error().message(), "no column 'embedding'");
}

TEST(ResultTest, StatusOkHasNoError) {
  const Status status = Ok();
  EXPECT_TRUE(status.has_value());
}

TEST(ResultTest, StatusCarriesError) {
  const auto fail = []() -> Status {
    return MakeError(ErrorCode::kIoError, "disk gone");
  };
  const Status status = fail();
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kIoError);
}

TEST(ResultTest, SupportsMoveOnlyValues) {
  const auto make = []() -> Result<std::unique_ptr<int>> {
    return std::make_unique<int>(7);
  };
  Result<std::unique_ptr<int>> result = make();
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(**result, 7);
}

TEST(ResultTest, AndThenChainsOnSuccess) {
  const Result<int> result =
      Result<int>{2}.and_then([](int v) -> Result<int> { return v * 3; });
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, 6);
}

TEST(ResultTest, AndThenShortCircuitsOnError) {
  bool ran = false;
  const Result<int> start = MakeError(ErrorCode::kKeyNotFound, "missing");
  const Result<int> result = start.and_then([&ran](int v) -> Result<int> {
    ran = true;
    return v * 3;
  });
  EXPECT_FALSE(ran);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), ErrorCode::kKeyNotFound);
}

TEST(ResultTest, ErrorPropagatesThroughTransform) {
  const Result<int> start = MakeError(ErrorCode::kCorruptPage, "page 3");
  const Result<double> result =
      start.transform([](int v) { return static_cast<double>(v); });
  ASSERT_FALSE(result.has_value());
  EXPECT_TRUE(result.error().is_fatal());
  EXPECT_EQ(result.error().message(), "page 3");
}

TEST(ResultTest, MakeErrorFromExistingErrorPreservesIt) {
  const Error original(ErrorCode::kDuplicateKey, "key 5 exists");
  const Result<int> result = MakeError(original);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), original);
}

}  // namespace
}  // namespace vectorlite
