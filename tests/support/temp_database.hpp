// tests/support/temp_database.hpp
//
// A temp-directory-backed pager shared by the tests of every subsystem above
// the pager. Each test gets its own directory named after itself, so a failing
// run leaves an inspectable file and parallel ctest runs never collide.

#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include <gtest/gtest.h>

#include "pager/pager.hpp"
#include "util/logging.hpp"

namespace vectorlite::testing_support {

// Names a scratch directory after the running test. `tag` separates fixtures
// that would otherwise pick the same name in different suites.
inline std::filesystem::path TempDirForCurrentTest(const std::string& tag) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  const std::string name =
      info == nullptr ? std::string("unknown") : std::string(info->name());
  return std::filesystem::temp_directory_path() /
         ("vectorlite_" + tag + "_test_" + name);
}

inline PagerOptions QuietPagerOptions(std::size_t pool_pages = 128) {
  PagerOptions options;
  options.buffer_pool_pages = pool_pages;
  options.logger = Logger(LogLevel::kOff, NullSink());
  return options;
}

// Fixture holding one database file for the duration of a test. Subclasses
// name themselves via `tag` so their scratch directories stay distinct.
template <const char* kTag>
class TempDatabaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = TempDirForCurrentTest(kTag);
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "vectorlite.db";
  }

  void TearDown() override {
    pager_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  // Opens (or reopens) the pager on the same path, which is how a test asserts
  // that something survived a restart.
  void OpenPager(std::size_t pool_pages = 128) {
    pager_.reset();
    auto pager = Pager::Open(path_, QuietPagerOptions(pool_pages));
    ASSERT_TRUE(pager.has_value()) << pager.error().ToString();
    pager_ = std::move(*pager);
  }

  [[nodiscard]] Pager& pager() { return *pager_; }

  std::filesystem::path dir_;
  std::filesystem::path path_;
  std::unique_ptr<Pager> pager_;
};

}  // namespace vectorlite::testing_support
