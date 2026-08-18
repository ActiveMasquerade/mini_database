// tests/btree/tree_fixture.hpp
//
// Shared setup for the B+Tree tests: a pager over a temp-directory database,
// plus byte-conversion helpers. Kept out of the test bodies so the tests read
// as statements about the tree rather than about file management.

#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "btree/btree.hpp"
#include "common/types.hpp"
#include "pager/pager.hpp"
#include "util/logging.hpp"

namespace vectorlite::testing_support {

inline std::vector<std::byte> Bytes(std::string_view text) {
  std::vector<std::byte> out;
  out.reserve(text.size());
  for (const char c : text) {
    out.push_back(static_cast<std::byte>(c));
  }
  return out;
}

inline std::string ToString(std::span<const std::byte> bytes) {
  std::string out;
  out.reserve(bytes.size());
  for (const std::byte b : bytes) {
    out.push_back(static_cast<char>(b));
  }
  return out;
}

class TreeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() /
           ("vectorlite_btree_test_" + std::string(info->name()));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "tree.db";
    OpenPager();
  }

  void TearDown() override {
    tree_.reset();
    pager_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void OpenPager() {
    PagerOptions options;
    // Comfortably more than the tree's height, since insert and delete pin
    // every node on the path at once.
    options.buffer_pool_pages = 128;
    options.logger = Logger(LogLevel::kOff, NullSink());
    auto pager = Pager::Open(path_, options);
    ASSERT_TRUE(pager.has_value()) << pager.error().ToString();
    pager_ = std::move(*pager);
  }

  void CreateTree() {
    auto tree = BTree::Create(*pager_);
    ASSERT_TRUE(tree.has_value()) << tree.error().ToString();
    tree_ = std::make_unique<BTree>(*tree);
  }

  [[nodiscard]] BTree& tree() { return *tree_; }
  [[nodiscard]] Pager& pager() { return *pager_; }

  // Fails the current test if any SPEC 7.1 invariant is broken.
  void ExpectValid(std::string_view context = {}) {
    auto stats = tree_->Validate();
    ASSERT_TRUE(stats.has_value())
        << "invariant violated" << (context.empty() ? "" : " after ") << context
        << ": " << stats.error().message();
  }

  std::filesystem::path dir_;
  std::filesystem::path path_;
  std::unique_ptr<Pager> pager_;
  std::unique_ptr<BTree> tree_;
};

}  // namespace vectorlite::testing_support
