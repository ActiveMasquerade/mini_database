// tests/transaction/transaction_test.cpp
//
// SPEC 18 requires rollback tests and a crash-recovery test that kills the
// process mid-commit, restarts, and verifies WAL redo/undo restored a
// consistent state. M7's exit criteria are exactly those two.
//
// The crash tests fork and let the child die inside Commit at a chosen point
// (TransactionManager::CrashPoint), so the "crash" is a real process death with
// no destructors, no flush, and no chance to tidy up — which is the only
// version of the scenario worth trusting.

#include <unistd.h>

#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "storage/database.hpp"
#include "support/temp_database.hpp"
#include "transaction/transaction_manager.hpp"
#include "wal/wal.hpp"

#include <sys/wait.h>

namespace vectorlite {
namespace {

class TransactionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = testing_support::TempDirForCurrentTest("transaction");
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "vectorlite.db";
    OpenDatabase();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  static DatabaseOptions QuietOptions() {
    DatabaseOptions options;
    options.logger = Logger(LogLevel::kOff, NullSink());
    return options;
  }

  void OpenDatabase() {
    db_.reset();
    auto db = Database::Create(path_, QuietOptions());
    ASSERT_TRUE(db.has_value()) << db.error().ToString();
    db_ = std::make_unique<Database>(std::move(*db));
  }

  ResultSet Run(const std::string& sql) {
    auto result = db_->Execute(sql);
    EXPECT_TRUE(result.has_value())
        << sql << "\n  -> "
        << (result.has_value() ? "" : result.error().ToString());
    return result.value_or(ResultSet{});
  }

  Error RunExpectingError(const std::string& sql) {
    auto result = db_->Execute(sql);
    EXPECT_FALSE(result.has_value()) << "expected a failure: " << sql;
    return result.has_value() ? Error(ErrorCode::kOk, "no error")
                              : result.error();
  }

  std::vector<std::string> Ids(const std::string& sql) {
    std::vector<std::string> ids;
    for (const Row& row : Run(sql).rows) {
      ids.push_back(row.front().ToString());
    }
    return ids;
  }

  void SeedAccounts() {
    Run("CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER);");
    Run("INSERT INTO accounts VALUES (1, 100), (2, 200);");
  }

  // Runs `body` in a forked child that is expected to die inside it. Returns
  // the child's exit status. The parent's own database handle must be closed
  // first: the child inherits the file, and two writers would race.
  template <typename Body>
  int RunInDoomedChild(Body&& body) {
    const pid_t pid = fork();
    EXPECT_NE(pid, -1) << "fork failed";
    if (pid == 0) {
      body();
      // Reaching here means the crash point did not fire, which the parent
      // detects as an unexpected exit code.
      std::_Exit(42);
    }
    int status = 0;
    EXPECT_EQ(waitpid(pid, &status, 0), pid);
    return status;
  }

  std::filesystem::path dir_;
  std::filesystem::path path_;
  std::unique_ptr<Database> db_;
};

// --- Autocommit
// ---------------------------------------------------------------

TEST_F(TransactionTest, StatementsOutsideATransactionCommitOnTheirOwn) {
  SeedAccounts();
  EXPECT_FALSE(db_->in_transaction());
  ASSERT_TRUE(db_->Close().has_value());

  OpenDatabase();
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2"}));
}

// A statement that fails partway must leave nothing behind, which is what makes
// autocommit per-statement atomicity rather than per-row.
TEST_F(TransactionTest, AFailedStatementLeavesNoPartialWork) {
  SeedAccounts();
  // The third tuple duplicates an existing primary key, so the whole
  // multi-row INSERT must fail and insert none of its rows.
  const Error error = RunExpectingError(
      "INSERT INTO accounts VALUES (3, 300), (4, 400), (1, 1);");
  EXPECT_EQ(error.code(), ErrorCode::kConstraintViolation);
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2"}));
}

// --- Explicit transactions
// ----------------------------------------------------

TEST_F(TransactionTest, CommitMakesChangesVisibleAndDurable) {
  SeedAccounts();
  Run("BEGIN;");
  EXPECT_TRUE(db_->in_transaction());
  Run("INSERT INTO accounts VALUES (3, 300);");
  Run("UPDATE accounts SET balance = 150 WHERE id = 1;");
  Run("COMMIT;");
  EXPECT_FALSE(db_->in_transaction());

  ASSERT_TRUE(db_->Close().has_value());
  OpenDatabase();
  EXPECT_EQ(Ids("SELECT balance FROM accounts;"),
            (std::vector<std::string>{"150", "200", "300"}));
}

TEST_F(TransactionTest, RollbackUndoesInsertsUpdatesAndDeletes) {
  SeedAccounts();
  Run("BEGIN;");
  Run("INSERT INTO accounts VALUES (3, 300);");
  Run("UPDATE accounts SET balance = 999 WHERE id = 1;");
  Run("DELETE FROM accounts WHERE id = 2;");
  // Inside the transaction the changes are visible to this connection.
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "3"}));

  Run("ROLLBACK;");
  EXPECT_FALSE(db_->in_transaction());
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2"}));
  EXPECT_EQ(Ids("SELECT balance FROM accounts;"),
            (std::vector<std::string>{"100", "200"}));
}

TEST_F(TransactionTest, RollbackSurvivesReopen) {
  SeedAccounts();
  Run("BEGIN;");
  Run("INSERT INTO accounts VALUES (3, 300);");
  Run("ROLLBACK;");
  ASSERT_TRUE(db_->Close().has_value());

  OpenDatabase();
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2"}));
}

TEST_F(TransactionTest, RollbackUndoesACreateTable) {
  SeedAccounts();
  Run("BEGIN;");
  Run("CREATE TABLE scratch (id INTEGER PRIMARY KEY);");
  EXPECT_TRUE(db_->Execute("SELECT * FROM scratch;").has_value());
  Run("ROLLBACK;");
  // The catalog lives in ordinary pages, so undoing the transaction undoes the
  // schema change along with everything else.
  EXPECT_EQ(RunExpectingError("SELECT * FROM scratch;").code(),
            ErrorCode::kTableNotFound);
}

TEST_F(TransactionTest, RollbackUndoesManyRowsAcrossASplitTree) {
  Run("CREATE TABLE t (id INTEGER PRIMARY KEY, payload TEXT);");
  Run("INSERT INTO t VALUES (0, 'seed');");

  Run("BEGIN;");
  for (int i = 1; i <= 1500; ++i) {
    Run("INSERT INTO t VALUES (" + std::to_string(i) + ", 'row');");
  }
  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(), 1501U);

  Run("ROLLBACK;");
  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(), 1U);
  EXPECT_EQ(Ids("SELECT id FROM t;"), (std::vector<std::string>{"0"}));
}

TEST_F(TransactionTest, RejectsNestedBeginAndStrayCommit) {
  SeedAccounts();
  Run("BEGIN;");
  EXPECT_EQ(RunExpectingError("BEGIN;").code(),
            ErrorCode::kTransactionConflict);
  Run("COMMIT;");
  EXPECT_EQ(RunExpectingError("COMMIT;").code(), ErrorCode::kInvalidArgument);
  EXPECT_EQ(RunExpectingError("ROLLBACK;").code(), ErrorCode::kInvalidArgument);
}

// A statement failing inside an explicit transaction does not end it: the
// caller decides whether to roll back.
TEST_F(TransactionTest, AFailedStatementDoesNotEndAnExplicitTransaction) {
  SeedAccounts();
  Run("BEGIN;");
  Run("INSERT INTO accounts VALUES (3, 300);");
  EXPECT_FALSE(db_->Execute("INSERT INTO accounts VALUES (1, 1);").has_value());
  EXPECT_TRUE(db_->in_transaction());
  Run("ROLLBACK;");
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2"}));
}

// --- WAL mechanics
// ------------------------------------------------------------

TEST_F(TransactionTest, TheLogIsReleasedAfterACommit) {
  SeedAccounts();
  Run("BEGIN;");
  Run("INSERT INTO accounts VALUES (3, 300);");
  Run("COMMIT;");
  // Once the data pages are durable the log has nothing left to say, so the
  // chain is freed and the header stops naming it.
  EXPECT_FALSE(db_->pager().wal_head().IsValid());
}

TEST_F(TransactionTest, WalPagesAreRecycledRatherThanLeaked) {
  SeedAccounts();
  Run("BEGIN;");
  Run("INSERT INTO accounts VALUES (3, 300);");
  Run("COMMIT;");
  const std::uint32_t after_first = db_->pager().page_count();

  for (int i = 4; i < 20; ++i) {
    Run("BEGIN;");
    Run("INSERT INTO accounts VALUES (" + std::to_string(i) + ", 1);");
    Run("COMMIT;");
  }
  // Released WAL pages go back on the free list, so repeated transactions
  // reuse them instead of growing the file without bound.
  EXPECT_LT(db_->pager().page_count(), after_first + 40);
}

TEST_F(TransactionTest, ReadingAnEmptyLogFindsNothingToDo) {
  SeedAccounts();
  ASSERT_TRUE(db_->Close().has_value());
  OpenDatabase();
  EXPECT_FALSE(db_->recovery_report().did_work());
}

TEST_F(TransactionTest, ARecordSurvivesTheRoundTripThroughWalPages) {
  auto pager =
      Pager::Open(dir_ / "wal_only.db", testing_support::QuietPagerOptions());
  ASSERT_TRUE(pager.has_value()) << pager.error().ToString();

  WalWriter writer(**pager);
  // Enough page images to span several WAL pages, which is where a record that
  // straddles a page boundary gets exercised.
  std::vector<std::byte> image(kPageSize, std::byte{0xAB});
  for (int i = 0; i < 5; ++i) {
    auto lsn = writer.Append(WalRecordType::kBeforeImage, /*transaction=*/7,
                             PageId{static_cast<std::uint32_t>(i)}, image);
    ASSERT_TRUE(lsn.has_value()) << lsn.error().ToString();
  }
  ASSERT_TRUE(
      writer.Append(WalRecordType::kCommit, 7, kInvalidPageId, {}).has_value());
  ASSERT_TRUE(writer.Flush().has_value());

  auto records = ReadWalChain(**pager, (*pager)->wal_head());
  ASSERT_TRUE(records.has_value()) << records.error().ToString();
  ASSERT_EQ(records->size(), 6U);
  EXPECT_EQ((*records)[0].type, WalRecordType::kBeforeImage);
  EXPECT_EQ((*records)[0].transaction, 7U);
  EXPECT_EQ((*records)[0].image().size(), kPageSize);
  EXPECT_EQ((*records)[5].type, WalRecordType::kCommit);
}

// --- Crash recovery (SPEC 18)
// --------------------------------------------------

// Crash after the log is durable but before any data page is written. The
// transaction committed, so recovery must redo it.
TEST_F(TransactionTest, CrashAfterWalSyncRedoesTheCommittedTransaction) {
  SeedAccounts();
  ASSERT_TRUE(db_->Close().has_value());
  db_.reset();

  const int status = RunInDoomedChild([this] {
    auto db = Database::Create(path_, QuietOptions());
    if (!db.has_value()) {
      std::_Exit(2);
    }
    db->set_crash_point(TransactionManager::CrashPoint::kAfterWalSync);
    if (!db->Execute("BEGIN;").has_value()) {
      std::_Exit(3);
    }
    if (!db->Execute("INSERT INTO accounts VALUES (3, 300);").has_value()) {
      std::_Exit(4);
    }
    static_cast<void>(db->Execute("COMMIT;"));
  });
  ASSERT_TRUE(WIFEXITED(status)) << "child did not exit normally";
  ASSERT_EQ(WEXITSTATUS(status), 0) << "the crash point did not fire";

  OpenDatabase();
  const RecoveryReport& report = db_->recovery_report();
  EXPECT_TRUE(report.did_work());
  EXPECT_EQ(report.transactions_committed, 1U);
  EXPECT_EQ(report.transactions_rolled_back, 0U);
  EXPECT_GT(report.pages_redone, 0U);

  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2", "3"}));
  // Recovery consumed the log, so a second open has nothing to do.
  EXPECT_FALSE(db_->pager().wal_head().IsValid());
}

// Crash after the commit record is buffered but before the log is synced. The
// transaction never committed, so recovery must undo whatever reached disk.
TEST_F(TransactionTest, CrashBeforeWalSyncRollsTheTransactionBack) {
  SeedAccounts();
  ASSERT_TRUE(db_->Close().has_value());
  db_.reset();

  const int status = RunInDoomedChild([this] {
    auto db = Database::Create(path_, QuietOptions());
    if (!db.has_value()) {
      std::_Exit(2);
    }
    db->set_crash_point(TransactionManager::CrashPoint::kBeforeWalSync);
    if (!db->Execute("BEGIN;").has_value()) {
      std::_Exit(3);
    }
    if (!db->Execute("UPDATE accounts SET balance = 999;").has_value()) {
      std::_Exit(4);
    }
    static_cast<void>(db->Execute("COMMIT;"));
  });
  ASSERT_TRUE(WIFEXITED(status)) << "child did not exit normally";
  ASSERT_EQ(WEXITSTATUS(status), 0) << "the crash point did not fire";

  OpenDatabase();
  EXPECT_EQ(Ids("SELECT balance FROM accounts;"),
            (std::vector<std::string>{"100", "200"}));
}

// A transaction interrupted with no commit at all — the process simply dies
// mid-transaction — must leave the database as it was.
TEST_F(TransactionTest, CrashMidTransactionLeavesTheDatabaseUntouched) {
  SeedAccounts();
  ASSERT_TRUE(db_->Close().has_value());
  db_.reset();

  const int status = RunInDoomedChild([this] {
    auto db = Database::Create(path_, QuietOptions());
    if (!db.has_value()) {
      std::_Exit(2);
    }
    if (!db->Execute("BEGIN;").has_value()) {
      std::_Exit(3);
    }
    for (int i = 3; i < 500; ++i) {
      if (!db->Execute("INSERT INTO accounts VALUES (" + std::to_string(i) +
                       ", 1);")
               .has_value()) {
        std::_Exit(4);
      }
    }
    // Die with the transaction open and never committed.
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);

  OpenDatabase();
  EXPECT_EQ(Ids("SELECT id FROM accounts;"),
            (std::vector<std::string>{"1", "2"}));
}

// The B+Tree invariants have to hold after recovery, not merely the row counts:
// a redo that restored some pages of a split and not others would still return
// plausible rows for a while.
TEST_F(TransactionTest, TreeInvariantsHoldAfterRecovery) {
  Run("CREATE TABLE t (id INTEGER PRIMARY KEY, payload TEXT);");
  for (int i = 0; i < 400; ++i) {
    Run("INSERT INTO t VALUES (" + std::to_string(i) + ", 'seed');");
  }
  ASSERT_TRUE(db_->Close().has_value());
  db_.reset();

  const int status = RunInDoomedChild([this] {
    auto db = Database::Create(path_, QuietOptions());
    if (!db.has_value()) {
      std::_Exit(2);
    }
    db->set_crash_point(TransactionManager::CrashPoint::kAfterWalSync);
    if (!db->Execute("BEGIN;").has_value()) {
      std::_Exit(3);
    }
    for (int i = 400; i < 1200; ++i) {
      if (!db->Execute("INSERT INTO t VALUES (" + std::to_string(i) +
                       ", 'added');")
               .has_value()) {
        std::_Exit(4);
      }
    }
    static_cast<void>(db->Execute("COMMIT;"));
  });
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0) << "the crash point did not fire";

  OpenDatabase();
  EXPECT_EQ(Run("SELECT * FROM t;").rows.size(), 1200U);

  auto schema = db_->catalog().GetTable("t");
  ASSERT_TRUE(schema.has_value()) << schema.error().ToString();
  BTree tree(db_->pager(), schema->root);
  auto stats = tree.Validate();
  ASSERT_TRUE(stats.has_value())
      << "invariant violated after recovery: " << stats.error().message();
  EXPECT_EQ(stats->entry_count, 1200U);
}

}  // namespace
}  // namespace vectorlite
