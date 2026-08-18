// include/transaction/transaction_manager.hpp
//
// Transactions (SPEC 10) over the write-ahead log (SPEC 11).
//
// Isolation is READ COMMITTED, as SPEC 10 requires and no more: there is one
// writer at a time, and a reader sees what is committed in the pages it
// fetches. Serializable isolation would need MVCC, which SPEC 21 lists as a
// non-goal.
//
// The manager never asks callers to report their writes. It attaches observers
// to the buffer pool, so a page's before-image is captured wherever in the
// engine it happens to be modified, and the log is flushed before any dirty
// page can reach disk (RFC 0005). That means no mutation site can forget to
// log, which is the property that makes recovery trustworthy.
//
// Commit order, per SPEC 11:
//
//   modify page -> write WAL -> flush WAL (fsync) -> commit -> flush data pages
//
// and only once the data pages are durable is the log released.

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/pager.hpp"
#include "wal/wal.hpp"

namespace vectorlite {

// What a crash-recovery run found and did, for the tests and the log.
struct RecoveryReport {
  std::size_t records_scanned = 0;
  std::size_t transactions_committed = 0;
  std::size_t transactions_rolled_back = 0;
  std::size_t pages_redone = 0;
  std::size_t pages_undone = 0;

  [[nodiscard]] bool did_work() const noexcept { return records_scanned > 0; }
};

class TransactionManager {
 public:
  explicit TransactionManager(Pager& pager);
  ~TransactionManager();

  TransactionManager(const TransactionManager&) = delete;
  TransactionManager& operator=(const TransactionManager&) = delete;
  TransactionManager(TransactionManager&&) = delete;
  TransactionManager& operator=(TransactionManager&&) = delete;

  // Replays whatever the log holds: redo for committed transactions, undo for
  // the rest. Must run before any other subsystem reads the file, and is a
  // no-op when the log is empty. Idempotent, so an interrupted recovery
  // re-runs cleanly from the same log.
  [[nodiscard]] static Result<RecoveryReport> Recover(Pager& pager);

  [[nodiscard]] Status Begin();
  [[nodiscard]] Status Commit();
  [[nodiscard]] Status Rollback();

  [[nodiscard]] bool in_transaction() const noexcept {
    return current_ != kNoTransaction;
  }

  // Runs `body` inside a transaction, committing if it succeeds and rolling
  // back if it fails. When a transaction is already open — the caller wrote
  // BEGIN — the body simply joins it, which is what makes every statement
  // atomic without making every statement its own commit.
  template <typename Body>
  [[nodiscard]] auto RunAtomically(Body&& body) -> decltype(body());

  // Test seam: makes the next Commit stop partway, simulating a crash at a
  // chosen point. Nothing outside the crash-recovery harness sets these.
  enum class CrashPoint : std::uint8_t {
    kNone = 0,
    // After the log is durable but before any data page is written. Recovery
    // must redo.
    kAfterWalSync,
    // After the commit record is buffered but before the log is synced.
    // Recovery must undo.
    kBeforeWalSync,
  };
  void set_crash_point(CrashPoint point) noexcept { crash_point_ = point; }

 private:
  void AttachObservers();
  void DetachObservers();

  // Buffer-pool observers (RFC 0005).
  void OnBeforeModify(PageId page, std::span<const std::byte> before);
  void OnBeforeWrite(PageId page);

  // Appends an after-image for every page this transaction touched. Runs at
  // commit only; before-images are logged as the pages are modified.
  [[nodiscard]] Status LogAfterImages();

  Pager* pager_;
  WalWriter wal_;
  TransactionId current_ = kNoTransaction;
  TransactionId next_transaction_ = 1;

  // Before-images, captured the first time each page is modified in the
  // current transaction. Insert-if-absent is what keeps the image the one from
  // transaction start even if the page is evicted and modified again.
  std::unordered_map<PageId, std::vector<std::byte>> before_images_;
  // Insertion order, so undo can run in reverse.
  std::vector<PageId> touched_order_;

  // Set while the manager is itself writing WAL pages, so its own writes do
  // not recurse back through the observers.
  bool logging_ = false;
  CrashPoint crash_point_ = CrashPoint::kNone;
};

template <typename Body>
auto TransactionManager::RunAtomically(Body&& body) -> decltype(body()) {
  using ReturnType = decltype(body());

  if (in_transaction()) {
    // Already inside an explicit BEGIN: the caller's transaction owns the
    // commit decision, so this is just a call.
    return body();
  }

  if (auto status = Begin(); !status.has_value()) {
    return ReturnType(MakeError(status.error()));
  }
  ReturnType result = body();
  if (!result.has_value()) {
    // The rollback's own failure would mask the original error, which is the
    // more useful one to report.
    static_cast<void>(Rollback());
    return result;
  }
  if (auto status = Commit(); !status.has_value()) {
    return ReturnType(MakeError(status.error()));
  }
  return result;
}

}  // namespace vectorlite
