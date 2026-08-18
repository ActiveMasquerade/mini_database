#include "transaction/transaction_manager.hpp"

#include <algorithm>
#include <cstdlib>
#include <unordered_set>
#include <utility>

#include "storage/page.hpp"

namespace vectorlite {
namespace {

// Writes a logged image straight onto a page. Used by redo and undo, which run
// with the observers detached so this does not log itself.
[[nodiscard]] Status ApplyImage(Pager& pager, PageId id,
                                std::span<const std::byte> image) {
  if (image.size() != kPageSize) {
    return MakeError(ErrorCode::kWalCorruption,
                     "WAL page image for page " + std::to_string(id.value) +
                         " is " + std::to_string(image.size()) +
                         " bytes, not a page");
  }
  // Deliberately not Pager::Fetch. A page being recovered may never have
  // reached the disk at all — a page allocated by the interrupted transaction
  // sits past the end of the file, and reading it back yields zeros that fail
  // verification. Since the image replaces every byte of the page, its previous
  // contents are irrelevant, so a resident page is taken from the pool and a
  // non-resident one is claimed without a read.
  BufferPool& pool = pager.buffer_pool();
  auto guard =
      pool.IsResident(id) ? pool.Fetch(id) : pool.FetchNew(id, PageType::kFree);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  const PageSpan page = guard->mutable_data();
  std::copy(image.begin(), image.end(), page.begin());
  return Ok();
}

}  // namespace

TransactionManager::TransactionManager(Pager& pager)
    : pager_(&pager), wal_(pager) {
  AttachObservers();
}

TransactionManager::~TransactionManager() {
  // A transaction still open at destruction never committed, so its changes
  // must not survive. Best-effort: the destructor cannot report a failure, and
  // whatever remains in the log is undone by recovery on the next open.
  if (in_transaction()) {
    static_cast<void>(Rollback());
  }
  DetachObservers();
}

void TransactionManager::AttachObservers() {
  pager_->buffer_pool().set_modify_observer(
      [this](PageId page, std::span<const std::byte> before) {
        OnBeforeModify(page, before);
      });
  pager_->buffer_pool().set_write_observer(
      [this](PageId page) { OnBeforeWrite(page); });
}

void TransactionManager::DetachObservers() {
  pager_->buffer_pool().ClearObservers();
}

void TransactionManager::OnBeforeModify(PageId page,
                                        std::span<const std::byte> before) {
  if (!in_transaction() || logging_) {
    return;
  }
  // Insert-if-absent: a page evicted and modified again in the same
  // transaction must keep the image from transaction start, not the one that
  // already contains this transaction's changes.
  if (before_images_.contains(page)) {
    return;
  }
  before_images_.emplace(page,
                         std::vector<std::byte>(before.begin(), before.end()));
  touched_order_.push_back(page);

  // The undo record is appended here, at modification time, rather than at
  // commit. Appending only buffers bytes in memory — it touches no pages and
  // so cannot recurse — and it means that by the time this page could possibly
  // be written to disk, the record needed to reverse it already exists and the
  // next log sync will make it durable (RFC 0005).
  logging_ = true;
  static_cast<void>(wal_.Append(WalRecordType::kBeforeImage, current_, page,
                                before_images_.at(page)));
  logging_ = false;
}

void TransactionManager::OnBeforeWrite(PageId page) {
  if (!in_transaction() || logging_) {
    return;
  }
  if (!before_images_.contains(page)) {
    return;  // not this transaction's page; nothing to protect
  }
  // Write-ahead: this page is about to reach disk carrying uncommitted
  // changes, so the log — which already holds its before-image — must be
  // durable first.
  logging_ = true;
  static_cast<void>(wal_.Sync());
  logging_ = false;
}

Status TransactionManager::Begin() {
  if (in_transaction()) {
    return MakeError(ErrorCode::kTransactionConflict,
                     "a transaction is already open");
  }
  before_images_.clear();
  touched_order_.clear();
  current_ = next_transaction_++;

  logging_ = true;
  auto lsn = wal_.Append(WalRecordType::kBegin, current_, kInvalidPageId, {});
  logging_ = false;
  if (!lsn.has_value()) {
    current_ = kNoTransaction;
    return MakeError(lsn.error());
  }
  return Ok();
}

Status TransactionManager::LogAfterImages() {
  logging_ = true;
  // Read at commit, so one record per page carries everything the transaction
  // did to it. Only committed transactions are ever redone, so there is no
  // reason to log these any earlier.
  for (const PageId page : touched_order_) {
    auto guard = pager_->Fetch(page);
    if (!guard.has_value()) {
      logging_ = false;
      return MakeError(guard.error());
    }
    const ConstPageSpan after = guard->data();
    const std::vector<std::byte> payload(after.begin(), after.end());
    guard->Unpin();

    auto lsn = wal_.Append(WalRecordType::kAfterImage, current_, page, payload);
    if (!lsn.has_value()) {
      logging_ = false;
      return MakeError(lsn.error());
    }
  }
  logging_ = false;
  return Ok();
}

Status TransactionManager::Commit() {
  if (!in_transaction()) {
    return MakeError(ErrorCode::kInvalidArgument, "no transaction is open");
  }

  if (const Status status = LogAfterImages(); !status.has_value()) {
    return status;
  }

  logging_ = true;
  auto commit_lsn =
      wal_.Append(WalRecordType::kCommit, current_, kInvalidPageId, {});
  logging_ = false;
  if (!commit_lsn.has_value()) {
    return MakeError(commit_lsn.error());
  }

  if (crash_point_ == CrashPoint::kBeforeWalSync) {
    // The commit record exists only in memory. A crash here must leave the
    // transaction uncommitted, so recovery undoes it.
    std::_Exit(0);
  }

  logging_ = true;
  const Status wal_status = wal_.Sync();
  logging_ = false;
  if (!wal_status.has_value()) {
    return wal_status;
  }

  if (crash_point_ == CrashPoint::kAfterWalSync) {
    // The log is durable but the data pages are not. Recovery must redo.
    std::_Exit(0);
  }

  // Only now may the data pages go to disk (SPEC 11).
  if (const Status status = pager_->Flush(); !status.has_value()) {
    return status;
  }

  current_ = kNoTransaction;
  before_images_.clear();
  touched_order_.clear();

  // The data is durable, so the log describing how to reach it is no longer
  // needed. Releasing it here is the checkpoint.
  logging_ = true;
  const Status release = wal_.Release();
  logging_ = false;
  return release;
}

Status TransactionManager::Rollback() {
  if (!in_transaction()) {
    return MakeError(ErrorCode::kInvalidArgument, "no transaction is open");
  }

  // Undo runs newest-first so a page touched more than once ends at the image
  // from transaction start. With insert-if-absent capture there is only one
  // image per page, but the ordering costs nothing and survives that changing.
  DetachObservers();
  Status result = Ok();
  for (auto it = touched_order_.rbegin(); it != touched_order_.rend(); ++it) {
    const auto image = before_images_.find(*it);
    if (image == before_images_.end()) {
      continue;
    }
    if (const Status status = ApplyImage(*pager_, *it, image->second);
        !status.has_value()) {
      result = status;
      break;
    }
  }
  AttachObservers();

  current_ = kNoTransaction;
  before_images_.clear();
  touched_order_.clear();

  logging_ = true;
  const Status release = wal_.Release();
  logging_ = false;
  return result.has_value() ? release : result;
}

// --- Recovery ----------------------------------------------------------------

Result<RecoveryReport> TransactionManager::Recover(Pager& pager) {
  RecoveryReport report;
  const PageId head = pager.wal_head();
  if (!head.IsValid()) {
    return report;
  }

  auto records = ReadWalChain(pager, head);
  if (!records.has_value()) {
    return MakeError(records.error());
  }
  report.records_scanned = records->size();

  // A transaction is committed only if its Commit record survived intact. The
  // reader already stopped at the first damaged record, so anything after a
  // torn write is invisible here.
  std::unordered_set<TransactionId> committed;
  for (const WalRecord& record : *records) {
    if (record.type == WalRecordType::kCommit) {
      committed.insert(record.transaction);
    }
  }

  // Applying images must not itself generate log records.
  pager.buffer_pool().ClearObservers();

  // Redo first, then undo. A page can appear in both sets — one transaction
  // committed it, a later one modified it and did not — and the uncommitted
  // change is the one that has to lose.
  for (const WalRecord& record : *records) {
    if (record.type != WalRecordType::kAfterImage ||
        !committed.contains(record.transaction)) {
      continue;
    }
    if (const Status status = ApplyImage(pager, record.page, record.image());
        !status.has_value()) {
      return MakeError(status.error());
    }
    ++report.pages_redone;
  }

  for (auto it = records->rbegin(); it != records->rend(); ++it) {
    if (it->type != WalRecordType::kBeforeImage ||
        committed.contains(it->transaction)) {
      continue;
    }
    if (const Status status = ApplyImage(pager, it->page, it->image());
        !status.has_value()) {
      return MakeError(status.error());
    }
    ++report.pages_undone;
  }

  std::unordered_set<TransactionId> seen;
  for (const WalRecord& record : *records) {
    if (record.type != WalRecordType::kBegin ||
        !seen.insert(record.transaction).second) {
      continue;
    }
    if (committed.contains(record.transaction)) {
      ++report.transactions_committed;
    } else {
      ++report.transactions_rolled_back;
    }
  }

  // The recovered pages have to be durable before the log that describes them
  // is discarded, or a crash during recovery would lose both.
  if (const Status status = pager.Flush(); !status.has_value()) {
    return MakeError(status.error());
  }
  if (const Status status = pager.SetWalHead(kInvalidPageId);
      !status.has_value()) {
    return MakeError(status.error());
  }
  if (const Status status = ReleaseWalChain(pager, head); !status.has_value()) {
    return MakeError(status.error());
  }
  if (const Status status = pager.Flush(); !status.has_value()) {
    return MakeError(status.error());
  }
  return report;
}

}  // namespace vectorlite
