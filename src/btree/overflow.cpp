#include "btree/overflow.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/encoding.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/pager.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

// A chain page always carries data, so a chain holding `total` bytes cannot be
// longer than this. Walking is bounded by it rather than by a page-visited set:
// a corrupt `next` pointer that forms a cycle then costs a bounded number of
// fetches instead of looping forever, and costs no allocation on the good path.
std::size_t MaxChainPages(std::uint32_t total) {
  return (static_cast<std::size_t>(total) + kOverflowPageCapacity - 1) /
         kOverflowPageCapacity;
}

std::unexpected<Error> Corrupt(PageId id, const std::string& what) {
  return MakeError(ErrorCode::kCorruptPage,
                   "overflow page " + std::to_string(id.value) + ": " + what);
}

}  // namespace

Result<PageId> WriteOverflowChain(Pager& pager,
                                  std::span<const std::byte> data) {
  if (data.empty()) {
    return kInvalidPageId;
  }

  // Built tail first, so each page knows its successor's id at the moment it is
  // written and no page is ever revisited to patch a pointer.
  const std::size_t chunks =
      MaxChainPages(static_cast<std::uint32_t>(data.size()));
  PageId next = kInvalidPageId;
  for (std::size_t i = chunks; i > 0; --i) {
    const std::size_t offset = (i - 1) * kOverflowPageCapacity;
    const std::size_t length =
        std::min(kOverflowPageCapacity, data.size() - offset);

    auto guard = pager.AllocatePage(PageType::kOverflow);
    if (!guard.has_value()) {
      // Return the pages written so far rather than stranding them; the caller
      // sees only the allocation failure.
      (void)FreeOverflowChain(pager, next);
      return MakeError(guard.error());
    }

    const PayloadSpan payload = MutablePayload(guard->mutable_data());
    StoreU32LE(payload, kOverflowNextOffset, next.value);
    StoreU32LE(payload, kOverflowUsedOffset,
               static_cast<std::uint32_t>(length));
    std::memcpy(payload.data() + kOverflowDataOffset, data.data() + offset,
                length);
    next = guard->page_id();
  }
  return next;
}

Status ReadOverflowChain(Pager& pager, PageId head, std::uint32_t total_length,
                         std::vector<std::byte>& out) {
  out.assign(total_length, std::byte{});

  const std::size_t limit = MaxChainPages(total_length);
  std::size_t filled = 0;
  std::size_t visited = 0;
  PageId id = head;

  while (id.IsValid()) {
    if (++visited > limit) {
      return MakeError(ErrorCode::kCorruptPage,
                       "overflow chain from page " +
                           std::to_string(head.value) + " is longer than the " +
                           std::to_string(total_length) +
                           " bytes it claims to hold");
    }

    auto guard = pager.Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const ConstPayloadSpan payload = Payload(guard->data());
    if (DecodeHeader(guard->data()).page_type != PageType::kOverflow) {
      return Corrupt(id, "is in an overflow chain but is not an overflow page");
    }

    const std::uint32_t used = LoadU32LE(payload, kOverflowUsedOffset);
    if (used == 0 || used > kOverflowPageCapacity ||
        filled + used > total_length) {
      return Corrupt(
          id, "holds an impossible byte count of " + std::to_string(used));
    }
    std::memcpy(out.data() + filled, payload.data() + kOverflowDataOffset,
                used);
    filled += used;
    id = PageId{LoadU32LE(payload, kOverflowNextOffset)};
  }

  if (filled != total_length) {
    return MakeError(ErrorCode::kCorruptPage,
                     "overflow chain from page " + std::to_string(head.value) +
                         " yields " + std::to_string(filled) +
                         " bytes but the entry claims " +
                         std::to_string(total_length));
  }
  return Ok();
}

Status FreeOverflowChain(Pager& pager, PageId head) {
  PageId id = head;
  // Nothing here knows the chain's declared length, so the bound is the whole
  // file: a chain cannot be longer than the database has pages.
  const std::size_t limit = pager.page_count();
  for (std::size_t visited = 0; id.IsValid(); ++visited) {
    if (visited > limit) {
      return MakeError(ErrorCode::kCorruptPage, "overflow chain from page " +
                                                    std::to_string(head.value) +
                                                    " contains a cycle");
    }

    PageId next{};
    {
      auto guard = pager.Fetch(id);
      if (!guard.has_value()) {
        return MakeError(guard.error());
      }
      next = PageId{LoadU32LE(Payload(guard->data()), kOverflowNextOffset)};
    }
    // The guard is out of scope, so the page is unpinned and can be freed.
    if (const Status status = pager.FreePage(id); !status.has_value()) {
      return status;
    }
    id = next;
  }
  return Ok();
}

Result<std::uint32_t> MeasureOverflowChain(Pager& pager, PageId head) {
  std::uint64_t total = 0;
  std::size_t visited = 0;
  const std::size_t limit = pager.page_count();
  PageId id = head;

  while (id.IsValid()) {
    if (++visited > limit) {
      return MakeError(ErrorCode::kCorruptPage, "overflow chain from page " +
                                                    std::to_string(head.value) +
                                                    " contains a cycle");
    }
    auto guard = pager.Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    if (DecodeHeader(guard->data()).page_type != PageType::kOverflow) {
      return Corrupt(id, "is in an overflow chain but is not an overflow page");
    }
    const ConstPayloadSpan payload = Payload(guard->data());
    const std::uint32_t used = LoadU32LE(payload, kOverflowUsedOffset);
    if (used == 0 || used > kOverflowPageCapacity) {
      return Corrupt(
          id, "holds an impossible byte count of " + std::to_string(used));
    }
    total += used;
    id = PageId{LoadU32LE(payload, kOverflowNextOffset)};
  }
  return static_cast<std::uint32_t>(total);
}

}  // namespace vectorlite
