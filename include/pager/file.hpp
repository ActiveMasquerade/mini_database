// include/pager/file.hpp
//
// RAII handle for the database file.
//
// This deliberately lives under pager/ rather than a platform/ or util/ shim:
// SPEC 4.1 makes the pager the only module permitted to touch the filesystem,
// and CI's definition-of-done job greps every core module (including
// src/pager) for `#include "platform/`. Keeping the abstraction inside the
// module that owns the rule means there is no shim for another layer to reach
// around the pager with.
//
// Every operation reports failure through Status/Result<T> (SPEC 17); no
// errno checking leaks to callers and nothing throws.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

#include "common/result.hpp"

namespace vectorlite {

enum class FileMode : std::uint8_t {
  // Fails with kIoError if the path does not exist.
  kOpenExisting,
  // Fails with kIoError if the path already exists.
  kCreateNew,
  // Creates on demand, otherwise opens in place.
  kOpenOrCreate,
};

class File {
 public:
  File() = default;
  ~File();

  File(const File&) = delete;
  File& operator=(const File&) = delete;
  File(File&& other) noexcept;
  File& operator=(File&& other) noexcept;

  [[nodiscard]] static Result<File> Open(const std::filesystem::path& path,
                                         FileMode mode);

  // Fills `out` completely from `offset`. A short read means the file is
  // smaller than the caller believes, which for a page-addressed file is
  // corruption, not a partial success — hence Status rather than a byte count.
  [[nodiscard]] Status ReadAt(std::uint64_t offset,
                              std::span<std::byte> out) const;

  // Writes all of `data` at `offset`, extending the file if needed. Durability
  // is not implied; call Sync().
  [[nodiscard]] Status WriteAt(std::uint64_t offset,
                               std::span<const std::byte> data);

  // Flushes this file's data to stable storage (fsync).
  [[nodiscard]] Status Sync();

  [[nodiscard]] Result<std::uint64_t> Size() const;

  [[nodiscard]] Status Truncate(std::uint64_t size);

  // Idempotent; also run by the destructor, which cannot report failure. Call
  // this explicitly when a close error must be observed.
  [[nodiscard]] Status Close();

  [[nodiscard]] bool is_open() const noexcept { return fd_ >= 0; }
  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  File(int fd, std::filesystem::path path);

  static constexpr int kClosedFd = -1;

  int fd_ = kClosedFd;
  std::filesystem::path path_;
};

}  // namespace vectorlite
