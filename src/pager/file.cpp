#include "pager/file.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <utility>

#include "common/result.hpp"

#include <sys/stat.h>

namespace vectorlite {
namespace {

constexpr ::mode_t kDefaultFileMode = 0644;

std::string Describe(const std::filesystem::path& path, std::string_view what,
                     int err) {
  return std::string(what) + " '" + path.string() +
         "': " + std::strerror(err);  // NOLINT(concurrency-mt-unsafe)
}

int OpenFlagsFor(FileMode mode) {
  switch (mode) {
    case FileMode::kOpenExisting:
      return O_RDWR;
    case FileMode::kCreateNew:
      return O_RDWR | O_CREAT | O_EXCL;
    case FileMode::kOpenOrCreate:
      return O_RDWR | O_CREAT;
  }
  return O_RDWR;
}

}  // namespace

File::File(int fd, std::filesystem::path path)
    : fd_(fd), path_(std::move(path)) {}

File::~File() {
  if (fd_ >= 0) {
    // Retrying on EINTR is wrong here: POSIX leaves the descriptor state
    // unspecified after an interrupted close, so the fd may already be gone.
    ::close(fd_);
    fd_ = kClosedFd;
  }
}

File::File(File&& other) noexcept
    : fd_(std::exchange(other.fd_, kClosedFd)), path_(std::move(other.path_)) {}

File& File::operator=(File&& other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = std::exchange(other.fd_, kClosedFd);
    path_ = std::move(other.path_);
  }
  return *this;
}

Result<File> File::Open(const std::filesystem::path& path, FileMode mode) {
  int fd = kClosedFd;
  do {
    fd = ::open(path.c_str(), OpenFlagsFor(mode), kDefaultFileMode);
  } while (fd < 0 && errno == EINTR);

  if (fd < 0) {
    return MakeError(ErrorCode::kIoError, Describe(path, "cannot open", errno));
  }
  return File(fd, path);
}

Status File::ReadAt(std::uint64_t offset, std::span<std::byte> out) const {
  if (!is_open()) {
    return MakeError(ErrorCode::kIoError, "read on closed file");
  }

  std::size_t done = 0;
  while (done < out.size()) {
    const ::ssize_t n = ::pread(fd_, out.data() + done, out.size() - done,
                                static_cast<::off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return MakeError(ErrorCode::kIoError,
                       Describe(path_, "read failed on", errno));
    }
    if (n == 0) {
      // EOF before the caller's buffer was filled. For a page-addressed file
      // this is a truncated/corrupt database, not a partial success.
      return MakeError(ErrorCode::kIoError,
                       "short read on '" + path_.string() + "': wanted " +
                           std::to_string(out.size()) + " bytes at offset " +
                           std::to_string(offset) + ", got " +
                           std::to_string(done));
    }
    done += static_cast<std::size_t>(n);
  }
  return Ok();
}

Status File::WriteAt(std::uint64_t offset, std::span<const std::byte> data) {
  if (!is_open()) {
    return MakeError(ErrorCode::kIoError, "write on closed file");
  }

  std::size_t done = 0;
  while (done < data.size()) {
    const ::ssize_t n = ::pwrite(fd_, data.data() + done, data.size() - done,
                                 static_cast<::off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const ErrorCode code = (errno == ENOSPC || errno == EDQUOT)
                                 ? ErrorCode::kNoSpaceLeft
                                 : ErrorCode::kIoError;
      return MakeError(code, Describe(path_, "write failed on", errno));
    }
    done += static_cast<std::size_t>(n);
  }
  return Ok();
}

Status File::Sync() {
  if (!is_open()) {
    return MakeError(ErrorCode::kIoError, "sync on closed file");
  }
  int rc = 0;
  do {
    rc = ::fsync(fd_);
  } while (rc != 0 && errno == EINTR);

  if (rc != 0) {
    return MakeError(ErrorCode::kIoError,
                     Describe(path_, "fsync failed on", errno));
  }
  return Ok();
}

Result<std::uint64_t> File::Size() const {
  if (!is_open()) {
    return MakeError(ErrorCode::kIoError, "stat on closed file");
  }
  struct ::stat st = {};
  if (::fstat(fd_, &st) != 0) {
    return MakeError(ErrorCode::kIoError,
                     Describe(path_, "fstat failed on", errno));
  }
  return static_cast<std::uint64_t>(st.st_size);
}

Status File::Truncate(std::uint64_t size) {
  if (!is_open()) {
    return MakeError(ErrorCode::kIoError, "truncate on closed file");
  }
  int rc = 0;
  do {
    rc = ::ftruncate(fd_, static_cast<::off_t>(size));
  } while (rc != 0 && errno == EINTR);

  if (rc != 0) {
    return MakeError(ErrorCode::kIoError,
                     Describe(path_, "truncate failed on", errno));
  }
  return Ok();
}

Status File::Close() {
  if (!is_open()) {
    return Ok();
  }
  const int fd = std::exchange(fd_, kClosedFd);
  if (::close(fd) != 0) {
    return MakeError(ErrorCode::kIoError,
                     Describe(path_, "close failed on", errno));
  }
  return Ok();
}

}  // namespace vectorlite
