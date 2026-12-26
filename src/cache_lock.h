// cache_lock.h - Keeps a second server off a --cache-dir that is in use.
//
// StateStore deletes partial files and unreferenced rows when it opens a directory, so take this before the first one and
// release it after the last. The system releases it when the process ends in any way, so nothing goes stale after a crash.
// Linux locks the directory itself. Windows cannot, and locks a byte past the end of an empty file in it, which stays.
#pragma once
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

class CacheLock {
public:
    static constexpr const char* FILE_NAME = ".neutrino2.lock";      // Windows only

    // Creates the directory if needed. Throws if another server has it. Never waits, writes to a file or deletes one.
    explicit CacheLock(const std::string& dir) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const bool existed = fs::exists(dir, ec);
        if (!existed) fs::create_directories(dir, ec);
        if (!fs::is_directory(dir, ec)) return;       // StateStore says what is wrong with it
#ifdef _WIN32
        // No FILE_SHARE_DELETE: replacing the file would let a second server in.
        h_ = CreateFileW((fs::path(dir) / FILE_NAME).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        OVERLAPPED at = {};
        at.OffsetHigh = 0x40000000;
        if (h_ != INVALID_HANDLE_VALUE && LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &at)) return;
        const DWORD error = GetLastError();
        const bool in_use = h_ != INVALID_HANDLE_VALUE && (error == ERROR_LOCK_VIOLATION || error == ERROR_IO_PENDING);
#else
        if (!existed) ::chmod(dir.c_str(), 0700);
        fd_ = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);       // a browser we start must not keep the lock
        int rc = -1;
        if (fd_ >= 0) do rc = ::flock(fd_, LOCK_EX | LOCK_NB); while (rc && errno == EINTR);
        if (!rc) return;
        const int error = errno;
        const bool in_use = fd_ >= 0 && error == EWOULDBLOCK;
#endif
        release();
        if (in_use) throw std::runtime_error("cache directory " + dir + " is being used by another server, which may still be shutting down. Give each server its own --cache-dir");
        // Some network and foreign filesystems have no such locks, or report a conflict in another way. One server works there as before.
        fprintf(stderr, "[cache] cannot lock %s: %s. A second server using it might not be noticed\n", dir.c_str(),
                std::system_category().message((int)error).c_str());
    }
    ~CacheLock() { release(); }
    CacheLock(const CacheLock&) = delete;
    CacheLock& operator=(const CacheLock&) = delete;

private:
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
    void release() { if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_); h_ = INVALID_HANDLE_VALUE; }
#else
    int fd_ = -1;
    void release() { if (fd_ >= 0) ::close(fd_); fd_ = -1; }
#endif
};
