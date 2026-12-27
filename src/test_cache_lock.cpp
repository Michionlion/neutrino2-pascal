// Tests for CacheLock (src/cache_lock.h). CPU only, in a private temporary directory.
// g++ -std=c++20 -O2 -Wall -Wextra -Isrc src/test_cache_lock.cpp -o build/test_cache_lock
// cl /std:c++20 /O2 /EHsc /W4 /Isrc src\test_cache_lock.cpp /Fe:build\test_cache_lock.exe
#include "cache_lock.h"
#include "state_store.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <csignal>
#include <sys/syscall.h>
#include <sys/wait.h>
// Stands in for filesystems without locks: fails with each of these errors in turn, then locks as usual.
static std::vector<int> flock_errors;
extern "C" int flock(int fd, int how) noexcept {
    if (flock_errors.empty()) return (int)syscall(SYS_flock, fd, how);
    errno = flock_errors.front();
    flock_errors.erase(flock_errors.begin());
    return -1;
}
#endif

namespace fs = std::filesystem;
static int failures = 0;
static void check(bool ok, const char* what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fflush(stdout);
    if (!ok) ++failures;
}
static bool refused(const std::string& dir) {
    try { CacheLock lock(dir); }
    catch (const std::runtime_error& e) { return strstr(e.what(), "used by another server") != nullptr; }
    return false;
}
static bool wait_for(const std::string& file) {
    for (int i = 0; i < 1000 && !fs::exists(file); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return fs::exists(file);
}
static std::string read(const std::string& file) {
    std::ifstream f(file, std::ios::binary);
    return { std::istreambuf_iterator<char>(f), {} };
}

// Another process that holds the lock until it is killed.
struct Holder {
#ifdef _WIN32
    PROCESS_INFORMATION p = {};
    Holder(const std::string& dir, const std::string& ready) {
        char exe[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        std::string line = '"' + std::string(exe) + "\" --hold \"" + dir + "\" \"" + ready + '"';
        STARTUPINFOA si = {};
        si.cb = sizeof(si);
        CreateProcessA(exe, line.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &p);
    }
    void kill() { TerminateProcess(p.hProcess, 9); WaitForSingleObject(p.hProcess, INFINITE); CloseHandle(p.hThread); CloseHandle(p.hProcess); }
#else
    pid_t pid;
    Holder(const std::string& dir, const std::string& ready) : pid(fork()) {
        if (!pid) { execl("/proc/self/exe", "test_cache_lock", "--hold", dir.c_str(), ready.c_str(), (char*)nullptr); _exit(1); }
    }
    void kill() { ::kill(pid, SIGKILL); waitpid(pid, nullptr, 0); }
#endif
};

int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "--hold")) {
        CacheLock lock(argv[2]);
        std::ofstream(argv[3]) << "x";
        std::this_thread::sleep_for(std::chrono::seconds(60));       // killed long before
        return 1;
    }
    const std::string root = (fs::temp_directory_path() / ("n2_lock_test_" + std::to_string(std::random_device{}()))).string();
    if (!fs::create_directory(root)) return 1;
    const std::string d = root + "/new/cache", ready = root + "/ready";
    {
        CacheLock lock(d);
        check(fs::is_directory(d), "a missing directory is created");
#ifndef _WIN32
        check((fs::status(d).permissions() & fs::perms::mask) == fs::perms::owner_all, "and private");
        check(fs::is_empty(d), "no file is added to it");
#endif
        check(refused(d) && refused(d + "/../cache"), "a second lock fails at once, also by another path");
        std::error_code ec;
        fs::create_directory_symlink(d, root + "/link", ec);
        if (!ec) check(refused(root + "/link"), "and through a link");
        CacheLock other(root + "/other"), inside(d + "/slot-0");
        check(true, "other directories are free");
        StateStore s(d, 1, 1 << 20);
        const auto fill = [](size_t, const StateStore::Put& put) { put("abcd", 4); };
        const auto a = s.save({ 1 }, { { StateStore::ROWS, 1, 4 }, { 1, 1, 4 } }, fill);
        const auto b = a ? s.save({ 1 }, { { 1, 1, 4 } }, fill, a) : nullptr;
        check(b && s.entries.size() == 1, "the owner can create, replace and delete files");
    }
    { CacheLock lock(d); StateStore s(d, 1, 1 << 20); check(s.entries.size() == 1, "after a normal end the next server finds the files"); }

    {
        Holder h(d, ready);
        const bool held = wait_for(ready) && refused(d);
        h.kill();
        check(held, "another process holds it");
        bool free = false;       // Windows may take a moment
        for (int i = 0; i < 100 && !(free = !refused(d)); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(free, "a killed process leaves no stale lock");
    }

    const std::string file = d + "/" + CacheLock::FILE_NAME;
    fs::remove(file);
    std::ofstream(file) << "mine";
    { CacheLock lock(d); check(read(file) == "mine" && refused(d), "a file with the lock's name is not changed, and readable while locked"); }
    check(read(file) == "mine", "nor afterwards");

    std::ofstream(root + "/file") << "mine";
    bool passed = true, reported = false;
    try { CacheLock lock(root + "/file"); } catch (...) { passed = false; }
    try { StateStore s(root + "/file", 1, 0); } catch (const std::runtime_error&) { reported = true; }
    check(passed && reported && read(root + "/file") == "mine", "a path that is no directory is left to StateStore's message");

#ifdef _WIN32
    {
        fs::remove(file);
        fs::create_directory(file);
        bool goes_on = true;
        try { CacheLock lock(d); } catch (...) { goes_on = false; }
        check(goes_on && fs::is_directory(file), "a lock file that cannot be opened only gives a warning");
    }
#else
    {
        auto lock = std::make_unique<CacheLock>(d);
        const pid_t pid = fork();
        if (!pid) { execlp("sleep", "sleep", "60", (char*)nullptr); _exit(1); }
        for (int i = 0; i < 500 && read("/proc/" + std::to_string(pid) + "/comm") != "sleep\n"; ++i) usleep(10000);
        lock.reset();
        check(!refused(d), "a program started by the server does not keep the lock");
        kill(pid, SIGKILL); waitpid(pid, nullptr, 0);
    }
    for (const int error : { EOPNOTSUPP, EBADF, ENOLCK, EACCES, EINVAL }) {       // EBADF: NFS, for a directory
        flock_errors = { error };
        bool goes_on = true;
        try { CacheLock lock(d); } catch (...) { goes_on = false; }
        check(goes_on && flock_errors.empty() && !refused(d), "a filesystem without locks only gives a warning");
    }
    flock_errors = { EINTR, EINTR };
    { CacheLock lock(d); check(refused(d), "an interrupted call is repeated"); }
    if (geteuid() != 0) {
        chmod(d.c_str(), 0500);
        { CacheLock lock(d); check(refused(d), "a read-only directory can be locked"); }
        bool reported = false;
        try { CacheLock lock(d); StateStore s(d, 1, 0); } catch (const std::runtime_error& e) { reported = strstr(e.what(), "not writable") != nullptr; }
        check(reported, "and StateStore still says that it is not writable");
        chmod(d.c_str(), 0300);
        bool goes_on = true;
        try { CacheLock lock(d); } catch (...) { goes_on = false; }
        chmod(d.c_str(), 0700);
        check(goes_on, "a directory that cannot be locked only gives a warning");
    }
#endif
    fs::remove_all(root);
    printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
