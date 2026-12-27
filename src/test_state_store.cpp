// Unit tests for StateStore (src/state_store.h).
// g++ -std=c++20 -O2 -Wall -Wextra -Isrc src/test_state_store.cpp -o build/test_state_store
// cl /std:c++20 /O2 /EHsc /W3 /wd4996 /Isrc src\test_state_store.cpp /Fe:build\test_state_store.exe
// File modes and the write error of a full disk (RLIMIT_FSIZE) are only checked on POSIX systems.
#include "state_store.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <csignal>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

static std::vector<uint8_t> make_data(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint64_t s = seed ? seed : 1;
    for (size_t i = 0; i < n; ++i) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; v[i] = (uint8_t)(s >> 56); }
    return v;
}

static void flip_byte(const std::string& path, uint64_t off) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg((std::streamoff)off);
    char c = 0; f.read(&c, 1); c ^= 0x55;
    f.seekp((std::streamoff)off); f.write(&c, 1);
}

static std::string make_tmp_dir() {
    std::random_device rd;
    for (;;) {
        const fs::path p = fs::temp_directory_path() / ("n2_state_test_" + std::to_string(rd()));
        if (fs::create_directory(p)) return p.string();
    }
}

static void check_mode([[maybe_unused]] const std::string& path, [[maybe_unused]] unsigned mode, [[maybe_unused]] const std::string& what) {
#ifndef _WIN32
    struct stat st{};
    check(::stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == mode, what);
#endif
}

static void set_mtime_offset(const std::string& path, std::chrono::seconds delta) {
    std::error_code ec;
    fs::last_write_time(path, fs::file_time_type::clock::now() + delta, ec);
}

// Replaces the only entry of a store by a longer one, but fails after a new block of rows has been published:
// with an exception, or because the process is killed.
static void failing_replacement(StateStore& s, bool kill) {
    const auto v = make_data(512, 9);
    const auto prev = s.entries.front();
    auto secs = s.shared_rows({ 7, 8 });
    secs.push_back({ StateStore::ROWS, 2, v.size() });
    secs.push_back({ 1, 2, v.size() });
    s.save({ 7, 8 }, secs, [&](size_t i, const StateStore::Put& put) {
        if (i == 2) {
            if (!kill) throw std::runtime_error("GPU error");
#ifdef _WIN32
            TerminateProcess(GetCurrentProcess(), 9);
#else
            raise(SIGKILL);
#endif
        }
        put(v.data(), v.size());
    }, prev, true);
}

// The same in another process. Windows has no fork(), so the test starts itself again with --crash.
static bool killed_replacement([[maybe_unused]] StateStore& s, [[maybe_unused]] const std::string& dir) {
#ifdef _WIN32
    char exe[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (!n || n == MAX_PATH) return false;
    const std::string quoted_exe = '"' + std::string(exe) + '"', quoted_dir = '"' + dir + '"';
    return _spawnl(_P_WAIT, exe, quoted_exe.c_str(), "--crash", quoted_dir.c_str(), nullptr) == 9;
#else
    const pid_t pid = fork();
    if (!pid) { failing_replacement(s, true); _exit(1); }
    int status = 0;
    return pid > 0 && waitpid(pid, &status, 0) == pid && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL;
#endif
}

int main(int argc, char** argv) {
    const uint64_t FP = 0x123456789ABCDEF0ULL;
    if (argc == 3 && std::string(argv[1]) == "--crash") {
        StateStore s(argv[2], FP, 1u << 20);
        if (!s.entries.empty()) failing_replacement(s, true);
        return 1;     // it should have been killed
    }
    const std::string root = make_tmp_dir();
    const auto cleanup = [&]() { std::error_code ec; fs::remove_all(root, ec); };

    {   // Two pictures in different requests have the same IDs but different full fingerprints.
        const std::string d = root + "/labels";
        const std::vector<uint32_t> ids = { 11, 12, 0x99202423, 0x99202424, 13 };
        std::vector<StateStore::Section> a = {{ StateStore::LABEL, 2, 0, 0, 0x1920242300000001ULL }};
        auto b = a;
        b.front().hash++;
        StateStore store(d, FP, 1 << 20);
        auto e = store.save(ids, { {StateStore::ROWS, 5, 5}, a.front() }, [](size_t i, const StateStore::Put& put) {
            check(i == 0, "labels have no payload");
            put("12345", 5);
        });
        check(e && e->prefix().common({ids, b}) == 2, "stop before a picture whose IDs alias another image");
        StateStore reopened(d, FP, 1 << 20);
        auto shared = [&](const std::vector<StateStore::Section>& labels) {
            auto rows = reopened.shared_rows(ids, labels);
            return rows.empty() ? 0u : rows.back().index;
        };
        check(shared(a) == 5 && shared(b) == 2 && shared({}) == 2, "persisted rows require matching fingerprints");
    }

    // 1. Round trip with odd section sizes and varied put() splits, plus reopen.
    {
        const std::string d = root + "/rt";
        StateStore store(d, FP, 64ULL << 20);
        const std::vector<size_t> sizes = { 0, 1, 31, 33, 5000001 };
        std::vector<std::vector<uint8_t>> payloads;
        std::vector<StateStore::Section> secs;
        for (size_t i = 0; i < sizes.size(); ++i) {
            payloads.push_back(make_data(sizes[i], (uint32_t)(i + 10)));
            secs.push_back({ (uint32_t)(i & 1), (uint32_t)i, sizes[i] });
        }
        const std::vector<uint32_t> tokens = { 1, 2, 3, 42, 199999 };
        auto e = store.save(tokens, secs, [&](size_t i, const StateStore::Put& put) {
            const auto& v = payloads[i];
            const size_t step = (i == 0) ? 1 : (i == 2 ? 7 : (i == 3 ? 13 : 65537));
            for (size_t pos = 0; pos < v.size(); pos += step) put(v.data() + pos, std::min(step, v.size() - pos));
        });
        check(e != nullptr, "round trip save succeeded");
        check(store.entries.size() == 1 && store.entries[0] == e, "saved entry placed first");

        // File mode 0600 and directory mode 0700.
        check_mode(d, 0700, "directory mode is 0700");
        check_mode(e->path, 0600, "state file mode is 0600");

        // Section offsets aligned to 4096.
        bool aligned = true;
        for (const auto& s : e->sections) if (s.offset & 4095ULL) aligned = false;
        check(aligned, "all section offsets are 4096-byte aligned");

        // Hash independence from split size.
        StateStore::Hash h1, h2;
        h1.update(payloads[4].data(), payloads[4].size());
        for (size_t pos = 0; pos < payloads[4].size(); pos += 17)
            h2.update(payloads[4].data() + pos, std::min<size_t>(17, payloads[4].size() - pos));
        check(h1.finish() == h2.finish() && h1.finish() == e->sections[4].hash, "hash independent of put() splits");

        // Reopen and verify tokens, sections, and data.
        StateStore reopened(d, FP, 64ULL << 20);
        check(reopened.entries.size() == 1, "reopen finds saved entry");
        const auto& re = reopened.entries[0];
        check(re->tokens == tokens, "reopen preserves tokens");
        check(re->sections.size() == sizes.size(), "reopen preserves section count");
        check(re->find(1, 3) != nullptr && re->find(9, 9) == nullptr, "Entry::find works");

        std::vector<uint8_t> buf(4096);
        bool all_match = true;
        for (size_t i = 0; i < sizes.size(); ++i) {
            std::vector<uint8_t> out;
            bool ok = reopened.load(*re, re->sections[i], buf.data(), buf.size(), [&](size_t n) { out.insert(out.end(), buf.data(), buf.data() + n); });
            if (!ok || out != payloads[i]) all_match = false;
        }
        check(all_match, "reopen load() matches all section payloads");

        // Flip a byte in section 4 -> load() returns false.
        flip_byte(re->path, re->sections[4].offset + 1234);
        std::vector<uint8_t> buf2(65536);
        check(!reopened.load(*re, re->sections[4], buf2.data(), buf2.size(), [](size_t) {}), "flipped section byte fails load()");
    }

    // 2. Corrupt header, truncated file, and absurd counts are dropped without huge allocation.
    {
        const std::string d = root + "/corrupt";
        fs::create_directories(d);
        StateStore s0(d, FP, 16ULL << 20);
        auto e = s0.save({ 10, 20 }, { { 0, 0, 100 } }, [&](size_t, const StateStore::Put& put) {
            auto v = make_data(100, 1); put(v.data(), v.size());
        });
        const std::string p_hdr = e->path;
        flip_byte(p_hdr, 8);   // flip byte in header fingerprint

        // Truncated file.
        const std::string p_trunc = d + "/0000000000000001.n2state";
        {
            std::ofstream f(p_trunc, std::ios::binary);
            f.write("N2STATE1\0\0\0\0", 12);
        }

        // Absurd counts in header.
        const std::string p_absurd = d + "/0000000000000002.n2state";
        {
            uint8_t h[40] = {};
            memcpy(h, "N2STATE1", 8);
            uint64_t fsz = 40;
            uint32_t huge = 0xFFFFFFFFu;
            memcpy(h + 16, &fsz, 8);
            memcpy(h + 24, &huge, 4);
            memcpy(h + 28, &huge, 4);
            std::ofstream f(p_absurd, std::ios::binary);
            f.write((const char*)h, sizeof(h));
        }

        StateStore s1(d, FP, 16ULL << 20);
        check(s1.entries.empty(), "corrupt/truncated/absurd files rejected");
        check(!fs::exists(p_hdr) && !fs::exists(p_trunc) && !fs::exists(p_absurd), "invalid files deleted on open");
    }

    // 3. Stale .tmp deleted, fresh .tmp kept.
    {
        const std::string d = root + "/tmp";
        fs::create_directories(d);
        const std::string old_tmp = d + "/aaaaaaaaaaaaaaaa.n2state.tmp";
        const std::string new_tmp = d + "/bbbbbbbbbbbbbbbb.n2state.tmp";
        { std::ofstream(old_tmp) << "old"; std::ofstream(new_tmp) << "new"; }
        set_mtime_offset(old_tmp, std::chrono::hours(-2));
        StateStore s(d, FP, 1ULL << 20);
        check(!fs::exists(old_tmp), "stale .tmp deleted");
        check(fs::exists(new_tmp), "fresh .tmp kept");
    }

    // 4. LRU eviction order including touch(), oversize refusal without evicting, other fingerprint hidden but counted.
    {
        const std::string d = root + "/lru";
        const uint64_t sec_sz = 4096;
        // Each saved file with 1 section of 4096 bytes takes 4096 (aligned header) + 4096 = 8192 bytes.
        const uint64_t one = 8192;
        StateStore other_fp(d, FP + 1, 100 * one);
        auto e_other = other_fp.save({ 1 }, { { 0, 0, sec_sz } }, [&](size_t, const StateStore::Put& put) {
            auto v = make_data(sec_sz, 99); put(v.data(), v.size());
        });
        set_mtime_offset(e_other->path, std::chrono::seconds(-30));

        StateStore s(d, FP, 3 * one);
        check(s.entries.empty(), "other fingerprint hidden from entries");
        check(s.total_bytes() == one, "other fingerprint counted in total_bytes()");

        auto save_one = [&](uint32_t seed) {
            return s.save({ seed }, { { 0, 0, sec_sz } }, [&](size_t, const StateStore::Put& put) {
                auto v = make_data(sec_sz, seed); put(v.data(), v.size());
            });
        };
        auto e1 = save_one(1); set_mtime_offset(e1->path, std::chrono::seconds(-20)); e1->used = fs::last_write_time(e1->path);
        auto e2 = save_one(2); set_mtime_offset(e2->path, std::chrono::seconds(-10)); e2->used = fs::last_write_time(e2->path);
        check(s.total_bytes() == 3 * one, "total_bytes() equals 3 entries");

        // Oversize save refused without evicting anything.
        auto too_big = s.save({ 9 }, { { 0, 0, 4 * one } }, [&](size_t, const StateStore::Put& put) {
            auto v = make_data(4 * one, 9); put(v.data(), v.size());
        });
        check(too_big == nullptr && s.total_bytes() == 3 * one, "oversize state refused without evicting");

        // Save e3: evicts oldest, which is e_other (-30s).
        auto e3 = save_one(3);
        check(e3 != nullptr && !fs::exists(e_other->path), "oldest (other fingerprint) evicted first");
        check(fs::exists(e1->path) && fs::exists(e2->path), "newer entries kept");

        // Touch e1 so e2 becomes oldest; saving e4 must evict e2.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        s.touch(e1);
        check(s.entries[0] == e1, "touch() moves entry to front");
        auto e4 = save_one(4);
        check(e4 != nullptr && !fs::exists(e2->path) && fs::exists(e1->path), "touch() updates LRU eviction order");

        // A favoured entry stays although it is the oldest, until it is too old.
        s.favoured = [](const StateStore::Entry& e) { return e.tokens[0] == 3; };
        e1->used -= std::chrono::hours(1);
        e3->used -= std::chrono::hours(71);
        auto e5 = save_one(5);
        check(e5 != nullptr && fs::exists(e3->path) && !fs::exists(e1->path), "a favoured entry outlives newer ones");
        e3->used -= std::chrono::hours(3);
        auto e6 = save_one(6);
        check(e6 != nullptr && !fs::exists(e3->path) && fs::exists(e4->path), "but not for ever");

        // The entry in use stays although all others are favoured, and a state that does not fit next to it is refused.
        s.favoured = [&](const StateStore::Entry& e) { return e.tokens[0] != 4; };
        s.in_use = e4;
        auto e7 = save_one(7);
        check(e7 != nullptr && fs::exists(e4->path) && s.total_bytes() == 3 * one, "the entry in use is not evicted");
        auto big = s.save({ 8 }, { { 0, 0, 2 * one } }, [&](size_t, const StateStore::Put& put) {
            auto v = make_data(2 * one, 8); put(v.data(), v.size());
        });
        check(big == nullptr && s.total_bytes() == 3 * one, "a state that needs its room is refused without evicting");
        s.in_use = nullptr;
        auto e8 = save_one(8);
        check(e8 != nullptr && !fs::exists(e4->path), "afterwards it can go");
    }

    // 5. File removed behind our back.
    {
        const std::string d = root + "/vanish";
        StateStore s(d, FP, 1ULL << 20);
        auto e = s.save({ 5 }, { { 0, 0, 64 } }, [&](size_t, const StateStore::Put& put) {
            auto v = make_data(64, 5); put(v.data(), v.size());
        });
        fs::remove(e->path);
        uint8_t buf[64];
        check(!s.load(*e, e->sections[0], buf, sizeof(buf), [](size_t) {}), "load() returns false on vanished file");
        s.touch(e);
        s.remove(e);
        check(s.entries.empty(), "touch()/remove() survive vanished file");
    }

    // 6. fill() throws -> leaves no temporary file.
    {
        const std::string d = root + "/throw";
        StateStore s(d, FP, 1ULL << 20);
        bool caught = false;
        try {
            s.save({ 1 }, { { 0, 0, 128 } }, [&](size_t, const StateStore::Put&) { throw std::runtime_error("boom"); });
        } catch (const std::runtime_error&) { caught = true; }
        bool clean = true;
        for (const auto& de : fs::directory_iterator(d)) { (void)de; clean = false; }
        check(caught && clean, "throwing fill() rethrows and leaves no temporary file");
    }

    // Realistic row blocks, small enough to exercise eviction with a 32 KiB cache.
    {
        const std::string d = root + "/rows";
        constexpr uint32_t R = StateStore::ROWS;
        const auto block = make_data(8192, 8), state = make_data(4096, 9);
        StateStore s(d, FP, 32768);
        auto put = [&](size_t i, const StateStore::Put& write) {
            const auto& data = i ? state : block;
            write(data.data(), data.size());
        };
        auto first = s.save({ 1, 2, 3, 4 }, { { R, 4, block.size() }, { 1, 4, state.size() } }, put);
        const std::string path = s.row_path(first->sections[0].offset);
        check_mode(path, 0600, "row file mode is 0600");
        check(fs::exists(path) && s.total_bytes() == 16384, "row files are counted");
        const std::vector<uint32_t> fork = { 1, 2, 5 };
        auto secs = s.shared_rows(fork);
        check(secs.size() == 1 && secs[0].index == 2 && secs[0].offset == first->sections[0].offset,
              "a fork shares exactly the common prefix inside a block");
        secs.push_back({ R, 3, block.size() });
        secs.push_back({ 1, 3, state.size() });
        size_t written = 0;
        auto second = s.save(fork, secs, [&](size_t i, const StateStore::Put& write) {
            ++written; put(i == 1 ? 0 : 1, write);
        });
        check(second && written == 2 && s.total_bytes() == 32768, "shared rows neither copied nor charged twice");
        StateStore reopened(d, FP, 32768);
        auto pinned = reopened.entries[0];
        if (pinned->tokens != fork) pinned = reopened.entries[1];
        reopened.in_use = pinned;
        pinned->used -= std::chrono::hours(2);
        auto big = reopened.save({ 9 }, { { 1, 1, 8192 } }, put);
        check(!big && reopened.entries.size() == 2 && fs::exists(path), "eviction counts shared rows still needed by in_use");
        auto third = reopened.save({ 9 }, { { 1, 1, state.size() } }, [&](size_t, const auto& write) { put(1, write); });
        uint8_t buf[53]; std::vector<uint8_t> out;
        check(third && !fs::exists(first->path) && reopened.load(*pinned, pinned->sections[0], buf, sizeof(buf),
              [&](size_t n) { out.insert(out.end(), buf, buf + n); }) && out == block, "evicting the original leaves its rows readable by the fork");
        reopened.in_use.reset();
        reopened.remove(pinned);
        check(!fs::exists(path) && reopened.total_bytes() == third->bytes, "the last reference releases both row files");
    }

    // Only one state fits. The incoming state must hold the rows while eviction removes their only owner.
    {
        const std::string d = root + "/transfer";
        const auto v = make_data(512, 3);
        auto put = [&](size_t, const StateStore::Put& write) { write(v.data(), v.size()); };
        StateStore s(d, FP, 5632);
        auto first = s.save({ 1 }, { { StateStore::ROWS, 1, 512 }, { 1, 1, 512 } }, put);
        auto secs = s.shared_rows({ 1, 2 });
        secs.push_back({ StateStore::ROWS, 2, 512 });
        secs.push_back({ 1, 2, 512 });
        auto next = s.save({ 1, 2 }, secs, put);
        uint8_t buf[512];
        check(next && !fs::exists(first->path) && s.total_bytes() == 5632 &&
              s.load(*next, next->sections[0], buf, sizeof(buf), [](size_t) {}), "a save pins incoming rows before eviction");
        StateStore other(d, FP + 1, 5632);
        check(other.shared_rows({ 1, 2 }).empty() && other.total_bytes() == 5632 && other.save({ 1 }, { { 1, 1, 512 } }, put) &&
              other.total_bytes() == 4608, "rows of another model are hidden, counted and evicted with their state");
    }

    // The first eviction can happen immediately on open, before any new request.
    {
        const std::string d = root + "/shrink";
        StateStore s(d, FP, 8192);
        auto put = [](size_t, const StateStore::Put&) {};
        auto system = s.save({ 1 }, { { 3, 0, 0 } }, put);
        auto chat = s.save({ 2 }, { { 0, 0, 0 } }, put);
        set_mtime_offset(system->path, -std::chrono::hours(1));
        StateStore reduced(d, FP, 4096, [](const auto& e) { return e.find(3, 0) != nullptr; });
        check(reduced.total_bytes() == 4096 && fs::exists(system->path) && !fs::exists(chat->path),
              "shrinking the cache at startup still favours system prompts");
    }

    // A save can fail with an exception, or die after publishing some rows. Neither loses the previous checkpoint.
    {
        const std::string d = root + "/crash";
        const auto v = make_data(512, 9);
        const auto write = [&](size_t, const StateStore::Put& put) { put(v.data(), v.size()); };
        StateStore s(d, FP, 1u << 20);
        auto prev = s.save({ 7 }, { { StateStore::ROWS, 1, v.size() }, { 1, 1, v.size() } }, write, {}, true);
        const auto before = s.total_bytes();
        auto secs = s.shared_rows({ 7, 8 });
        secs.push_back({ StateStore::ROWS, 2, v.size() });
        secs.push_back({ 1, 2, v.size() });
        bool caught = false;
        try { failing_replacement(s, false); } catch (const std::runtime_error&) { caught = true; }
        check(caught && s.total_bytes() == before && s.entries.size() == 1 && fs::exists(prev->path), "a failed replacement rolls back new rows");
        const bool killed = killed_replacement(s, d);
        const auto files = std::distance(fs::directory_iterator(d), {});
        StateStore again(d, FP, 1u << 20);
        check(killed && files > 2 && again.entries.size() == 1 &&
              again.entries[0]->tokens == prev->tokens && again.total_bytes() == before && std::distance(fs::directory_iterator(d), {}) == 2,
              "a killed process leaves the old state, no abandoned rows or partial files after open");
        auto now = again.save({ 7, 8 }, secs, write, again.entries.front(), true);
        check(now && fs::path(now->path) == fs::path(prev->path) && again.entries.size() == 1 && now->unfinished(), "atomic replacement leaves only one unfinished reply");
        check(again.consume(now) && !again.consume(now) && !StateStore(d, FP, 1u << 20).entries.front()->unfinished(),
              "claiming a reply is permanent before replay starts");
        const std::string path = again.row_path(now->sections[1].offset);
        flip_byte(path, 8);
        uint8_t buf[19];
        check(!again.load(*now, now->sections[1], buf, sizeof(buf), [](size_t) {}) && again.shared_rows(now->tokens).size() == 1,
              "a damaged block fails its checksum and is never shared again");
        fs::remove(again.row_path(now->sections[0].offset));
        check(again.shared_rows(now->tokens).empty() && !again.load(*now, now->sections[0], buf, sizeof(buf), [](size_t) {}),
              "a missing block cuts off sharing and fails to load");
    }

    // An old-format file, even with our fingerprint, is only an eviction candidate.
    {
        const std::string d = root + "/legacy";
        fs::create_directories(d);
        const auto path = d + "/1234567890abcdef.n2state";
        uint64_t hdr[5] = { 0, FP, sizeof(hdr), 0, 0 };
        memcpy(hdr, "N2STATE1", 8);
        StateStore::Hash h; h.update(hdr, 32); hdr[4] = h.finish();
        std::ofstream(path, std::ios::binary).write((const char*)hdr, sizeof(hdr));
        StateStore s(d, FP, sizeof(hdr));
        check(s.entries.empty() && s.total_bytes() == sizeof(hdr), "legacy states count but never match");
        check(s.save({}, {}, [](size_t, const auto&) {}) && !fs::exists(path), "legacy states age out");
    }

#ifndef _WIN32
    // 7. Write error mid-save (RLIMIT_FSIZE) returns nullptr and leaves no files behind.
    {
        const std::string d = root + "/fsize";
        StateStore s(d, FP, 16ULL << 20);
        auto old_sig = signal(SIGXFSZ, SIG_IGN);
        struct rlimit old_lim{};
        getrlimit(RLIMIT_FSIZE, &old_lim);
        struct rlimit new_lim{ 4096, old_lim.rlim_max };
        setrlimit(RLIMIT_FSIZE, &new_lim);
        auto e = s.save({ 1 }, { { 0, 0, 65536 } }, [&](size_t, const StateStore::Put& put) {
            const auto v = make_data(32768, 7); put(v.data(), v.size()); put(v.data(), v.size());
        });
        setrlimit(RLIMIT_FSIZE, &old_lim);
        signal(SIGXFSZ, old_sig);
        bool clean = true;
        for (const auto& de : fs::directory_iterator(d)) { (void)de; clean = false; }
        check(e == nullptr && clean, "RLIMIT_FSIZE write failure returns nullptr and cleans up");
    }
#endif

    // 8. Hash speed benchmark (informational only).
    {
        const size_t sz = 32ULL << 20;
        std::vector<uint8_t> data = make_data(sz, 42);
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        for (int r = 0; r < 8; ++r) {
            StateStore::Hash h;
            h.update(data.data(), data.size());
            acc ^= h.finish();
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gbps = (8.0 * (double)sz) / (sec * 1e9);
        printf("hash speed: %.2f GB/s (sink=%016llx)\n", gbps, (unsigned long long)acc);
    }

    cleanup();
    printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
