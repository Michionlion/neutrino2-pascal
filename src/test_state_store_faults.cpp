// Unit tests for StateStore and CacheTotal (src/state_store.h) when files are locked, unreadable, missing or left over.
// g++ -std=c++20 -O2 -Wall -Wextra -Isrc src/test_state_store_faults.cpp -o build/test_state_store_faults
// cl /std:c++20 /O2 /EHsc /W3 /wd4996 /Isrc src\test_state_store_faults.cpp /Fe:build\test_state_store_faults.exe
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "state_store.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>

namespace fs = std::filesystem;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// While a Lock lives, its file can neither be deleted nor renamed, as if another program had it open on Windows.
#ifdef _WIN32
struct Lock {
    HANDLE h;
    explicit Lock(const std::string& path, bool unreadable = false)
        : h(CreateFileA(path.c_str(), GENERIC_READ, unreadable ? 0 : FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr)) {
        check(h != INVALID_HANDLE_VALUE, "locked " + path);
    }
    ~Lock() { CloseHandle(h); }
    Lock(const Lock&) = delete;
};
#else
static std::set<std::string> locked;
// std::filesystem calls these.
extern "C" int remove(const char* path) noexcept {
    if (locked.count(path)) { errno = EBUSY; return -1; }
    return unlink(path) == 0 || ((errno == EISDIR || errno == EPERM) && rmdir(path) == 0) ? 0 : -1;
}
extern "C" int rename(const char* from, const char* to) noexcept {
    if (locked.count(from) || locked.count(to)) { errno = EBUSY; return -1; }
    return renameat(AT_FDCWD, from, AT_FDCWD, to);
}
// The next broken_lists listings of a directory end with an I/O error after list_entries entries.
static int broken_lists = 0, list_entries = 0, list_seen = 0;
extern "C" dirent* readdir(DIR* d) {
    static const auto real = (dirent* (*)(DIR*))dlsym(RTLD_NEXT, "readdir");
    if (broken_lists && list_seen++ == list_entries) { list_seen = 0; --broken_lists; errno = EIO; return nullptr; }
    return real(d);
}
struct Lock {
    std::string path;
    explicit Lock(const std::string& p, bool unreadable = false) : path(p) { locked.insert(p); if (unreadable) chmod(p.c_str(), 0); }
    ~Lock() { locked.erase(path); chmod(path.c_str(), 0600); }
    Lock(const Lock&) = delete;
};
#endif

static constexpr uint64_t KB = 1024, ONE = 12 * KB;      // a state of one token: header, state and a row file, 4 KB each

struct Cache {
    std::vector<std::unique_ptr<StateStore>> stores;
    std::unique_ptr<CacheTotal> total;
    Cache(const std::string& root, int slots, uint64_t limit) {
        std::vector<StateStore*> all;
        for (int i = 0; i < slots; ++i)
            all.push_back(stores.emplace_back(std::make_unique<StateStore>(slots == 1 ? root : CacheTotal::slot_dir(root, i), 77, limit / slots)).get());
        total = std::make_unique<CacheTotal>(root, all, limit);
    }
    // A row file for each token that no saved state has yet. during runs while the last section is written.
    StateStore::EntryPtr put(int slot, const std::vector<uint32_t>& tokens, int age_min = 0, StateStore::EntryPtr replace = {}, const std::function<void()>& during = {}, bool unfinished = false) {
        auto& s = *stores[slot];
        auto secs = s.shared_rows(tokens);
        for (uint32_t i = secs.empty() ? 0 : secs.back().index; i < tokens.size(); ++i) secs.push_back({ StateStore::ROWS, i + 1, 4 * KB });
        secs.push_back({ 1, (uint32_t)tokens.size(), 4 * KB });
        const std::vector<uint8_t> data(4 * KB, (uint8_t)tokens.back());
        auto e = s.save(tokens, secs, [&](size_t i, const StateStore::Put& write) {
            write(data.data(), data.size());
            if (during && i + 1 == secs.size()) during();
        }, replace, unfinished);
        if (e && age_min) {
            std::error_code ec;
            fs::last_write_time(e->path, e->used -= std::chrono::minutes(age_min), ec);
        }
        return e;
    }
    // The state with these tokens, if it is offered for reuse and all of its data can be read.
    StateStore::EntryPtr find(int slot, const std::vector<uint32_t>& tokens) const {
        uint8_t buf[4096];
        for (const auto& e : stores[slot]->entries) if (e->tokens == tokens) {
            for (const auto& s : e->sections) if (!stores[slot]->load(*e, s, buf, sizeof(buf), [](size_t) {})) return nullptr;
            return e;
        }
        return nullptr;
    }
    std::string row(int slot, const StateStore::EntryPtr& e, size_t i = 0) const { return stores[slot]->row_path(e->sections[i].offset); }
};

static uint64_t disk(const std::string& root) {
    uint64_t sum = 0;
    for (const auto& de : fs::recursive_directory_iterator(root)) if (de.is_regular_file()) sum += de.file_size();
    return sum;
}

static int count(const std::string& dir, const std::string& type) {
    int n = 0;
    for (const auto& de : fs::directory_iterator(dir)) n += de.path().string().ends_with(type);
    return n;
}

// States offered for reuse, or -1 if one of them has lost data.
static int whole(const Cache& c, int slot = 0) {
    for (const auto& e : c.stores[slot]->entries) if (!c.find(slot, e->tokens)) return -1;
    return (int)c.stores[slot]->entries.size();
}

static uint64_t size_of(const std::string& path) {
    std::error_code ec;
    const auto n = fs::file_size(path, ec);
    return ec ? 0 : n;
}

int main() {
    std::random_device rd;
    const std::string root = (fs::temp_directory_path() / ("n2_state_faults_" + std::to_string(rd()))).string();
    fs::create_directory(root);

    {   // A state of the store itself cannot be deleted to make room.
        const std::string d = root + "/evict";
        {
            Cache c(d, 1, 3 * ONE);
            const auto a = c.put(0, { 1 }, 30), b = c.put(0, { 2 }, 20), e = c.put(0, { 3 }, 10);
            {
                Lock lock(a->path);
                check(c.put(0, { 4 }) && !fs::exists(b->path) && fs::exists(e->path), "a locked state is passed over for the next oldest");
                check(fs::exists(c.row(0, a)) && disk(d) == 3 * ONE && c.stores[0]->total_bytes() == 3 * ONE, "it keeps its rows and counts");
                check(!c.find(0, { 1 }) && c.stores[0]->shared_rows({ 1 }).empty(), "but is not offered for reuse, so that nobody tries it again and again");
                check(!c.put(0, { 5, 6, 7, 8, 9 }) && c.find(0, { 3 }) && c.find(0, { 4 }), "nothing is deleted for a state that does not fit beside it");
            }
            check(Cache(d, 1, 3 * ONE).find(0, { 1 }) != nullptr, "after a restart it can be used");
            check(c.put(0, { 5 }) && !fs::exists(a->path) && !fs::exists(c.row(0, a)) && c.find(0, { 3 }), "once unlocked it goes first");
        }
    }
    {   // A state that turned out to be damaged or superseded cannot be deleted.
        const std::string d = root + "/remove";
        Cache c(d, 1, 3 * ONE);
        const auto a = c.put(0, { 1 }, 30), b = c.put(0, { 1, 2 });
        {
            Lock lock(b->path);
            c.stores[0]->remove(b);
            c.stores[0]->remove(b);
            check(c.stores[0]->entries.size() == 1 && c.stores[0]->total_bytes() == ONE + 12 * KB && fs::exists(c.row(0, b, 1)), "a failed removal takes the state out of the search only");
        }
        check(c.put(0, { 3 }) && c.put(0, { 4 }) && !fs::exists(b->path) && c.find(0, { 1 }), "it goes before older states, and leaves the rows it shares");
        std::ofstream(b->path) << "x";
        { Lock lock(b->path); c.stores[0]->remove(b); }
        fs::remove(b->path);
        bool saved = false;
        try { saved = c.put(0, { 5 }) && c.put(0, { 6 }); } catch (const std::exception&) {}
        check(saved && c.stores[0]->entries.size() == 3 && disk(d) == 3 * ONE, "a state that is gone already does not come back when its removal fails");
    }
    {   // Neither the final rename nor the cleanup after it works.
        const std::string d = root + "/part";
        Cache c(d, 2, 8 * ONE);
        const auto a = c.put(0, { 1 }, 30);
        {
            std::unique_ptr<Lock> lock;
            const auto failed = c.put(0, { 2 }, 0, a, [&] { lock = std::make_unique<Lock>(a->path + ".part"); });
            check(!failed && fs::exists(a->path + ".part") && c.find(0, { 1 }), "a save that cannot be published leaves the state it was to replace");
            check(c.stores[0]->total_bytes() == disk(d) && disk(d) == ONE + 8 * KB, "its partial file counts");
            bool within = true;
            for (uint32_t i = 10; i < 20; ++i) { c.put(0, { i }); c.put(1, { i }); within &= disk(d) <= 8 * ONE && c.stores[0]->total_bytes() <= 4 * ONE; }
            check(within && c.stores[0]->entries.size() == 3, "and later saves stay within the limit beside it");
        }
        check(c.put(0, { 30 }) && !fs::exists(a->path + ".part") && c.stores[0]->entries.size() == 4, "it is deleted at the next save after that");
    }
    {   // The same in a layout that is no longer used, and rows that outlive their state for a while.
        const std::string d = root + "/leftover", part = d + "/slot-1/0123456789abcdef.n2rows.part";
        std::string first, row;
        { Cache c(d, 2, 40 * ONE); const auto a = c.put(1, { 1 }, 30); first = a->path; row = c.row(1, a); }
        std::ofstream(part) << std::string(ONE, 'x');
        {
            Lock partial(part), rows(row);
            Cache c(d, 1, 3 * ONE);
            check(c.total->old_bytes() == 2 * ONE && fs::exists(first), "a partial file of another layout that cannot be deleted counts");
            for (uint32_t i = 10; i < 14; ++i) c.put(0, { i });
            check(!fs::exists(first) && c.total->old_bytes() == ONE + 4 * KB && disk(d) <= 3 * ONE, "so do rows whose state is gone");
        }
        Cache c(d, 1, 3 * ONE);
        check(!fs::exists(part) && !fs::exists(row) && c.total->old_bytes() == 0, "both are deleted when it is possible");
    }
    for (const bool own : { false, true }) {    // The first version of the cache wrote whole states under this name.
        const std::string d = root + (own ? "/tmp_own" : "/tmp_other"), tmp = d + (own ? "" : "/slot-3") + "/0123456789abcdef.n2state.tmp", what = own ? " in use" : " no longer used";
        fs::create_directories(fs::path(tmp).parent_path());
        std::ofstream(tmp) << std::string(2 * ONE, 'x');
        Cache c(d, 1, 4 * ONE);
        const auto a = c.put(0, { 1 }, 30), b = c.put(0, { 2 }, 20);
        check(fs::exists(tmp) && c.stores[0]->total_bytes() + c.total->old_bytes() == 4 * ONE, "a fresh .tmp file in a directory" + what + " stays while it fits, and counts");
        check(c.put(0, { 3 }) && !fs::exists(tmp) && fs::exists(a->path) && fs::exists(b->path) && disk(d) <= 4 * ONE, "and is the first to go");
    }
#ifndef _WIN32
    if (geteuid() != 0)          // root can read anything
#endif
    for (const bool own : { false, true }) {
        const std::string d = root + (own ? "/unread_own" : "/unread_other"), what = own ? " (same layout)" : " (other layout)";
        const int slots = own ? 2 : 1;
        std::string path, fork, shared, second;
        {
            Cache c(d, 2, 40 * ONE);
            const auto a = c.put(1, { 1, 2 }, 30), b = c.put(1, { 1, 3 }, 40);
            path = a->path; fork = b->path; shared = c.row(1, a); second = c.row(1, a, 1);
        }
        const uint64_t had = disk(d);
        {
            Lock lock(path, true);
            Cache c(d, slots, 40 * ONE);
            check(fs::exists(path) && fs::exists(shared) && fs::exists(second) && fs::exists(fork), "a state that cannot be read at startup stays with its rows" + what);
            check(c.total->old_bytes() + (own ? c.stores[1]->total_bytes() : 0) == had, "and counts" + what);
        }
        {
            auto lock = std::make_unique<Lock>(path, true);
            const uint64_t limit = own ? 2 * (had + 8 * KB) : had + 8 * KB;      // room for one more state if the fork goes
            const int slot = own ? 1 : 0;
            Cache c(d, slots, limit);
            check(c.put(slot, { 7 }, 10) && !fs::exists(fork) && fs::exists(shared) && fs::exists(second), "deleting a fork leaves all rows it may need" + what);
            check(fs::exists(path) && disk(d) <= limit, "within the limit" + what);
            lock.reset();
            check(c.put(slot, { 8 }) && disk(d) <= limit, "when it can be read again, the usual order applies" + what);
            check(own ? !fs::exists(path) && !fs::exists(second) : !fs::exists(path) && c.total->old_bytes() == 0, "and its rows go with it" + what);
        }
    }
    {   // A format that does not exist yet.
        const std::string d = root + "/newer", state = d + "/slot-2/0123456789abcdef.n2state", rows = d + "/slot-2/fedcba9876543210.n2rows";
        fs::create_directories(d + "/slot-2");
        const std::string text = "N2STATE3" + std::string(ONE, 'x');
        std::ofstream(state, std::ios::binary) << text;
        std::ofstream(rows, std::ios::binary) << text;
        std::ofstream(d + "/slot-2/00000000000000aa.n2state", std::ios::binary) << "damaged" << text;
        for (const int slots : { 1, 4, 1 }) {
            Cache c(d, slots, slots * 4 * ONE);
            for (uint32_t i = 0; i < 6; ++i) c.put(slots / 2, { i });
            check(size_of(state) == text.size() && size_of(rows) == text.size() && disk(d) <= slots * 4 * ONE, "a newer format stays and counts, --slots " + std::to_string(slots));
        }
        check(!fs::exists(d + "/slot-2/00000000000000aa.n2state"), "a damaged state beside it does not");
        { Cache c(d, 1, ONE); check(!c.put(0, { 1 }) && fs::exists(state) && fs::exists(rows), "even if nothing else fits"); }
    }
    {   // Row files have vanished, so deleting the states that used them frees less than planned.
        const std::string d = root + "/missing";
        Cache c(d, 1, 6 * ONE);
        const auto a = c.put(0, { 1, 2, 3 }, 60);
        fs::remove(c.row(0, a, 0)); fs::remove(c.row(0, a, 1));
        for (uint32_t i = 10; i < 15; ++i) c.put(0, { i }, 50 - (int)i);
        check(c.put(0, { 50, 51 }) && c.find(0, { 50, 51 }) && !fs::exists(a->path) && c.find(0, { 14 }) && disk(d) <= 6 * ONE, "the first save already finds enough room");
    }

#ifndef _WIN32
    if (geteuid() != 0)
#endif
    for (const bool repair : { true, false }) {     // One state stays unreadable over many restarts.
        const std::string d = root + (repair ? "/years_repaired" : "/years_deleted"), what = repair ? " (repaired)" : " (deleted)";
        std::string path;
        std::vector<std::string> rows;
        {
            Cache c(d, 1, 10 * ONE);
            c.put(0, { 1, 3 }, 90);
            const auto e = c.put(0, { 1, 2 }, 80);
            path = e->path; rows = { c.row(0, e, 0), c.row(0, e, 1) };
        }
        auto lock = std::make_unique<Lock>(path, true);
        bool kept = true, within = true;
        uint32_t id = 10;
        for (int run = 0; run < 6; ++run) {
            // Times are no evidence: the clock may have been wrong, and a backup may have changed them.
            for (const auto& row : rows) fs::last_write_time(row, fs::file_time_type::clock::now() + std::chrono::hours(run % 2 ? 1000 : -1000));
            Cache c(d, 1, 10 * ONE);
            for (int i = 0; i < 6; ++i) within &= c.put(0, { id++ }) != nullptr && disk(d) <= 10 * ONE && whole(c) > 0;
            kept &= fs::exists(path) && fs::exists(rows[0]) && fs::exists(rows[1]);
        }
        check(kept && within, "an unreadable state keeps its rows over many restarts, whatever their times, within the limit" + what);
        Cache c(d, 1, 10 * ONE);
        const int before = whole(c);
        if (!repair) { lock.reset(); fs::remove(path); }
        lock.reset();
        c.put(0, { id++ });
        check(count(d, ".n2rows") <= (int)c.stores[0]->entries.size() + 1 && (!repair || c.find(0, { 1, 2 })), "the next save gets the space back, without a restart" + what);
        for (int i = 0; i < 10; ++i) c.put(0, { id++ });
        check(before < 10 && whole(c) == 10 && count(d, ".n2rows") == 10 && disk(d) == 10 * ONE, "and the whole limit is used again" + what);
    }
#ifndef _WIN32
    for (const bool own : { true, false }) for (const int mode : { 0, 1, 2 }) {    // A directory cannot be listed for a while.
        const bool tight = mode > 0;
        const std::string base = root + "/list", what = std::string(own ? " (in use" : " (other layout") + (mode == 2 ? ", little space, closed at once)" : tight ? ", little space)" : ")");
        int lost = 0, over = 0, forgotten = 0, cases = 0;
        for (int fails = 1; fails <= 4; ++fails) for (int entries = 0; entries <= 10; ++entries) {
            const std::string d = base, sub = own ? d : d + "/slot-1";
            { StateStore s(sub, 77, 40 * ONE); }
            {
                Cache c(d, own ? 1 : 2, 40 * ONE);
                const int slot = own ? 0 : 1;
                c.put(slot, { 1, 2 }, 30); c.put(slot, { 1, 3 }, 20); c.put(slot, { 4 }, 10);
            }
            const uint64_t limit = tight ? 3 * ONE : 40 * ONE;      // one has to go at once
            const auto arm = [&] { list_seen = 0; list_entries = entries; broken_lists = fails; };
            try {       // an error while the files are being added up ends the start or the save, but deletes nothing
                if (own) arm();
                StateStore s(d, 77, limit);
                if (!own) arm();
                CacheTotal total(d, { &s }, limit);
                const auto put = [&](uint32_t id) {
                    const std::vector<uint8_t> data(4 * KB, (uint8_t)id);
                    s.save({ id }, { { StateStore::ROWS, 1, 4 * KB }, { 1, 1, 4 * KB } }, [&](size_t, const StateStore::Put& write) { write(data.data(), data.size()); });
                };
                if (mode < 2) for (uint32_t id = 20; id < 24; ++id) put(id);
                broken_lists = 0;
                if (mode < 2) put(24);
                over += mode < 2 && disk(d) > limit;
                forgotten += !tight && (own ? s.entries.size() != 8 : total.old_states() != 3);
            } catch (const fs::filesystem_error&) {}
            broken_lists = 0;
            Cache c(d, own ? 1 : 2, 40 * ONE);
            const int slot = own ? 0 : 1, n = whole(c, slot);
            lost += n < 0 || (!tight && (!c.find(slot, { 1, 2 }) || !c.find(slot, { 1, 3 }) || !c.find(slot, { 4 })));
            ++cases;
            fs::remove_all(d);
        }
        check(cases == 44 && lost == 0, "no state loses its rows when a directory cannot be listed" + what + ": " + std::to_string(lost));
        if (mode < 2) check(over == 0, "the limit holds again once it can be" + what + ": " + std::to_string(over));
        if (!tight) check(forgotten == 0, "and its states are listed again" + what + ": " + std::to_string(forgotten));
    }
#endif
    {   // A complete reply whose file is held by another program.
        const std::string d = root + "/reply";
        std::string live, other;
        {
            StateStore s(d, 78, 40 * ONE);       // another model
            const std::vector<uint8_t> data(4 * KB, 1);
            other = s.save({ 1 }, { { 1, 1, 4 * KB } }, [&](size_t, const StateStore::Put& write) { write(data.data(), data.size()); }, {}, true)->path;
        }
        const auto offered = [](const Cache& c) { int n = 0; for (const auto& e : c.stores[0]->entries) n += e->unfinished(); return n; };
        for (const bool save : { true, false }) {
            const std::string what = save ? " (next save)" : " (shutdown)";
            Cache c(d, 1, 40 * ONE);
            c.put(0, { 1 });
            if (save) live = c.put(0, { 9 }, 0, {}, {}, true)->path;
            const auto reply = c.put(0, { 1, 2, 3 }, 0, {}, {}, true);
            const std::string shared = c.row(0, reply, 0), last = c.row(0, reply, 2);
            {
                Lock lock(reply->path);
                c.stores[0]->retire(reply);
                for (uint32_t i = 20; i < 23; ++i) c.put(0, { i });
                c.stores[0]->retry();
                check(fs::exists(reply->path) && fs::exists(last) && offered(c) == 1 && c.stores[0]->total_bytes() == disk(d), "a complete reply that cannot be deleted counts and is not offered again" + what);
            }
            if (save) c.put(0, { 30 }); else c.stores[0]->retry();
            check(!fs::exists(reply->path) && !fs::exists(last), "it goes as soon as possible, although there is space" + what);
            check(fs::exists(shared) && c.find(0, { 1 }) && fs::exists(live) && fs::exists(other), "without the rows it shares or replies that are not complete" + what);
            const Cache next(d, 1, 40 * ONE);
            check(offered(next) == 1 && next.find(0, { 9 }) && !next.find(0, { 1, 2, 3 }), "after a restart only the unfinished one is offered" + what);
        }
    }
    {   // One that is not complete, but was to make room.
        const std::string d = root + "/reply_evicted";
        Cache c(d, 1, 3 * ONE);
        const auto reply = c.put(0, { 1 }, 30, {}, {}, true);
        c.put(0, { 2 }, 20); c.put(0, { 3 }, 10);
        { Lock lock(reply->path); c.put(0, { 4 }); }
        c.stores[0]->retry();
        check(fs::exists(reply->path) && Cache(d, 1, 3 * ONE).find(0, { 1 }), "an unfinished reply that could not be evicted stays until space is needed");
        const auto done = c.put(0, { 5 }, 0, {}, {}, true);
        c.stores[0]->retire(done);
        check(done->path.ends_with(".n2state") && !done->unfinished() && c.find(0, { 5 }), "a complete reply that can be renamed stays available as a prefix");
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
