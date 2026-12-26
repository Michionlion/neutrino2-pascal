// state_store.h - On-disk cache for large engine states (tokens + opaque binary sections).
//
// "N2STATE2"(8) | fingerprint(8) | file_size(8) | n_tok(4) | n_sec(4) | tokens | section table | hdr_hash(8) | 4K-aligned data
// A ROWS section lives in a separate immutable file. Its offset is the file id, its index the end of the part we use.
// Publish the state last, by rename. A crash can leave unreferenced rows, never a half-written state.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

struct StateStore {
    static constexpr uint32_t ROWS = ~0u, LABEL = ~1u;
    struct Section { uint32_t kind = 0, index = 0; uint64_t bytes = 0, offset = 0, hash = 0; };
    // A token can stand for an external input. LABEL sections carry its full
    // fingerprint at the first affected position, in order, in the checked header.
    struct Prefix {
        const std::vector<uint32_t>& tokens;
        const std::vector<Section>& sections;
        size_t common(Prefix other) const {
            const size_t n = std::mismatch(tokens.begin(), tokens.end(), other.tokens.begin(), other.tokens.end()).first - tokens.begin();
            auto a = sections.begin(), b = other.sections.begin();
            for (;;) {
                while (a != sections.end() && a->kind != LABEL) ++a;
                while (b != other.sections.end() && b->kind != LABEL) ++b;
                const size_t i = a == sections.end() ? n : a->index, j = b == other.sections.end() ? n : b->index;
                if (i >= n || j >= n || i != j || a->hash != b->hash) return std::min({n, i, j});
                ++a; ++b;
            }
        }
    };
    struct Entry {
        std::string path;
        uint64_t bytes = 0;                       // size of the state file alone
        std::vector<uint32_t> tokens;
        std::vector<Section> sections;
        Prefix prefix() const { return { tokens, sections }; }
        std::filesystem::file_time_type used;     // file mtime = last use
        std::optional<uint64_t> reply_key;        // in-memory scheduling hint only, never part of the header
        const Section* find(uint32_t kind, uint32_t index) const {
            for (const auto& s : sections) if (s.kind == kind && s.index == index) return &s;
            return nullptr;
        }
        bool unfinished() const { return path.ends_with(".reply.n2state"); }
    };
    using EntryPtr = std::shared_ptr<Entry>;
    using Put = std::function<void(const void* data, size_t n)>;

    std::vector<EntryPtr> entries;                // valid entries with our fingerprint, most recently used first
    std::function<bool(const Entry&)> favoured;   // these stay as if they had been used FAVOUR later than they were
    static constexpr auto FAVOUR = std::chrono::hours(72);
    EntryPtr in_use;                              // about to be loaded: never deleted to make room
    std::function<uint64_t(uint64_t)> reserve;    // set by CacheTotal: asks for so many bytes in all, returns how many we may have

    StateStore(const std::string& dir, uint64_t fingerprint, uint64_t max_bytes,
               std::function<bool(const Entry&)> prefer = {})
        : favoured(std::move(prefer)), dir_(dir), fp_(fingerprint), max_bytes_(max_bytes) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const bool existed = fs::exists(dir_, ec);
        if (!existed && !fs::create_directories(dir_, ec) && ec)
            throw std::runtime_error("cannot create cache directory " + dir_ + ": " + ec.message());
        if (!fs::is_directory(dir_, ec))
            throw std::runtime_error("cache path is not a directory: " + dir_);
#ifndef _WIN32
        if (!existed) ::chmod(dir_.c_str(), 0700);
#endif
        // Probe writability with a temp file rather than access() so ACLs/readonly mounts are caught too.
        const std::string probe = dir_ + "/.probe_" + hex(random_id()) + ".tmp";
        if (File f; !f.open_write(probe)) throw std::runtime_error("cache directory is not writable: " + dir_);
        fs::remove(probe, ec);

        scan();
        make_room(0, nullptr);
    }

    // What another layout left in an existing directory. Nothing is created, only invalid and abandoned files are deleted.
    StateStore(const std::string& dir, const StateStore& like) : favoured(like.favoured), dir_(dir), fp_(like.fp_), max_bytes_(0) {
        std::error_code ec;
        std::filesystem::directory_iterator(dir_, ec);
        if (ec) fprintf(stderr, "[cache] cannot read %s, so its files do not count: %s\n", dir_.c_str(), ec.message().c_str());
        else scan();
    }

private:
    void scan() {
        namespace fs = std::filesystem;
        std::error_code ec;
        const auto stale = fs::file_time_type::clock::now() - std::chrono::hours(1);
        std::vector<std::string> rows;
        for (const auto& de : fs::directory_iterator(dir_, ec)) {
            if (de.is_symlink(ec) || !de.is_regular_file(ec)) continue;
            const std::string type = type_of(de.path());
            if (type.empty()) continue;
            const std::string full = de.path().string();
            if (type == ".n2state.part" || type == ".reply.n2state.part" || type == ".n2rows.part") {
                fs::remove(full, ec);             // interrupted before rename
                continue;
            }
            if (type == ".n2state.tmp") {
                const auto mt = de.last_write_time(ec);
                if (!ec && mt < stale) fs::remove(full, ec);
                continue;
            }
            if (type == ".n2rows") { rows.push_back(de.path().filename().string()); continue; }
            if (type != ".n2state" && type != ".reply.n2state") continue;
            const uint64_t fsz = de.file_size(ec);
            if (ec) continue;
            const auto mt = de.last_write_time(ec);
            if (ec) continue;
            EntryPtr e = std::make_shared<Entry>();
            e->path = full; e->bytes = fsz; e->used = mt;
            uint64_t fp = 0; bool old = false;
            if (!read_header(*e, fp, old)) {
                fprintf(stderr, "[cache] removed invalid state file %s\n", full.c_str());
                fs::remove(full, ec);
                continue;
            }
            if (old) e->sections.clear();         // N2STATE1 had all its data in the file
            for (const auto& s : e->sections) if (s.kind == ROWS) ++refs_[s.offset];
            if (!old && fp == fp_) entries.push_back(std::move(e));
            else { std::vector<uint32_t>().swap(e->tokens); others_.push_back(std::move(e)); }
        }
        for (const auto& name : rows) {
            unsigned long long id = 0;
            if (sscanf(name.c_str(), "%16llx", &id) == 1 && !refs_.count(id))
                fs::remove(dir_ + "/" + name, ec);
        }
        std::sort(entries.begin(), entries.end(), [](const EntryPtr& a, const EntryPtr& b) { return a->used > b->used; });
    }

public:
    std::string row_path(uint64_t id) const { return dir_ + "/" + hex(id) + ".n2rows"; }

    // Even a fork in the middle of a block can share its beginning.
    std::vector<Section> shared_rows(const std::vector<uint32_t>& tokens, const std::vector<Section>& labels = {}) const {
        std::vector<Section> out;
        size_t best = 0;
        for (const auto& e : entries) {
            const size_t n = e->prefix().common({tokens, labels});
            if (n <= best) continue;
            std::error_code ec;
            std::vector<Section> rows;
            for (auto s : e->sections) if (s.kind == ROWS) {
                if (std::filesystem::file_size(row_path(s.offset), ec) != s.bytes || ec) break;
                s.index = (uint32_t)std::min<size_t>(s.index, n);
                rows.push_back(s);
                if (s.index == n) break;
            }
            if (!rows.empty() && rows.back().index > best) { best = rows.back().index; out = std::move(rows); }
            if (best == tokens.size()) break;
        }
        return out;
    }

    // Pass the sections from shared_rows() through unchanged. fill() is called only for new sections.
    EntryPtr save(const std::vector<uint32_t>& tokens, std::vector<Section> sections,
                  const std::function<void(size_t i, const Put& put)>& fill, EntryPtr replace = {}, bool unfinished = false) {
        namespace fs = std::filesystem;
        if (replace && (replace == in_use || replace->unfinished() != unfinished)) return nullptr;
        const uint64_t hdr_size = 40ULL + 4ULL * tokens.size() + 32ULL * sections.size();
        uint64_t size = hdr_size, added = 0;
        for (auto& s : sections) {
            if (s.kind == LABEL && (s.bytes || s.index >= tokens.size())) return nullptr;
            if (s.kind == ROWS) {
                if (s.offset) continue;
                if (s.bytes > UINT64_MAX - added) return nullptr;
                added += s.bytes;
            } else {
                s.offset = align4k(size);
                if (s.offset < size || s.bytes > UINT64_MAX - s.offset) return nullptr;
                size = s.offset + s.bytes;
            }
        }
        if (size > UINT64_MAX - added) return nullptr;

        // Pin shared rows before eviction. On any failure (including an exception from the GPU) undo the new references.
        for (const auto& s : sections) if (s.kind == ROWS && s.offset) ++refs_[s.offset];
        struct Guard {
            StateStore& store; std::vector<Section>& sections;
            ~Guard() { store.release(sections); }
        } guard{ *this, sections };
        if (!make_room(size + added, replace)) {
            uint64_t whole = size;
            for (const auto& s : sections) if (s.kind == ROWS) whole += s.bytes;
            // Long chats fail again at every save, so say it once per slot.
            if (!std::exchange(told_, true))
                fprintf(stderr, "[cache] no room to save %zu tokens (%.0f MiB, the limit is %.0f MiB per slot). "
                                "Raise --cache-size to keep such chats over a restart\n", tokens.size(), whole / 1048576.0, max_bytes_ / 1048576.0);
            return nullptr;
        }
        std::error_code ec;
        const std::string path = replace ? replace->path : dir_ + "/" + hex(random_id()) + (unfinished ? ".reply.n2state" : ".n2state");
        if (!replace && fs::exists(path, ec)) return nullptr;
        auto fail = [&](const char* why) -> EntryPtr {
            fprintf(stderr, "[cache] write failed for %s: %s\n", path.c_str(), why);
            return nullptr;
        };
        File f;
        if (!f.create(path) || !f.write_zeros(hdr_size)) return fail("header reserve");
        uint64_t cur = hdr_size;
        for (size_t i = 0; i < sections.size(); ++i) {
            auto& s = sections[i];
            File row;
            uint64_t id = 0;
            if (s.kind == ROWS) {
                if (s.offset) continue;
                id = random_id();
                if (refs_.count(id) || fs::exists(row_path(id), ec) || !row.create(row_path(id))) return fail("create rows");
            } else {
                if (!f.write_zeros(s.offset - cur)) return fail("padding");
                cur = s.offset + s.bytes;
                if (s.kind == LABEL) continue;  // no payload, keep the fingerprint
            }
            Hash h;
            uint64_t written = 0;
            bool io_ok = true;
            fill(i, [&](const void* data, size_t n) {
                if (!n || !io_ok) return;
                if (n > s.bytes - written) throw std::logic_error("too many bytes in state section");
                h.update(data, n);
                io_ok = (id ? row : f).write_all(data, n);
                written += n;
            });
            if (!io_ok) return fail("section data");
            if (written != s.bytes) throw std::logic_error("incomplete state section " + std::to_string(i));
            s.hash = h.finish();
            if (id) {
                if (!row.commit(row_path(id))) return fail("commit rows");
                ++refs_[id];
                s.offset = id;
            }
        }
        const auto hdr = build_header(fp_, size, tokens, sections);
        EntryPtr e = std::make_shared<Entry>();
        e->path = path; e->bytes = size; e->tokens = tokens;
        if (!f.seek(0) || !f.write_all(hdr.data(), hdr.size()) || !f.commit(path)) return fail("header commit");
        e->sections.swap(sections);
        if (replace) forget(replace);
        e->used = fs::last_write_time(path, ec);
        if (ec) e->used = fs::file_time_type::clock::now();
        entries.insert(entries.begin(), e);
        return e;
    }

    bool load(const Entry& e, const Section& s, uint8_t* buf, size_t buf_bytes, const std::function<void(size_t n)>& got) {
        const bool row = s.kind == ROWS;
        if (!buf || !buf_bytes || (!row && (s.offset > e.bytes || s.bytes > e.bytes - s.offset))) return false;
        File f;
        if (!f.open_read(row ? row_path(s.offset) : e.path) || (!row && !f.seek(s.offset))) return false;
        Hash h;
        uint64_t rem = s.bytes;
        while (rem > 0) {
            const size_t want = (size_t)std::min<uint64_t>(rem, buf_bytes);
            if (!f.read_exact(buf, want)) return false;
            h.update(buf, want);
            got(want);
            rem -= want;
        }
        if (h.finish() == s.hash) return true;
        if (row) {     // no future state should inherit this block
            f.close();
            std::error_code ec; std::filesystem::remove(row_path(s.offset), ec);
        }
        return false;
    }

    // A rename disables replay across restarts while keeping the prefix available.
    bool consume(const EntryPtr& e) {
        if (!e || !e->unfinished()) return false;
        std::string path = dir_ + "/" + hex(random_id()) + ".n2state";
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) return false;
        std::filesystem::rename(e->path, path, ec);
        if (ec) return false;
        e->path.swap(path);
        return true;
    }

    void touch(const EntryPtr& e) {
        if (!e) return;
        std::error_code ec;
        const auto now = std::filesystem::file_time_type::clock::now();
        std::filesystem::last_write_time(e->path, now, ec);
        if (ec) return;
        e->used = now;
        auto it = std::find(entries.begin(), entries.end(), e);
        if (it != entries.end() && it != entries.begin()) { entries.erase(it); entries.insert(entries.begin(), e); }
    }

    void remove(const EntryPtr& e) {
        if (!e || e == in_use) return;
        std::error_code ec;
        std::filesystem::remove(e->path, ec);
        forget(e);
    }

    // States and rows, without links and files with other names.
    uint64_t total_bytes() const {
        namespace fs = std::filesystem;
        uint64_t sum = 0;
        std::error_code ec;
        for (const auto& de : fs::directory_iterator(dir_, ec)) {
            const auto type = type_of(de.path());
            if ((type != ".n2state" && type != ".reply.n2state" && type != ".n2rows") || de.is_symlink(ec) || !de.is_regular_file(ec)) continue;
            const uint64_t sz = de.file_size(ec);
            if (!ec) sum += sz;
        }
        return sum;
    }

    // 64-bit streaming XXH64 hash: 4 independent lanes over 32-byte stripes, independent of chunk boundaries.
    struct Hash {
        static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL,
                                  P3 = 0x165667B19E3779F9ULL, P4 = 0x85EBCA77C2B2AE63ULL, P5 = 0x27D4EB2F165667C5ULL;
        uint64_t v[4] = { P1 + P2, P2, 0, 0ULL - P1 }, len = 0;
        size_t fill = 0;
        uint8_t buf[32] = {};

        static uint64_t rd(const uint8_t* p) { uint64_t x; memcpy(&x, p, 8); return x; }
        static uint64_t round(uint64_t a, uint64_t x) { return std::rotl(a + x * P2, 31) * P1; }
        void stripe(const uint8_t* p) {
            v[0] = round(v[0], rd(p));      v[1] = round(v[1], rd(p + 8));
            v[2] = round(v[2], rd(p + 16)); v[3] = round(v[3], rd(p + 24));
        }
        void update(const void* data, size_t n) {
            const uint8_t* p = static_cast<const uint8_t*>(data);
            len += n;
            if (fill) {
                const size_t take = std::min(32 - fill, n);
                memcpy(buf + fill, p, take);
                fill += take; p += take; n -= take;
                if (fill == 32) { stripe(buf); fill = 0; }
            }
            for (; n >= 32; p += 32, n -= 32) stripe(p);
            if (n) { memcpy(buf, p, n); fill = n; }
        }
        uint64_t finish() const {
            uint64_t h = (len >= 32) ? std::rotl(v[0], 1) + std::rotl(v[1], 7) + std::rotl(v[2], 12) + std::rotl(v[3], 18) : P5;
            if (len >= 32) for (uint64_t a : v) h = (h ^ round(0, a)) * P1 + P4;
            h += len;
            size_t i = 0;
            for (; i + 8 <= fill; i += 8) h = std::rotl(h ^ round(0, rd(buf + i)), 27) * P1 + P4;
            for (; i < fill; ++i) h = std::rotl(h ^ (buf[i] * P5), 11) * P1;
            h = (h ^ (h >> 33)) * P2; h = (h ^ (h >> 29)) * P3; return h ^ (h >> 32);
        }
    };

private:
    struct File {
#ifndef _WIN32
        int fd = -1;
        bool open_write(const std::string& p) { fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600); return fd >= 0; }
        bool open_read(const std::string& p) { fd = ::open(p.c_str(), O_RDONLY); return fd >= 0; }
        bool seek(uint64_t off) { return ::lseek(fd, (off_t)off, SEEK_SET) >= 0; }
        bool write_all(const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            while (n) { ssize_t w = ::write(fd, b, n); if (w <= 0) { if (w < 0 && errno == EINTR) continue; return false; } b += w; n -= (size_t)w; }
            return true;
        }
        bool read_exact(void* p, size_t n) {
            uint8_t* b = static_cast<uint8_t*>(p);
            while (n) { ssize_t r = ::read(fd, b, n); if (r < 0) { if (errno == EINTR) continue; return false; } if (!r) return false; b += r; n -= (size_t)r; }
            return true;
        }
        bool close() { if (fd < 0) return true; int rc = ::close(fd); fd = -1; return rc == 0; }
#else
        FILE* fp = nullptr;
        bool open_write(const std::string& p) { fp = fopen(p.c_str(), "wbx"); return fp != nullptr; }
        bool open_read(const std::string& p) { fp = fopen(p.c_str(), "rb"); return fp != nullptr; }
        bool seek(uint64_t off) { return _fseeki64(fp, (int64_t)off, SEEK_SET) == 0; }
        bool write_all(const void* p, size_t n) { return fwrite(p, 1, n, fp) == n; }
        bool read_exact(void* p, size_t n) { return fread(p, 1, n, fp) == n; }
        bool close() { if (!fp) return true; int rc = fclose(fp); fp = nullptr; return rc == 0; }
#endif
        bool write_zeros(uint64_t n) {
            static const uint8_t z[4096] = {};
            while (n) { const size_t c = (size_t)std::min<uint64_t>(n, sizeof(z)); if (!write_all(z, c)) return false; n -= c; }
            return true;
        }
        std::string tmp;
        bool create(const std::string& path) {
            std::string p = path + ".part";
            if (!open_write(p)) return false;
            tmp.swap(p);
            return true;
        }
        bool commit(const std::string& path) {
            if (!close()) return false;
            std::error_code ec;
            std::filesystem::rename(tmp, path, ec);
            if (ec) return false;
            tmp.clear();
            return true;
        }
        ~File() {
            close();
            if (!tmp.empty()) { std::error_code ec; std::filesystem::remove(tmp, ec); }
        }
    };

    static constexpr char MAGIC[8] = { 'N', '2', 'S', 'T', 'A', 'T', 'E', '2' };
    static uint64_t align4k(uint64_t x) { return (x + 4095ULL) & ~4095ULL; }
    static uint32_t get32(const uint8_t* p) { uint32_t x; memcpy(&x, p, 4); return x; }
    static uint64_t get64(const uint8_t* p) { uint64_t x; memcpy(&x, p, 8); return x; }
    static void put32(uint8_t* p, uint32_t x) { memcpy(p, &x, 4); }
    static void put64(uint8_t* p, uint64_t x) { memcpy(p, &x, 8); }
    static uint64_t random_id() {
        static thread_local std::mt19937_64 rng{ std::random_device{}() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() };
        return std::max<uint64_t>(rng(), 1);
    }
    static std::string hex(uint64_t id) {
        char b[17]; snprintf(b, sizeof(b), "%016llx", (unsigned long long)id); return b;
    }
    // What follows the 16 hex digits in a name of ours, or nothing: other files are left alone.
    static std::string type_of(const std::filesystem::path& p) {
        const auto file = p.filename();
        std::string name;
        for (const auto c : file.native()) {      // string() can throw for a foreign name on Windows
            if ((unsigned)c > 126) return "";
            name += (char)c;
        }
        return name.find_first_not_of("0123456789abcdef") == 16 ? name.substr(16) : "";
    }
    static std::vector<uint8_t> build_header(uint64_t fp, uint64_t fsz, const std::vector<uint32_t>& tok, const std::vector<Section>& sec) {
        std::vector<uint8_t> out(40 + 4 * tok.size() + 32 * sec.size());
        uint8_t* p = out.data();
        memcpy(p, MAGIC, 8); put64(p + 8, fp); put64(p + 16, fsz); put32(p + 24, (uint32_t)tok.size()); put32(p + 28, (uint32_t)sec.size()); p += 32;
        for (uint32_t t : tok) { put32(p, t); p += 4; }
        for (const auto& s : sec) { put32(p, s.kind); put32(p + 4, s.index); put64(p + 8, s.bytes); put64(p + 16, s.offset); put64(p + 24, s.hash); p += 32; }
        Hash h; h.update(out.data(), out.size() - 8); put64(p, h.finish());
        return out;
    }
    static bool read_header(Entry& e, uint64_t& fp, bool& old) {
        if (e.bytes < 40) return false;
        File f;
        if (!f.open_read(e.path)) return false;
        uint8_t fixed[32];
        if (!f.read_exact(fixed, 32) || get64(fixed + 16) != e.bytes) return false;
        old = memcmp(fixed, "N2STATE1", 8) == 0;
        if (!old && memcmp(fixed, MAGIC, 8) != 0) return false;
        fp = get64(fixed + 8);
        const uint32_t n_tok = get32(fixed + 24), n_sec = get32(fixed + 28);
        const uint64_t rem = e.bytes - 40;
        if ((uint64_t)n_tok > rem / 4 || (uint64_t)n_sec > (rem - (uint64_t)n_tok * 4) / 32) return false;   // bound before allocating
        const uint64_t hdr_size = 40ULL + 4ULL * n_tok + 32ULL * n_sec;
        if (hdr_size > (16u << 20)) return false;     // counts may be damaged even when the file itself is huge
        std::vector<uint8_t> hdr((size_t)hdr_size);
        memcpy(hdr.data(), fixed, 32);
        if (!f.read_exact(hdr.data() + 32, (size_t)(hdr_size - 32))) return false;
        Hash h; h.update(hdr.data(), (size_t)(hdr_size - 8));
        if (h.finish() != get64(hdr.data() + hdr_size - 8)) return false;
        const uint8_t* p = hdr.data() + 32;
        e.tokens.resize(n_tok);
        for (uint32_t i = 0; i < n_tok; ++i, p += 4) e.tokens[i] = get32(p);
        e.sections.resize(n_sec);
        uint32_t end = 0;
        for (uint32_t i = 0; i < n_sec; ++i, p += 32) {
            Section s{ get32(p), get32(p + 4), get64(p + 8), get64(p + 16), get64(p + 24) };
            if (s.kind == LABEL && (s.bytes || s.index >= n_tok)) return false;
            if (!old && s.kind == ROWS) {
                if (!s.offset || !s.bytes || s.index <= end || s.index > n_tok) return false;
                end = s.index;
            } else if (s.offset < hdr_size || (s.offset & 4095ULL) || s.offset > e.bytes || s.bytes > e.bytes - s.offset) return false;
            e.sections[i] = s;
        }
        return true;
    }
    void release(const std::vector<Section>& sections) {
        for (const auto& s : sections) if (s.kind == ROWS && s.offset && --refs_.at(s.offset) == 0) {
            refs_.erase(s.offset);
            std::error_code ec; std::filesystem::remove(row_path(s.offset), ec);
        }
    }
    void forget(EntryPtr e) {
        if (std::erase(entries, e) || std::erase(others_, e)) release(e->sections);
    }

    // Least recently used first.
    using Time = std::filesystem::file_time_type;
    std::vector<std::pair<Time, EntryPtr>> by_age(const EntryPtr& replace = {}) const {
        std::vector<std::pair<Time, EntryPtr>> all;
        for (const auto& e : entries) if (e != in_use && e != replace)
            all.emplace_back(e->used + (favoured && favoured(*e) ? FAVOUR : FAVOUR * 0), e);
        for (const auto& e : others_) all.emplace_back(e->used, e);
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        return all;
    }

    // Plan eviction first. Keep everything if the new state cannot fit beside the protected ones.
    bool make_room(uint64_t need, const EntryPtr& replace) {
        if (need > max_bytes_) return false;
        const uint64_t before = total_bytes();
        uint64_t cur = before, limit = max_bytes_ - need;
        if (cur <= limit && !reserve) return true;
        const auto all = by_age(replace);
        auto refs = refs_;
        size_t n = 0;
        const auto plan = [&] {
            while (cur > limit && n < all.size()) {
                const auto& e = all[n++].second;
                cur -= std::min(cur, e->bytes);
                for (const auto& s : e->sections) if (s.kind == ROWS && !--refs.at(s.offset))
                    cur -= std::min(cur, s.bytes);
            }
            return cur <= limit;
        };
        if (!plan()) return false;
        if (reserve) {      // less than we ask for only if files of another layout resist deletion
            const uint64_t room = reserve(std::max(before, cur + need));
            limit = std::min(limit, room - std::min(room, need));
            if (room < need || !plan()) { reserve(before); return false; }
        }
        for (size_t i = 0; i < n; ++i) remove(all[i].second);
        return !n || total_bytes() <= limit;     // a file may have resisted deletion
    }

    friend struct CacheTotal;
    std::string dir_;
    uint64_t fp_, max_bytes_;
    bool told_ = false;                           // that a state had no room
    std::vector<EntryPtr> others_;
    std::unordered_map<uint64_t, size_t> refs_;
};

// Holds one limit for everything below a cache directory. Each --slots layout has directories of its own: a single slot uses
// the cache directory itself, several use slot-0, slot-1, ... Stores in use have fixed shares, which add up to the limit at
// most. What other layouts left stays until one of these stores needs the space, then the least recently used states go first.
// The stores call reserve() from their slots' threads. Files are listed at startup and after deleting some, not per request.
struct CacheTotal {
    static constexpr int MAX_SLOTS = 8;
    static std::string slot_dir(const std::string& root, int i) { return (std::filesystem::path(root) / ("slot-" + std::to_string(i))).string(); }

    // Call once all stores of this layout are open and before they are used. It must outlive their use.
    CacheTotal(const std::string& root, const std::vector<StateStore*>& stores, uint64_t max_bytes) : root_(root), max_bytes_(max_bytes) {
        namespace fs = std::filesystem;
        const int slots = (int)stores.size();
        std::error_code ec;
        if (slots > 1) old_.push_back(std::make_unique<StateStore>(root, *stores[0]));
        for (int i = slots == 1 ? 0 : slots; i < MAX_SLOTS; ++i)
            if (const auto d = slot_dir(root, i); fs::is_directory(fs::symlink_status(d, ec)))      // never follow a link
                old_.push_back(std::make_unique<StateStore>(d, *stores[0]));
        for (auto* s : stores) {
            claimed_.push_back(s->total_bytes());
            s->reserve = [this, i = claimed_.size() - 1](uint64_t want) { return reserve(i, want); };
        }
        count();
        trim(left_for(max_bytes_, claimed_.size()));
    }
    CacheTotal(const CacheTotal&) = delete;

    size_t old_states() const { size_t n = 0; for (const auto& s : old_) n += s->entries.size() + s->others_.size(); return n; }
    uint64_t old_bytes() const { return old_bytes_; }

private:
    // max less what all stores but one have claimed
    uint64_t left_for(uint64_t max, size_t skip) const {
        for (size_t i = 0; i < claimed_.size(); ++i) if (i != skip) max -= std::min(max, claimed_[i]);
        return max;
    }
    uint64_t reserve(size_t i, uint64_t want) {
        std::lock_guard<std::mutex> lock(m_);
        const uint64_t mine = left_for(max_bytes_, i);
        trim(mine - std::min(mine, want));
        const uint64_t room = mine - std::min(mine, old_bytes_);
        claimed_[i] = want <= room ? want : std::max(claimed_[i], room);
        return std::min(want, room);
    }
    void count() { old_bytes_ = 0; for (const auto& s : old_) old_bytes_ += s->total_bytes(); }
    void trim(uint64_t limit) {
        if (old_bytes_ <= limit) return;
        struct Old { StateStore::Time used; StateStore* store; StateStore::EntryPtr e; };
        std::vector<Old> all;
        for (const auto& s : old_) for (auto& [used, e] : s->by_age()) all.push_back({ used, s.get(), e });
        std::sort(all.begin(), all.end(), [](const Old& a, const Old& b) { return a.used < b.used; });
        for (const auto& o : all) {
            std::error_code ec;
            std::filesystem::remove(o.e->path, ec);
            if (ec) continue;       // it and its rows still count, and we try again when space is needed next
            o.store->forget(o.e);
            count();
            if (old_bytes_ <= limit) return;
        }
        if (warned_) return;
        warned_ = true;
        fprintf(stderr, "[cache] cannot delete %.0f MiB left in %s by another --slots setting. It still counts towards --cache-size\n",
                old_bytes_ / 1048576.0, root_.c_str());
    }

    std::mutex m_;
    std::string root_;
    uint64_t max_bytes_, old_bytes_ = 0;
    std::vector<uint64_t> claimed_;                       // by the stores in use: at least what they hold
    std::vector<std::unique_ptr<StateStore>> old_;
    bool warned_ = false;
};
