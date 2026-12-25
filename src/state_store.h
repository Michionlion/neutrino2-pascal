// state_store.h - On-disk cache for large engine states (tokens + opaque binary sections).
//
// Files are written to a random <16 hex>.n2state.tmp with mode 0600, checksummed as they stream out,
// header-patched with section hashes, and atomically renamed into place. Little-endian layout:
//   "N2STATE1"(8) | fingerprint(8) | file_size(8) | n_tok(4) | n_sec(4) | tokens | section table | hdr_hash(8) | 4K-aligned data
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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

struct StateStore {
    struct Section { uint32_t kind = 0, index = 0; uint64_t bytes = 0, offset = 0, hash = 0; };   // the caller sets kind, index, bytes
    struct Entry {
        std::string path;
        uint64_t bytes = 0;                       // file size
        std::vector<uint32_t> tokens;
        std::vector<Section> sections;
        std::filesystem::file_time_type used;     // file mtime = last use
        const Section* find(uint32_t kind, uint32_t index) const {
            for (const auto& s : sections) if (s.kind == kind && s.index == index) return &s;
            return nullptr;
        }
    };
    using EntryPtr = std::shared_ptr<Entry>;
    using Put = std::function<void(const void* data, size_t n)>;

    std::vector<EntryPtr> entries;                // valid entries with our fingerprint, most recently used first
    std::function<bool(const Entry&)> favoured;   // these stay as if they had been used FAVOUR later than they were
    static constexpr auto FAVOUR = std::chrono::hours(72);
    EntryPtr in_use;                              // about to be loaded: never deleted to make room

    StateStore(const std::string& dir, uint64_t fingerprint, uint64_t max_bytes)
        : dir_(dir), fp_(fingerprint), max_bytes_(max_bytes) {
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
        const std::string probe = dir_ + "/.probe_" + rand_hex() + ".tmp";
        if (File f; !f.open_write(probe)) throw std::runtime_error("cache directory is not writable: " + dir_);
        fs::remove(probe, ec);

        const auto stale = fs::file_time_type::clock::now() - std::chrono::hours(1);
        for (const auto& de : fs::directory_iterator(dir_, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string name = de.path().filename().string();
            const std::string full = de.path().string();
            if (name.ends_with(".n2state.tmp")) {
                const auto mt = de.last_write_time(ec);
                if (!ec && mt < stale) fs::remove(full, ec);
                continue;
            }
            if (!name.ends_with(".n2state")) continue;
            const uint64_t fsz = de.file_size(ec);
            if (ec) continue;
            const auto mt = de.last_write_time(ec);
            if (ec) continue;
            EntryPtr e = std::make_shared<Entry>();
            e->path = full; e->bytes = fsz; e->used = mt;
            uint64_t fp = 0;
            if (!read_header(*e, fp)) {
                fprintf(stderr, "[cache] removed invalid state file %s\n", full.c_str());
                fs::remove(full, ec);
                continue;
            }
            if (fp == fp_) entries.push_back(std::move(e));
            else others_.push_back({ full, fsz, mt });
        }
        std::sort(entries.begin(), entries.end(), [](const EntryPtr& a, const EntryPtr& b) { return a->used > b->used; });
    }

    EntryPtr save(const std::vector<uint32_t>& tokens, std::vector<Section> sections,
                  const std::function<void(size_t i, const Put& put)>& fill) {
        namespace fs = std::filesystem;
        const uint64_t hdr_size = 40ULL + 4ULL * tokens.size() + 32ULL * sections.size();
        uint64_t pos = align4k(hdr_size);
        for (auto& s : sections) {
            if (pos > UINT64_MAX - s.bytes) { fprintf(stderr, "[cache] state size overflow\n"); return nullptr; }
            s.offset = pos;
            const uint64_t end = pos + s.bytes;
            pos = (&s == &sections.back()) ? end : align4k(end);
            if (pos < end) { fprintf(stderr, "[cache] state size overflow\n"); return nullptr; }
        }
        const uint64_t total_size = sections.empty() ? hdr_size : pos;
        if (!make_room(total_size)) return nullptr;

        std::string final_path, tmp_path;
        std::error_code ec;
        for (int tries = 0; tries < 16; ++tries) {
            const std::string base = dir_ + "/" + rand_hex() + ".n2state";
            if (!fs::exists(base, ec) && !fs::exists(base + ".tmp", ec)) { final_path = base; tmp_path = base + ".tmp"; break; }
        }
        if (tmp_path.empty()) { fprintf(stderr, "[cache] failed to pick unique filename in %s\n", dir_.c_str()); return nullptr; }

        File f;
        if (!f.open_write(tmp_path)) { fprintf(stderr, "[cache] cannot create %s\n", tmp_path.c_str()); return nullptr; }
        bool committed = false;
        struct Guard {
            File& f; std::string& p; bool& ok;
            ~Guard() { if (!ok) { f.close(); std::error_code e; std::filesystem::remove(p, e); } }
        } guard{ f, tmp_path, committed };

        auto fail_io = [&](const char* why) -> EntryPtr {
            fprintf(stderr, "[cache] write failed for %s: %s\n", tmp_path.c_str(), why);
            return nullptr;
        };
        if (!f.write_zeros(hdr_size)) return fail_io("header reserve");
        uint64_t cur = hdr_size;
        for (size_t i = 0; i < sections.size(); ++i) {
            if (sections[i].offset > cur && !f.write_zeros(sections[i].offset - cur)) return fail_io("padding");
            cur = sections[i].offset;
            Hash h;
            uint64_t written = 0;
            bool io_ok = true;
            Put put = [&](const void* data, size_t n) {
                if (!n || !io_ok) return;
                written += n;
                if (written > sections[i].bytes) return;
                h.update(data, n);
                if (!f.write_all(data, n)) io_ok = false;
            };
            fill(i, put);
            if (written != sections[i].bytes)
                throw std::logic_error("section " + std::to_string(i) + " wrote " + std::to_string(written) + " bytes, expected " + std::to_string(sections[i].bytes));
            if (!io_ok) return fail_io("section data");
            sections[i].hash = h.finish();
            cur += written;
        }
        std::vector<uint8_t> hdr = build_header(fp_, total_size, tokens, sections);
        if (!f.seek(0) || !f.write_all(hdr.data(), hdr.size()) || !f.close()) return fail_io("header commit");
        fs::rename(tmp_path, final_path, ec);
        if (ec) { fprintf(stderr, "[cache] rename failed for %s: %s\n", final_path.c_str(), ec.message().c_str()); return nullptr; }
        committed = true;

        EntryPtr e = std::make_shared<Entry>();
        e->path = std::move(final_path); e->bytes = total_size; e->tokens = tokens; e->sections = std::move(sections);
        e->used = fs::last_write_time(e->path, ec);
        if (ec) e->used = fs::file_time_type::clock::now();
        entries.insert(entries.begin(), e);
        return e;
    }

    bool load(const Entry& e, const Section& s, uint8_t* buf, size_t buf_bytes, const std::function<void(size_t n)>& got) {
        if (!buf || !buf_bytes || s.offset > e.bytes || s.bytes > e.bytes - s.offset) return false;
        File f;
        if (!f.open_read(e.path) || !f.seek(s.offset)) return false;
        Hash h;
        uint64_t rem = s.bytes;
        while (rem > 0) {
            const size_t want = (size_t)std::min<uint64_t>(rem, buf_bytes);
            if (!f.read_exact(buf, want)) return false;
            h.update(buf, want);
            got(want);
            rem -= want;
        }
        return h.finish() == s.hash;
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
        if (!e) return;
        std::error_code ec;
        std::filesystem::remove(e->path, ec);
        entries.erase(std::remove(entries.begin(), entries.end(), e), entries.end());
    }

    uint64_t total_bytes() const {
        namespace fs = std::filesystem;
        uint64_t sum = 0;
        std::error_code ec;
        for (const auto& de : fs::directory_iterator(dir_, ec))
            if (de.is_regular_file(ec) && de.path().extension() == ".n2state") {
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
    struct Other { std::string path; uint64_t bytes; std::filesystem::file_time_type used; };
    struct File {
#ifndef _WIN32
        int fd = -1;
        bool open_write(const std::string& p) { fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600); return fd >= 0; }
        bool open_read(const std::string& p) { fd = ::open(p.c_str(), O_RDONLY); return fd >= 0; }
        bool seek(uint64_t off) { return ::lseek(fd, (off_t)off, SEEK_SET) >= 0; }
        bool write_all(const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            while (n) { ssize_t w = ::write(fd, b, n); if (w < 0) { if (errno == EINTR) continue; return false; } b += w; n -= (size_t)w; }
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
        bool open_write(const std::string& p) { fp = fopen(p.c_str(), "wb"); return fp != nullptr; }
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
        ~File() { close(); }
    };

    static constexpr char MAGIC[8] = { 'N', '2', 'S', 'T', 'A', 'T', 'E', '1' };
    static uint64_t align4k(uint64_t x) { return (x + 4095ULL) & ~4095ULL; }
    static uint32_t get32(const uint8_t* p) { uint32_t x; memcpy(&x, p, 4); return x; }
    static uint64_t get64(const uint8_t* p) { uint64_t x; memcpy(&x, p, 8); return x; }
    static void put32(uint8_t* p, uint32_t x) { memcpy(p, &x, 4); }
    static void put64(uint8_t* p, uint64_t x) { memcpy(p, &x, 8); }
    static std::string rand_hex() {
        static thread_local std::mt19937_64 rng{ std::random_device{}() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() };
        char b[17]; snprintf(b, sizeof(b), "%016llx", (unsigned long long)rng()); return b;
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
    static bool read_header(Entry& e, uint64_t& fp) {
        if (e.bytes < 40) return false;
        File f;
        if (!f.open_read(e.path)) return false;
        uint8_t fixed[32];
        if (!f.read_exact(fixed, 32) || memcmp(fixed, MAGIC, 8) != 0 || get64(fixed + 16) != e.bytes) return false;
        fp = get64(fixed + 8);
        const uint32_t n_tok = get32(fixed + 24), n_sec = get32(fixed + 28);
        const uint64_t rem = e.bytes - 40;
        if ((uint64_t)n_tok > rem / 4 || (uint64_t)n_sec > (rem - (uint64_t)n_tok * 4) / 32) return false;   // bound before allocating
        const uint64_t hdr_size = 40ULL + 4ULL * n_tok + 32ULL * n_sec;
        std::vector<uint8_t> hdr((size_t)hdr_size);
        memcpy(hdr.data(), fixed, 32);
        if (!f.read_exact(hdr.data() + 32, (size_t)(hdr_size - 32))) return false;
        Hash h; h.update(hdr.data(), (size_t)(hdr_size - 8));
        if (h.finish() != get64(hdr.data() + hdr_size - 8)) return false;
        const uint8_t* p = hdr.data() + 32;
        e.tokens.resize(n_tok);
        for (uint32_t i = 0; i < n_tok; ++i, p += 4) e.tokens[i] = get32(p);
        e.sections.resize(n_sec);
        for (uint32_t i = 0; i < n_sec; ++i, p += 32) {
            Section s{ get32(p), get32(p + 4), get64(p + 8), get64(p + 16), get64(p + 24) };
            if (s.offset < hdr_size || (s.offset & 4095ULL) || s.offset > e.bytes || s.bytes > e.bytes - s.offset) return false;
            e.sections[i] = s;
        }
        return true;
    }
    // Delete the files that are needed least. False, and nothing is deleted, if that cannot be enough.
    bool make_room(uint64_t need) {
        uint64_t cur = in_use ? in_use->bytes : 0;
        if (cur > max_bytes_ || need > max_bytes_ - cur) return false;
        struct Item { std::filesystem::file_time_type used; std::string path; uint64_t bytes; bool mine; };
        std::vector<Item> all;
        for (const auto& e : entries) if (e != in_use) { all.push_back({ e->used + (favoured && favoured(*e) ? FAVOUR : FAVOUR * 0), e->path, e->bytes, true }); cur += e->bytes; }
        for (const auto& o : others_) { all.push_back({ o.used, o.path, o.bytes, false }); cur += o.bytes; }
        std::sort(all.begin(), all.end(), [](const Item& a, const Item& b) { return a.used < b.used; });
        std::error_code ec;
        for (const auto& it : all) {
            if (cur + need <= max_bytes_) break;
            std::filesystem::remove(it.path, ec);
            cur -= std::min(cur, it.bytes);
            if (it.mine) entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const EntryPtr& e) { return e->path == it.path; }), entries.end());
            else others_.erase(std::remove_if(others_.begin(), others_.end(), [&](const Other& o) { return o.path == it.path; }), others_.end());
        }
        return true;
    }

    std::string dir_;
    uint64_t fp_, max_bytes_;
    std::vector<Other> others_;
};
