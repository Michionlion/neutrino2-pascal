// Test-only observation points. They never replace a draw, proposal or target.
#pragma once
#include <algorithm>
#include <random>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace observe {
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// The same binary layout as the independent Pascal cold captures.
struct Proposal { uint32_t step, id, probability; };
struct Round { uint32_t width, accepted, next, tokens[8]; };
struct Record {
    uint32_t version=1, source=0, fixture=0, seed=0;
    uint32_t picks=0, proposals=0, rounds=0, copied=0;
    std::array<uint32_t,193> ids{};
    std::array<uint32_t,624> rng{};
    std::array<Proposal,192*7> draft{};
    std::array<Round,192> schedule{};
};
static_assert(sizeof(Record) == 6969 * sizeof(uint32_t));

struct Capture;
inline Capture* active = nullptr;
struct Capture {
    Record r;
    std::string path;
    bool writing;
    std::fstream rows;
    uint32_t count = 0;
    Capture* previous;

    Capture(const std::filesystem::path& base, uint32_t source, uint32_t seed, bool cold)
        : path(base.string()), writing(cold),
          rows(path + ".rows", std::ios::binary | (cold ? std::ios::out | std::ios::trunc : std::ios::in)),
          previous(active) {
        require(bool(rows), "open " + path);
        r.source = source;
        r.seed = seed;
        active = this;
    }
    ~Capture() { active = previous; }
    void verify(const std::vector<uint32_t>& delivered, std::mt19937 rng) {
        require(count == r.picks && count == delivered.size() &&
                std::equal(delivered.begin(), delivered.end(), r.ids.begin()), "delivered IDs differ from real draws");
        for (auto& word : r.rng) word = rng();
        if (!writing) require(rows.peek() == EOF, "missing logit rows");
        rows.close();
        require(!rows.bad(), "row file error");
        if (writing) {
            std::ofstream out(path + ".record", std::ios::binary);
            out.write((const char*)&r, sizeof r);
            out.close();
            require(bool(out), "write record");
        } else {
            Record other;
            std::ifstream in(path + ".record", std::ios::binary);
            in.read((char*)&other, sizeof other);
            require(bool(in) && in.peek() == EOF, "record size");
            require(r.ids == other.ids && r.rng == other.rng, "token or RNG mismatch");
            require(!memcmp(&r, &other, sizeof r), "proposal, copy or verification mismatch");
        }
    }
};

template<class Engine> inline void logits(Engine& e) {
    if (!active) return;
    auto& s = *active;
    std::vector<float> row(e.VOCAB);
    e.read_head(row.data());
    const auto bytes = (std::streamsize)(row.size() * sizeof(float));
    if (s.writing) {
        for (float f : row) require(std::isfinite(f), "nonfinite target");
        s.rows.write((const char*)row.data(), bytes);
    } else {
        std::vector<float> expected(e.VOCAB);
        s.rows.read((char*)expected.data(), bytes);
        if (memcmp(expected.data(), row.data(), bytes))
            throw std::runtime_error("different logit words in " + s.path + " row " + std::to_string(s.count));
    }
    require(bool(s.rows), "read/write logits");
    ++s.count;
}
inline uint32_t sampled(uint32_t token) {
    if (active) active->r.ids.at(active->r.picks++) = token;
    return token;
}
inline void proposed(int k, const DraftHead::Out& o) {
    if (active) active->r.draft.at(active->r.proposals++) = {(uint32_t)k, (uint32_t)o.id, std::bit_cast<uint32_t>(o.p)};
}
inline void copied() { if (active) ++active->r.copied; }
inline void verified(const uint32_t* toks, int n, int accepted, uint32_t next) {
    if (!active) return;
    require(n >= 1 && n <= 8 && accepted >= 1 && accepted <= n, "verification width");
    auto& round = active->r.schedule.at(active->r.rounds++);
    round = {(uint32_t)n, (uint32_t)accepted, next, {}};
    std::copy_n(toks, n, round.tokens);
}
}
