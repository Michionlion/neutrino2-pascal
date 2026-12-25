// n2_prefix_cache.h - Prompts that were read before are not read again.
//
// The K/V of the global passes can be cut off at any token, because later rows do not change earlier ones. The short-conv states
// and the 1,024-token rings of the sliding-window passes cannot: they only exist for the last token. So a cache can go back to a
// token only where a checkpoint (a copy of those states) was made:
//  - In RAM, at the end of the system messages and just before the last token of the last two prompts. They hold as long as the K/V
//    before them stays in place, and serve a new chat, a retry, an edited message, or a reply that comes back tokenized differently.
//  - On disk (--cache-dir), together with the K/V: the system messages, and any conversation that is about to be overwritten. They
//    serve several conversations in turn, and restarts.
// Going on from a checkpoint gives exactly the logits that reading the whole prompt gives (src/test_prefix_cache.cpp).
#pragma once
#include "n2_engine.h"
#include "state_store.h"

struct PrefixCache {
    static constexpr int BLOCK = 1024;              // tokens per K/V section of a file
    static constexpr size_t MIN_GAIN = 256;         // tokens a file must save over what is in memory to be worth loading
    enum Kind : uint32_t { ROWS = 1, STATE = 2, DRAFT = 3, SHARED = 4 };   // sections: K/V block, checkpoint, drafter's long ring, mark of a common beginning

    Neutrino2Engine& eng;
    std::unique_ptr<StateStore> store;
    size_t min_save = 1024;                         // tokens whose reading is worth a file (about 5 s on a GTX 1060)
    std::vector<uint8_t> buf;                       // file <-> GPU

    struct Checkpoint { size_t pos = 0; bool shared = false; uint64_t age = 0; std::vector<uint8_t> data; };   // pos 0 = unused
    std::vector<Checkpoint> points;
    uint64_t clock = 0;
    size_t prompt_end = 0;                          // tokens of the live conversation that came from a prompt, not from the model

    PrefixCache(Neutrino2Engine& e, int n_points) : eng(e), points((size_t)n_points) {
        for (auto& c : points) c.data.assign(bytes(state()), 1);        // touched now, so that RAM use does not grow later
    }
    // Keep states in files too. `weights` identifies the model.
    void open(const std::string& dir, uint64_t max_bytes, const std::string& weights) {
        uint64_t id = 1 /* layout or arithmetic changed: raise it */ * 1000 + (uint64_t)eng.kv_mode * 10 + (eng.draft_on ? 1 : 0);
        std::ifstream f(weights, std::ios::binary | std::ios::ate);
        const uint64_t size = f ? (uint64_t)f.tellg() : 0;
        auto mix = [&](uint64_t x) { id = (id ^ x) * 0x9E3779B97F4A7C15ULL; id ^= id >> 32; };
        mix(size);
        for (uint64_t i = 0; i < 256 && size; ++i) {                    // samples from all over the file
            uint64_t w[8] = {}; f.seekg((std::streamoff)(size / 256 * i)); f.read((char*)w, sizeof(w)); f.clear();
            for (uint64_t x : w) mix(x);
        }
        store = std::make_unique<StateStore>(dir, id, max_bytes);
        store->favoured = [](const StateStore::Entry& e) { return e.find(SHARED, 0) != nullptr; };     // many chats need them, and they are smaller
        buf.resize(8u << 20);
    }

    // Like TokenDecoder::start(), from the best state there is. system_end: tokens of the prompt up to the first non-system message.
    uint32_t start(TokenDecoder& dec, const std::vector<uint32_t>& prompt, size_t system_end, size_t* reused, const std::function<bool()>& keep_going = {}) {
        const size_t common = restore(prompt);
        if (store) for (const auto& e : std::vector(store->entries))       // a long chat uses its system message all the time
            if (e->find(SHARED, 0) && same(e->tokens, prompt) == e->tokens.size()) store->touch(e);
        const size_t from = eng.kv_tokens.size(), last = prompt.size() - 1;
        if (system_end <= from || system_end > last) system_end = 0;
        // Where an earlier prompt with the same beginning went another way, a third one may do so too.
        const size_t fork = common > from + MIN_GAIN && common < last && common != system_end ? common : 0;
        ReadHooks hooks{ keep_going, { system_end, fork, last }, [&](size_t pos) {
            if (pos == last) return keep(pos, false);
            const bool more = pos < std::max(system_end, fork) && !points.empty();     // one file for both
            if (more || !store || pos < min_save || !save(pos, true)) keep(pos, true);
        } };
        prompt_end = prompt.size();
        return dec.start(prompt, true, reused, hooks);
    }

    // Write the live conversation to a file if reading it again would take a while. covered: tokens that will not be lost.
    void save_live(size_t covered = 0) {
        const auto& live = eng.kv_tokens;
        const size_t end = std::min(prompt_end, live.size());
        if (!store || end < covered + min_save) return;
        for (const auto& e : store->entries)
            if (const size_t at = best_state(*e, same(e->tokens, live)); at + min_save > end) return;
        if (!save(live.size(), false)) return;
        const auto now = store->entries.front();
        const auto all = store->entries;
        for (const auto& e : all)               // older files of the same conversation
            if (e != now && e != store->in_use && !e->find(SHARED, 0) && same(e->tokens, live) >= first_state(*e)) store->remove(e);
    }

private:
    struct Span { CUdeviceptr dev; uint8_t* host; size_t n; };          // in VRAM or, for the K/V beyond it, in RAM
    using Spans = std::vector<Span>;
    static size_t bytes(const Spans& s) { size_t n = 0; for (const auto& x : s) n += x.n; return n; }
    static size_t same(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        return (size_t)(std::mismatch(a.begin(), a.begin() + (ptrdiff_t)std::min(a.size(), b.size()), b.begin()).first - a.begin());
    }
    static size_t best_state(const StateStore::Entry& e, size_t limit) {
        size_t at = 0; for (const auto& s : e.sections) if (s.kind == STATE && s.index <= limit) at = std::max<size_t>(at, s.index); return at;
    }
    static size_t first_state(const StateStore::Entry& e) {
        size_t at = e.tokens.size(); for (const auto& s : e.sections) if (s.kind == STATE) at = std::min<size_t>(at, s.index); return at;
    }

    // What a checkpoint consists of.
    Spans state() const {
        Spans s;
        for (const auto& kv : eng.passes) {
            for (CUdeviceptr d : { kv.k_sconv, kv.v_sconv }) s.push_back({ d, nullptr, 1024 * 3 * sizeof(float) });
            for (CUdeviceptr d : { kv.o_sconv, kv.mlp_sconv }) s.push_back({ d, nullptr, 2304 * 3 * sizeof(float) });
            if (!kv.is_sliding) continue;
            for (CUdeviceptr d : { kv.k_cache, kv.v_cache }) s.push_back({ d, nullptr, (size_t)kv.cap * row_bytes(kv) });
            if (kv.mode != KV_FP16) for (CUdeviceptr d : { kv.k_sc, kv.v_sc }) s.push_back({ d, nullptr, (size_t)kv.cap * 32 });
        }
        if (eng.draft_on) for (const auto& l : eng.draft.L) if (l.cap == 1024) for (CUdeviceptr d : { l.k_ring, l.v_ring }) s.push_back({ d, nullptr, 1024 * 2048 });
        return s;
    }
    // The drafter's 8,192-token ring. It only affects the drafts, so the copy made for the end of a file does for all its checkpoints.
    Spans draft_ring() const {
        Spans s;
        if (eng.draft_on) for (const auto& l : eng.draft.L) if (l.cap != 1024) for (CUdeviceptr d : { l.k_ring, l.v_ring }) s.push_back({ d, nullptr, (size_t)l.cap * 2048 });
        return s;
    }
    static size_t row_bytes(const PassKvState& kv) { return kv.mode == KV_FP16 ? 2048 : kv.mode == KV_Q8 ? 1024 : 512; }
    // K/V of the global passes for positions [a, b).
    Spans rows(size_t a, size_t b) const {
        Spans s;
        for (int p = 0; p < Neutrino2Engine::NUM_PASSES; ++p) {
            const auto& kv = eng.passes[p];
            if (kv.is_sliding) continue;
            const CUdeviceptr base[4] = { kv.k_cache, kv.v_cache, kv.k_sc, kv.v_sc };
            const size_t split = std::clamp((size_t)kv.cap, a, b);
            for (int i = 0; i < (kv.mode == KV_FP16 ? 2 : 4); ++i) {
                const size_t w = i < 2 ? row_bytes(kv) : 32;
                if (a < split) s.push_back({ base[i] + a * w, nullptr, (split - a) * w });
                if (split < b) s.push_back({ 0, eng.tail.at(p / 6, i, (int)split), (b - split) * w });
            }
        }
        return s;
    }

    void sync() { eng.gpu.cu.check(eng.gpu.cu.cuStreamSynchronize(eng.gpu.stream), "checkpoint"); }
    void read(const Span& s, size_t at, void* to, size_t n) {
        if (s.host) memcpy(to, s.host + at, n);
        else eng.gpu.cu.check(eng.gpu.cu.cuMemcpyDtoHAsync_v2(to, s.dev + at, n, eng.gpu.stream), "checkpoint read");
    }
    void write(const Span& s, size_t at, const void* from, size_t n) {
        if (s.host) memcpy(s.host + at, from, n);
        else eng.gpu.cu.check(eng.gpu.cu.cuMemcpyHtoDAsync_v2(s.dev + at, from, n, eng.gpu.stream), "checkpoint write");
    }

    // Checkpoint in RAM at the current position.
    void keep(size_t pos, bool shared) {
        if (points.empty() || pos == 0) return;
        Checkpoint* to = nullptr;
        for (auto& c : points) if (c.pos == pos) to = &c;
        for (auto& c : points) if (!to && c.pos == 0) to = &c;
        if (!to) {      // of several shared ones, the longest is the least common; otherwise the oldest prompt goes
            Checkpoint *deep = nullptr, *old = nullptr; int n_shared = 0;
            for (auto& c : points) {
                if (c.shared) { ++n_shared; if (!deep || c.pos > deep->pos) deep = &c; }
                else if (!old || c.age < old->age) old = &c;
            }
            to = n_shared > 1 || !old ? deep : old;
        }
        to->pos = 0;
        uint8_t* p = to->data.data();
        for (const auto& s : state()) { read(s, 0, p, s.n); p += s.n; }
        sync();
        to->pos = pos; to->shared = shared; to->age = ++clock;
    }

    // The first `pos` tokens of the live conversation to a file. The engine is at `pos`.
    bool save(size_t pos, bool shared) {
        const auto t0 = std::chrono::steady_clock::now();
        eng.tail.sync();
        std::vector<StateStore::Section> secs;
        std::vector<Spans> from;
        std::vector<const Checkpoint*> copy;
        auto add = [&](uint32_t kind, size_t index, Spans s, const Checkpoint* c = nullptr) {
            secs.push_back({ kind, (uint32_t)index, c ? c->data.size() : bytes(s) }); from.push_back(std::move(s)); copy.push_back(c);
        };
        if (shared) add(SHARED, 0, {});
        const Checkpoint* last = nullptr;
        for (const auto& c : points) if (c.pos && c.pos < pos && c.shared == shared && (!last || c.pos > last->pos)) last = &c;
        if (last) add(STATE, last->pos, {}, last);
        add(STATE, pos, state());
        if (eng.draft_on) add(DRAFT, 0, draft_ring());
        for (size_t a = 0; a < pos; a += BLOCK) add(ROWS, a / BLOCK, rows(a, std::min(pos, a + BLOCK)));
        const std::vector<uint32_t> toks(eng.kv_tokens.begin(), eng.kv_tokens.begin() + (ptrdiff_t)pos);
        const auto e = store->save(toks, secs, [&](size_t i, const StateStore::Put& put) {
            if (copy[i]) return put(copy[i]->data.data(), copy[i]->data.size());
            size_t used = 0;
            auto flush = [&] { sync(); put(buf.data(), used); used = 0; };
            for (const auto& s : from[i]) for (size_t at = 0; at < s.n;) {
                const size_t n = std::min(s.n - at, buf.size() - used);
                read(s, at, buf.data() + used, n); at += n; used += n;
                if (used == buf.size()) flush();
            }
            if (used) flush();
        });
        if (e) fprintf(stderr, "[cache] saved %zu tokens%s (%.0f MB, %.1f s)\n", pos, shared ? " that other prompts may start with" : "", e->bytes / 1e6, since(t0));
        return e != nullptr;
    }
    static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

    bool load(const StateStore::Entry& e, const StateStore::Section* sec, const Spans& to) {
        if (!sec || sec->bytes != bytes(to)) return false;
        size_t i = 0, at = 0;
        const bool ok = store->load(e, *sec, buf.data(), buf.size(), [&](size_t n) {
            for (size_t used = 0; used < n;) {
                const size_t k = std::min(n - used, to[i].n - at);
                write(to[i], at, buf.data() + used, k); used += k; at += k;
                if (at == to[i].n) { ++i; at = 0; }
            }
            sync();         // the buffer is filled again next
        });
        return ok;
    }

    // Bring the engine to the longest beginning of the prompt for which there is a state. At least one token is left to read.
    // Returns how much of the prompt has been seen before, state or not.
    size_t restore(const std::vector<uint32_t>& prompt) {
        for (;;) {
            const auto live = eng.kv_tokens;
            const size_t match = same(live, prompt), limit = prompt.size() - 1;
            size_t common = match, best = live.size() == match && match <= limit ? match : 0;
            for (auto& c : points) if (c.pos > live.size()) c.pos = 0;      // from before an error
            const Checkpoint* point = nullptr;
            for (const auto& c : points) if (c.pos > best && c.pos <= std::min(match, limit)) { best = c.pos; point = &c; }
            StateStore::EntryPtr file;
            size_t file_at = 0;
            if (store) for (const auto& e : store->entries) {
                if (e->tokens.size() > (size_t)eng.max_seq) continue;
                const size_t m = same(e->tokens, prompt), at = best_state(*e, std::min(m, limit));
                common = std::max(common, m);
                if (at > file_at) { file_at = at; file = e; }
            }
            if (file_at < best + MIN_GAIN) file = nullptr;
            if (!file && !point && best == live.size()) return common;      // the prompt goes on where the cache ends

            const size_t to = file ? file_at : best;
            if (file) { store->touch(file); store->in_use = file; }
            save_live(std::min(to, match));
            const auto t0 = std::chrono::steady_clock::now();
            eng.tail.sync(); sync();
            if (file) {
                store->in_use = nullptr;
                const size_t kept = std::min(same(live, file->tokens), to);     // K/V that is in place already
                for (auto& c : points) if (c.pos > kept) c.pos = 0;
                eng.kv_tokens.clear();
                bool ok = load(*file, file->find(STATE, (uint32_t)to), state());
                if (ok && eng.draft_on) ok = load(*file, file->find(DRAFT, 0), draft_ring());
                for (size_t b = kept / BLOCK; ok && b * BLOCK < to; ++b)
                    ok = load(*file, file->find(ROWS, (uint32_t)b), rows(b * BLOCK, std::min(file->tokens.size(), (b + 1) * BLOCK)));
                if (!ok) {
                    fprintf(stderr, "[cache] dropped a file that cannot be read: %s\n", file->path.c_str());
                    store->remove(file);
                    eng.reset_cache();
                    continue;
                }
                fprintf(stderr, "[cache] %zu of %zu prompt tokens loaded from disk (%.1f s)\n", to, prompt.size(), since(t0));
            } else if (point) {
                for (auto& c : points) if (c.pos > to) c.pos = 0;
                const uint8_t* p = point->data.data();
                for (const auto& s : state()) { write(s, 0, p, s.n); p += s.n; }
                sync();
                fprintf(stderr, "[cache] back to token %zu of %zu; the prompt has %zu\n", to, live.size(), prompt.size());
            } else {
                for (auto& c : points) c.pos = 0;
                eng.reset_cache();
                if (match) fprintf(stderr, "[cache] the prompt leaves the live conversation at token %zu of %zu and there is no checkpoint before it: reading all %zu tokens\n",
                                   match, live.size(), prompt.size());
                return common;
            }
            eng.resume({ prompt.begin(), prompt.begin() + (ptrdiff_t)to });
            return common;
        }
    }
};
