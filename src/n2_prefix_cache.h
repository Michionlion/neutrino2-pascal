// n2_prefix_cache.h - Prompts that were read before are not read again.
//
// The K/V of the global passes can be cut off at any token, because later rows do not change earlier ones. The short-conv states
// and the 1,024-token rings of the sliding-window passes cannot: they only exist for the last token. So a cache can go back to a
// token only where a checkpoint (a copy of those states) was made:
//  - In memory, at the end of the system messages and just before the last token of the last two prompts. They hold as long as the K/V
//    before them stays in place, and serve a new chat, a retry, an edited message, or a reply that comes back tokenized differently.
//  - On disk (--cache-dir), while reading or replying and before switching conversations. Checkpoints share the K/V on disk.
// Going on from a checkpoint gives exactly the logits that reading the whole prompt gives (src/test_prefix_cache.cpp).
#pragma once
#include "n2_engine.h"
#include "state_store.h"
#include <sstream>

struct PrefixCache {
    static constexpr int BLOCK = 1024;              // tokens per K/V section of a file
    static constexpr size_t MIN_GAIN = 256;         // tokens a file must save over what is in memory to be worth loading
    enum Kind : uint32_t { CHAT, STATE, DRAFT, SHARED, READING, REPLY };

    Neutrino2Engine& eng;
    std::vector<StateStore::Section> live_labels;
    StateStore::Prefix current() const { return {eng.kv_tokens, live_labels}; }
    std::unique_ptr<StateStore> store;
    size_t min_save = 1024;                         // tokens whose reading is worth a file (about 5 s on a GTX 1060)
    std::vector<uint8_t> buf;                       // file <-> GPU

    struct Checkpoint {
        size_t pos = 0;               // 0 = unused
        bool shared = false;
        uint64_t age = 0;
        double work = 0;
        std::vector<uint8_t> data;
        CUdeviceptr device = 0;       // optional slice of a fixed, session-owned arena
    };
    std::vector<Checkpoint> points;
    const size_t point_bytes;
    uint64_t clock = 0;
    CUstream copy = nullptr;                        // reads K/V while the engine's own stream is busy
    size_t prompt_end = 0;                          // tokens of the live conversation that came from a prompt, not from the model
    double interval = 25, work = 0;                 // seconds, leaving room for a last chunk and the save itself
    uint64_t reply_key = 0;
    StateStore::EntryPtr unfinished;

    static size_t checkpoint_bytes(const Neutrino2Engine& e) { return bytes(state(e)); }

    PrefixCache(Neutrino2Engine& e, int n_points, CUdeviceptr arena = 0)
        : eng(e), points((size_t)n_points), point_bytes(n_points ? checkpoint_bytes(e) : 0) {
        for (auto& c : points) {
            if (arena) { c.device = arena; arena += point_bytes; }
            else c.data.assign(point_bytes, 1);        // touched now, so that RAM use does not grow later
        }
        eng.gpu.cu.check(eng.gpu.cu.cuStreamCreate(&copy, CU_STREAM_NON_BLOCKING), "cache stream");
    }
    ~PrefixCache() { if (copy) { eng.gpu.cu.cuStreamSynchronize(copy); eng.gpu.cu.cuStreamDestroy_v2(copy); } }
    // Layout, K/V format and drafter in the low word. The number of INT8 passes has the upper word to itself: added to the low
    // one, a change of both could cancel out. Nothing changes while it is 0.
    static constexpr uint64_t format_id(KvMode kv, bool draft, int int8_passes) {
        // Draft checkpoints now carry all three rings. The target-only layout is unchanged.
        const uint64_t layout = draft ? 3 : 2;
        return (uint64_t)int8_passes << 32 | (layout * 1000 + (uint64_t)kv * 10 + (draft ? 1 : 0));
    }
    // Use the bytes the engine actually loaded. Reopening a path can identify
    // a replacement file, and sparse samples can miss a changed tensor.
    static uint64_t identity(KvMode kv, bool draft, int int8_passes, uint64_t weights, uint64_t drafter) {
        uint64_t id = format_id(kv, draft, int8_passes);
        auto mix = [&](uint64_t x) { id = (id ^ x) * 0x9E3779B97F4A7C15ULL; id ^= id >> 32; };
        // Vendor math functions round differently.
        if (POLARIS) mix(0x67667838303302ULL);  // gfx803, native FP32 MAC
        if (BLACKWELL) mix(AMPERE ? 0x736d383601ULL : 0x736d31323001ULL);  // sm_86 or sm_120, do not assume identical math across GPU targets
        mix(weights);
        if (draft) mix(drafter);
        return id;
    }
    void open(const std::string& dir, uint64_t max_bytes) {
        const uint64_t id = identity(eng.kv_mode, eng.draft_on, eng.int8_count(), eng.W.identity, eng.draft.identity);
        // Favour shared states even when the cache size has been reduced since the last start.
        store = std::make_unique<StateStore>(dir, id, max_bytes, [](const StateStore::Entry& e) { return e.find(SHARED, 0) != nullptr; });
        buf.resize(8u << 20);
        // Read only the small reply metadata here. Slot selection runs with
        // the queue locked and must never open files or wait for the GPU.
        for (const auto& e : store->entries) if (e->unfinished()) {
            for (const auto& s : e->sections) if (s.kind == REPLY) {
                uint64_t key; uint32_t next; std::mt19937 rng;
                if (read_reply(*e, s, key, next, rng)) e->reply_key = key;
                break;
            }
        }
    }

    static std::vector<StateStore::Section> picture_labels(const std::vector<uint32_t>& prompt, image::Album* album) {
        // Picture IDs locate embeddings in one request. Different pictures can
        // have the same 32-bit IDs in two albums, even with different encoders.
        std::vector<StateStore::Section> labels;
        if (album && !album->pictures.empty()) {
            for (size_t i = 0; i < prompt.size();) {
                if (prompt[i] < image::FIRST_ID) { ++i; continue; }
                const auto& p = album->of(prompt[i]);
                labels.push_back({StateStore::LABEL, (uint32_t)i, 0, 0, p.digest});
                i += p.tokens();
            }
        }
        return labels;
    }

    // Called on idle sessions only. Consult in-memory metadata, never the disk.
    // Do not claim credit for common tokens without a restorable checkpoint.
    size_t affinity(StateStore::Prefix incoming, uint64_t key) const {
        auto choice = lookup(incoming, key);
        if (choice.retry) return incoming.tokens.size();
        if (choice.file) return choice.file_at;
        // Two chats often have only the system message in common. Taking the other one's slot for that would drop
        // its longer prompt, turn after turn, while another slot stays idle.
        return choice.best < std::min(prompt_end, eng.kv_tokens.size()) / 2 ? 0 : choice.best;
    }

    // Like TokenDecoder::start(), from the best state there is. system_end: tokens of the prompt up to the first non-system message.
    uint32_t start(TokenDecoder& dec, const std::vector<uint32_t>& prompt, size_t system_end, size_t* reused,
                   const std::function<bool()>& keep_going = {}, uint64_t key = 0) {
        unfinished.reset();
        reply_key = key;
        auto labels = picture_labels(prompt, eng.album);
        const StateStore::Prefix incoming{prompt, labels};
        if (eng.kv_tokens.empty()) work = 0;   // a follow-up may continue a long read made up of short requests
        if (store) for (const auto& e : std::vector(store->entries)) {
            if (!e->unfinished() || e->tokens.size() >= (size_t)eng.max_seq || e->prefix().common(incoming) != prompt.size()) continue;
            const auto* meta = e->find(REPLY, (uint32_t)prompt.size());
            if (!meta) continue;
            // Revalidate on use even if the slot was selected by its reply key.
            uint64_t saved_key; uint32_t next; std::mt19937 rng;
            if (!read_reply(*e, *meta, saved_key, next, rng)) { store->remove(e); continue; }
            e->reply_key = saved_key;
            if (saved_key != key) continue;
            // Claim before loading so a crash in the GPU or parser cannot keep replaying this reply.
            if (!store->consume(e) || !load_file(e, e->tokens.size(), current().common(e->prefix()))) continue;
            store->publish();             // the claimed file is now an ordinary prefix
            live_labels = std::move(labels);
            prompt_end = prompt.size();
            if (reused) *reused = prompt_end;
            dec.rng = rng;
            fprintf(stderr, "[cache] resuming at %zu prompt and %zu reply tokens\n", prompt_end, e->tokens.size() - prompt_end + 1);
            return dec.resume(prompt_end, next);
        }
        const size_t common = restore(incoming);
        if (store) for (const auto& e : std::vector(store->entries))       // a long chat uses its system message all the time
            if (e->find(SHARED, 0) && e->prefix().common(incoming) == e->tokens.size()) store->touch(e);
        live_labels = std::move(labels);
        const size_t from = eng.kv_tokens.size(), last = prompt.size() - 1;
        if (system_end <= from || system_end > last) system_end = 0;
        // Where an earlier prompt with the same beginning went another way, a third one may do so too.
        const size_t fork = common > from + MIN_GAIN && common < last && common != system_end ? common : 0;
        // A fresh prompt can keep the system message without splitting a
        // batch. Reserve the first empty point, leaving one for the retry.
        const size_t step = (size_t)std::max(1, std::min(eng.chunk_cap, eng.prefill_chunk));
        const size_t first = eng.prefill_size(0, last, step);
        const bool capture = BLACKWELL && !store && !from && !fork && !eng.tail.on() && system_end >= 3 &&
                             system_end < first && first > (size_t)eng.small_t && first <= Neutrino2Engine::SLIDING_WINDOW &&
                             points.size() >= 2 && points[0].device && !points[0].pos;
        ReadHooks hooks{ keep_going, { capture ? 0 : system_end, fork, last }, [&](size_t pos) {
            if (capture && pos == system_end) {
                auto& c = points[0];
                // The engine wrote the target state during the chunk. The
                // drafter appends its K/V rings only at the end of it.
                if (eng.draft_on) {
                    CUdeviceptr dst = c.device;
                    for (const auto& s : state(eng)) {
                        if (s.dev != eng.checkpoint_state) {
                            const size_t n = std::min(s.n, pos * 2048);
                            eng.gpu.cu.check(eng.gpu.cu.cuMemcpyDtoDAsync_v2(dst, s.dev, n, eng.gpu.stream), "system draft K/V");
                        }
                        dst += s.n;
                    }
                }
                c.pos = pos; c.shared = true; c.age = ++clock; c.work = work;
                return;
            }
            if (pos == last) { keep(pos, false); return; }
            const bool more = pos < std::max(system_end, fork) && !points.empty();     // one file for both
            if (more || !store || pos < min_save || !save(SHARED)) keep(pos, true);
        }, {} };
        // Without a destination for a checkpoint there is no reason to split
        // a short prompt into a system pass, a user pass and one last token.
        if (points.empty() && !store) hooks.marks.clear();
        if (capture) hooks.initial = { points[0].device, (int)system_end };
        hooks.pictures_checked = from;
        if (store) hooks.progress = [&](size_t pos, double seconds) {
            work += seconds;
            if (work >= interval && pos < prompt.size() && pos != std::max(system_end, fork)) save(READING);
        };
        prompt_end = prompt.size();
        return dec.start(prompt, true, reused, hooks);
    }

    uint32_t next(TokenDecoder& dec, uint32_t cur, int budget) {
        if (!store || dec.pending()) return dec.next(cur, budget);
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t t = dec.next(cur, budget);
        work += since(t0);
        if (work >= interval) save_reply(dec, t);
        return t;
    }

    // A shutdown leaves the reply resumable. Completion or a client disconnect retires it.
    void finish(TokenDecoder& dec, uint32_t cur, bool shutdown) {
        if (!store) return;
        if (shutdown) {
            if (work > 0 && !dec.replay) save_reply(dec, cur);
        } else if (unfinished) {
            store->retire(unfinished);
            store->publish();
        }
        unfinished.reset();
    }

    // Write the live conversation to a file if reading it again would take a while. covered: tokens that will not be lost.
    void save_live(size_t covered = 0, bool for_peer = false) {
        if (store) store->retry();      // at shutdown there may be nothing to save
        const auto& live = eng.kv_tokens;
        const size_t end = std::min(prompt_end, live.size());
        if (!store || end < covered + min_save) return;
        // Borrowing skips the shared fork we would otherwise capture while
        // reading. A mid-reply save or a cancelled follow-up can be too
        // late to restore the last completed prompt that CHAT would keep.
        const auto* retry = for_peer ? latest_point(false) : nullptr;
        const size_t limit = retry ? retry->pos : live.size();
        for (const auto& e : store->entries)
            if (best_state(*e, std::min(limit, e->prefix().common(current()))) + min_save > end) return;
        save(CHAT);
    }

private:
    struct Span { CUdeviceptr dev; uint8_t* host; size_t n; };          // in VRAM or, for the K/V beyond it, in RAM
    using Spans = std::vector<Span>;
    static size_t bytes(const Spans& s) { size_t n = 0; for (const auto& x : s) n += x.n; return n; }
    static size_t best_state(const StateStore::Entry& e, size_t limit) {
        size_t at = 0; for (const auto& s : e.sections) if (s.kind == STATE && s.index <= limit) at = std::max<size_t>(at, s.index); return at;
    }
    static size_t first_state(const StateStore::Entry& e) {
        size_t at = e.tokens.size(); for (const auto& s : e.sections) if (s.kind == STATE) at = std::min<size_t>(at, s.index); return at;
    }

    // What a checkpoint consists of.
    static Spans state(const Neutrino2Engine& eng) {
        Spans s;
        if (eng.checkpoint_state) s.push_back({ eng.checkpoint_state, nullptr, eng.checkpoint_size });
        else for (const auto& kv : eng.passes) {
            for (CUdeviceptr d : { kv.k_sconv, kv.v_sconv }) s.push_back({ d, nullptr, 1024 * 3 * sizeof(float) });
            for (CUdeviceptr d : { kv.o_sconv, kv.mlp_sconv }) s.push_back({ d, nullptr, 2304 * 3 * sizeof(float) });
            if (!kv.is_sliding) continue;
            for (CUdeviceptr d : { kv.k_cache, kv.v_cache }) s.push_back({ d, nullptr, (size_t)kv.cap * row_bytes(kv) });
            if (kv.mode != KV_FP16) for (CUdeviceptr d : { kv.k_sc, kv.v_sc }) s.push_back({ d, nullptr, (size_t)kv.cap * 32 });
        }
        // Any ring can wrap between a checkpoint and a rewind, including the 8192-row layer.
        if (eng.draft_on) for (const auto& l : eng.draft.L)
            for (CUdeviceptr d : { l.k_ring, l.v_ring }) s.push_back({ d, nullptr, (size_t)l.cap * 2048 });
        return s;
    }
    // Only a suspended reply needs the final draft input. A prefix always reads at least one new token.
    Spans draft_input() const { return { { eng.draft.fin, nullptr, Neutrino2Engine::HIDDEN * sizeof(float) } }; }
    static size_t row_bytes(const PassKvState& kv) { return kv.mode == KV_FP16 ? 2048 : kv.mode == KV_Q8 ? 1024 : 512; }
    // K/V of the global passes for positions [a, b).
    Spans rows(size_t a, size_t b, size_t skip = 0, size_t leading = 0) const {
        Spans s;
        for (int p = 0; p < Neutrino2Engine::NUM_PASSES; ++p) {
            const auto& kv = eng.passes[p];
            if (kv.is_sliding) continue;
            const CUdeviceptr base[4] = { kv.k_cache, kv.v_cache, kv.k_sc, kv.v_sc };
            const size_t split = std::clamp((size_t)kv.cap, a, b);
            for (int i = 0; i < (kv.mode == KV_FP16 ? 2 : 4); ++i) {
                const size_t w = i < 2 ? row_bytes(kv) : 32;
                if (leading) s.push_back({ 0, nullptr, leading * w }); // verify the whole block, keep the local prefix
                if (a < split) s.push_back({ base[i] + a * w, nullptr, (split - a) * w });
                if (split < b) s.push_back({ 0, eng.tail.at(p / 6, i, (int)split), (b - split) * w });
                if (skip) s.push_back({ 0, nullptr, skip * w });     // the unused end of a shared block
            }
        }
        return s;
    }

    void sync(CUstream s = nullptr) { eng.gpu.cu.check(eng.gpu.cu.cuStreamSynchronize(s ? s : eng.gpu.stream), "checkpoint"); }
    void read(const Span& s, size_t at, void* to, size_t n, CUstream stream = nullptr) {
        if (s.host) memcpy(to, s.host + at, n);
        else eng.gpu.cu.check(eng.gpu.cu.cuMemcpyDtoHAsync_v2(to, s.dev + at, n, stream ? stream : eng.gpu.stream), "checkpoint read");
    }
    void write(const Span& s, size_t at, const void* from, size_t n) {
        if (s.host) memcpy(s.host + at, from, n);
        else if (s.dev) eng.gpu.cu.check(eng.gpu.cu.cuMemcpyHtoDAsync_v2(s.dev + at, from, n, eng.gpu.stream), "checkpoint write");
    }

    // Both directions use the session's stream. The next inference kernel and
    // any later disk save see the whole snapshot without staging it on the CPU.
    void copy_device(CUdeviceptr arena, bool restore) {
        for (const auto& s : state(eng)) {
            eng.gpu.cu.check(eng.gpu.cu.cuMemcpyDtoDAsync_v2(restore ? s.dev : arena, restore ? arena : s.dev,
                                                            s.n, eng.gpu.stream), "device checkpoint");
            arena += s.n;
        }
    }

    // Checkpoint in memory at the current position.
    const Checkpoint* keep(size_t pos, bool shared, bool temporary = false) {
        if (points.empty() || pos == 0) return nullptr;
        Checkpoint* to = nullptr;
        for (auto& c : points) if (c.pos == pos) to = &c;
        // restore() invalidates everything beyond the reusable prefix. An
        // existing point here is the one just restored, including its rings.
        if (to) {
            if (temporary) return to;
            to->shared = shared; to->age = ++clock; to->work = work;
            return to;
        }
        for (auto& c : points) if (!to && c.pos == 0) to = &c;
        // Cancellation can leave us without a new retry point. A speculative
        // backup may use a spare buffer, never evict a working checkpoint.
        if (!to && temporary) return nullptr;
        if (!to) {      // of several shared ones, the longest is the least common; otherwise the oldest prompt goes
            Checkpoint *deep = nullptr, *old = nullptr; int n_shared = 0;
            for (auto& c : points) {
                if (c.shared) { ++n_shared; if (!deep || c.pos > deep->pos) deep = &c; }
                else if (!old || c.age < old->age) old = &c;
            }
            to = n_shared > 1 || !old ? deep : old;
        }
        to->pos = 0;
        if (to->device) copy_device(to->device, false);
        else {
            uint8_t* p = to->data.data();
            for (const auto& s : state(eng)) { read(s, 0, p, s.n); p += s.n; }
            sync();
        }
        // A live backup is read only by restore() below. Leave its slot
        // free for the new prompt so the previous retry point survives.
        to->pos = temporary ? 0 : pos; to->shared = shared; to->age = ++clock; to->work = work;
        return to;
    }

    bool read_reply(const StateStore::Entry& e, const StateStore::Section& meta,
                    uint64_t& key, uint32_t& next, std::mt19937& rng) {
        if (meta.bytes > 16384 || !store->load(e, meta, buf.data(), buf.size(), [](size_t) {})) return false;
        std::istringstream in(std::string((char*)buf.data(), (size_t)meta.bytes));
        return (in >> key >> next >> rng) && next < eng.VOCAB;
    }

    void save_reply(TokenDecoder& dec, uint32_t cur) {
        // A speculative round has sampled one token past the committed K/V, even when several tokens still await delivery.
        std::ostringstream out;
        out << reply_key << ' ' << (dec.pending() ? dec.ahead.back() : cur) << ' ' << dec.rng;
        save(REPLY, out.str());
    }

    Checkpoint* latest_point(bool shared) {
        Checkpoint* last = nullptr;
        for (auto& c : points)
            if (c.pos && c.pos < eng.kv_tokens.size() && c.shared == shared && (!last || c.pos > last->pos)) last = &c;
        return last;
    }

    // Periodic saves need only the current state. A chat being put away also keeps the last prompt checkpoint.
    bool save(Kind kind, std::string reply = {}) {
        const auto t0 = std::chrono::steady_clock::now();
        eng.tail.sync();
        const auto& toks = eng.kv_tokens;
        const size_t pos = toks.size();
        auto secs = store->shared_rows(toks, live_labels);
        const size_t shared = secs.empty() ? 0 : secs.back().index;
        std::vector<Spans> from(secs.size());
        auto add = [&](uint32_t k, size_t index, Spans s) {
            secs.push_back({ k, (uint32_t)index, bytes(s) });
            from.push_back(std::move(s));
        };
        // K/V first: up to the start of the last chunk it is final, so it can be written while the GPU still works on that chunk.
        uint64_t added = 0;
        size_t settled = secs.size();               // sections before this one are
        for (size_t a = shared; a < pos; a += BLOCK) {
            const size_t b = std::min(pos, a + BLOCK);
            add(StateStore::ROWS, b, rows(a, b));
            added += secs.back().bytes;
            if (b <= (size_t)eng.last_start) settled = secs.size();
        }
        StateStore::EntryPtr replace;
        if (kind == REPLY) {
            replace = unfinished;
            add(REPLY, prompt_end, { { 0, (uint8_t*)reply.data(), reply.size() } });
        } else {
            for (const auto& e : store->entries)
                if (e != store->in_use && e->find(READING, 0) && e->prefix().common(current()) == e->tokens.size()) { replace = e; break; }
            if (kind != CHAT) add(kind, 0, {});
        }
        auto* last = kind == SHARED || kind == CHAT ? latest_point(kind == SHARED) : nullptr;
        if (last) add(STATE, last->pos, { { last->device, last->device ? nullptr : last->data.data(), point_bytes } });
        add(STATE, pos, state(eng));
        if (eng.draft_on) add(DRAFT, 0, draft_input());
        for (const auto& label : live_labels) if (label.index < pos) secs.push_back(label);
        work = 0;      // don't try on every token when the disk is full
        eng.wait_embed();                           // the last chunk has begun, so those before it are done
        const auto now = store->save(toks, secs, [&](size_t i, const StateStore::Put& put) {
            const CUstream stream = i < settled ? copy : eng.gpu.stream;
            if (i == settled) sync();
            if (from[i].size() == 1 && from[i][0].host) return put(from[i][0].host, from[i][0].n);
            size_t used = 0;
            auto flush = [&] { sync(stream); put(buf.data(), used); used = 0; };
            for (const auto& s : from[i]) for (size_t at = 0; at < s.n;) {
                const size_t n = std::min(s.n - at, buf.size() - used);
                read(s, at, buf.data() + used, n, stream); at += n; used += n;
                if (used == buf.size()) flush();
            }
            if (used) flush();
        }, replace, kind == REPLY);
        if (!now) { store->publish(); return false; }
        if (last) last->work = 0;
        if (kind == REPLY) {
            now->reply_key = reply_key;
            unfinished = now;
        }
        for (const auto& e : std::vector(store->entries)) {
            if (e == now || e == store->in_use || e->unfinished() || e->find(SHARED, 0)) continue;
            const size_t common = e->prefix().common(current());
            if ((kind == CHAT && common >= first_state(*e)) ||
                (kind == READING && common == e->tokens.size()) ||
                (kind == REPLY && e->find(REPLY, (uint32_t)prompt_end) && common >= prompt_end)) store->remove(e);
        }
        store->publish();
        fprintf(stderr, "[cache] saved %zu tokens%s (%zu rows reused, %llu bytes written, %.2f s)\n", pos,
                kind == SHARED ? " shared" : kind == REPLY ? " mid-reply" : "", shared, (unsigned long long)(now->bytes + added), since(t0));
        return true;
    }
    static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

    bool load(const StateStore::Entry& e, const StateStore::Section* sec, const Spans& to, const StateStore* peer) {
        if (!sec || sec->bytes != bytes(to)) return false;
        size_t i = 0, at = 0;
        const auto& source = peer ? *peer : *store;
        return source.load(e, *sec, buf.data(), buf.size(), [&](size_t n) {
            for (size_t used = 0; used < n;) {
                const size_t k = std::min(n - used, to[i].n - at);
                write(to[i], at, buf.data() + used, k); used += k; at += k;
                if (at == to[i].n) { ++i; at = 0; }
            }
            sync();         // the buffer is filled again next
        }, peer != nullptr);
    }

    // The matching K/V rows survive even if a preceding peer read reset the rings.
    bool load_file(const StateStore::EntryPtr& file, size_t to, size_t matched,
                   const StateStore* peer = nullptr, size_t fallback = 0) {
        const size_t kept = std::min(matched, to);
        if (!peer) {
            store->touch(file);
            store->in_use = file;
        }
        struct Clear { StateStore& s; ~Clear() { s.in_use.reset(); } } clear{ *store };
        // Matching global rows need not have a rewind point at their end.
        // Before borrowing, save the old chat just as a local rewind would.
        save_live(peer ? fallback : kept, peer != nullptr);
        const auto t0 = std::chrono::steady_clock::now();
        eng.tail.sync(); sync();
        for (auto& c : points) if (c.pos > kept) c.pos = 0;
        eng.kv_tokens.clear();
        bool ok = load(*file, file->find(STATE, (uint32_t)to), state(eng), peer);
        if (ok && eng.draft_on) ok = load(*file, file->find(DRAFT, 0), draft_input(), peer);
        const size_t stride = bytes(rows(0, 1));
        size_t a = 0;
        for (const auto& s : file->sections) if (s.kind == StateStore::ROWS && ok && a < to) {
            const size_t b = std::min<size_t>(s.index, to);
            const size_t count = s.bytes / stride;
            if (b <= a || count < b - a || count > BLOCK || s.bytes % stride) { ok = false; break; }
            if (b > kept) {
                const size_t start = peer ? std::max(a, kept) : a;
                ok = load(*file, &s, rows(start, b, count - (b - a), start - a), peer);
            }
            a = b;
        }
        if (!ok || a != to) {
            if (!peer) {
                fprintf(stderr, "[cache] dropped a file that cannot be read: %s\n", file->path.c_str());
                store->in_use.reset();
                store->remove(file);
                store->publish();
            } else fprintf(stderr, "[cache] peer checkpoint unavailable, retrying locally\n");
            eng.reset_cache();
            return false;
        }
        eng.resume({ file->tokens.begin(), file->tokens.begin() + (ptrdiff_t)to });
        work = 0;
        fprintf(stderr, "[cache] %zu tokens loaded from disk%s (%.1f s)\n", to, peer ? " from another slot" : "", since(t0));
        return true;
    }

    struct Choice {
        size_t match, common, best, file_at = 0;
        const Checkpoint* point = nullptr;
        StateStore::EntryPtr file;
        bool retry = false;
    };
    Choice lookup(StateStore::Prefix incoming, std::optional<uint64_t> key = {}) const {
        const size_t match = current().common(incoming), limit = incoming.tokens.size() - 1;
        Choice r{match, match, eng.kv_tokens.size() == match && match <= limit ? match : 0};
        for (const auto& c : points) if (c.pos > r.best && c.pos <= std::min(match, limit)) { r.best = c.pos; r.point = &c; }
        if (store) for (const auto& e : store->entries) {
            if (e->tokens.size() > (size_t)eng.max_seq) continue;
            const size_t m = e->prefix().common(incoming), at = best_state(*e, std::min(m, limit));
            if (key && e->reply_key == key && m == incoming.tokens.size() && e->tokens.size() < (size_t)eng.max_seq &&
                e->unfinished() && e->find(REPLY, (uint32_t)m)) r.retry = true;
            r.common = std::max(r.common, m);
            if (at > r.file_at) { r.file_at = at; r.file = e; }
        }
        if (r.best && r.file_at < r.best + MIN_GAIN) r.file = nullptr;
        return r;
    }

    // Bring the engine to the longest beginning of the prompt for which there is a state. At least one token is left to read.
    // Returns how much of the prompt has been seen before, state or not.
    size_t restore(StateStore::Prefix incoming) {
        const auto& prompt = incoming.tokens;
        bool tried_peer = false;
        for (;;) {
            // A failed disk read clears the engine's token vector. Keep the
            // original length for the fallback decision and its diagnostics.
            const size_t live = eng.kv_tokens.size();
            for (auto& c : points) if (c.pos > live) c.pos = 0;      // from before an error
            auto [match, common, best, file_at, point, file, retry] = lookup(incoming);
            // A queued chat may get the other slot a moment before its own
            // becomes free. Borrow a saved prefix without delaying admission.
            // The owner can evict it at any time, so try just once.
            const size_t need = std::max(best, file_at) + min_save;
            if (!tried_peer && store && !store->peers.empty() && prompt.size() > need) {
                const StateStore* source = nullptr;
                StateStore::EntryPtr other;
                size_t at = 0;
                for (auto* peer : store->peers) for (const auto& e : peer->snapshot()) {
                    if (e->tokens.size() < need || e->tokens.size() > (size_t)eng.max_seq) continue;
                    const auto n = best_state(*e, std::min(e->prefix().common(incoming), prompt.size() - 1));
                    if (n >= need && n > at) { source = peer; other = e; at = n; }
                }
                // An exact continuation may only exist in the live rings.
                if (other && best && !file && !point) point = keep(best, false, true);
                if (other && (file || point || !best)) {
                    tried_peer = true;
                    store->in_use = file;     // save_live must not evict our fallback
                    if (load_file(other, at, match, source, best)) return std::max(common, at);
                    // On failure the rings have been reset, but the rows up
                    // to the selected local point are still intact. Restore
                    // that point or file below before consulting live again.
                }
            }
            if (!file && !point && best == live) return common;      // the prompt goes on where the cache ends

            if (file) {
                if (!load_file(file, file_at, match)) continue;
                return common;
            }
            const size_t to = best;
            save_live(std::min(to, match));
            eng.tail.sync(); sync();
            if (point) {
                work = point->work;
                for (auto& c : points) if (c.pos > to) c.pos = 0;
                if (point->device) copy_device(point->device, true);
                else {
                    const uint8_t* p = point->data.data();
                    for (const auto& s : state(eng)) { write(s, 0, p, s.n); p += s.n; }
                    sync();
                }
                fprintf(stderr, "[cache] back to token %zu of %zu; the prompt has %zu\n", to, live, prompt.size());
            } else {
                work = 0;
                for (auto& c : points) c.pos = 0;
                if (match) fprintf(stderr, "[cache] the prompt leaves the live conversation at token %zu of %zu and there is no checkpoint before it: reading all %zu tokens\n",
                                   match, live, prompt.size());
                // prefill() resets the device state for an empty history.
                // Discard the prefix here so it cannot be reused by ID alone.
                eng.kv_tokens.clear();
                return common;
            }
            eng.resume({ prompt.begin(), prompt.begin() + (ptrdiff_t)to });
            return common;
        }
    }
};
