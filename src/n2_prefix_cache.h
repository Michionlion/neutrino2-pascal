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
    enum Kind : uint32_t { CHAT, STATE, DRAFT, SHARED, READING, REPLY, PROMPT_ROWS };

    Neutrino2Engine& eng;
    std::vector<StateStore::Section> live_labels;
    StateStore::Prefix current() const {
        return {eng.kv_tokens, live_labels, eng.mixed_precision() ? eng.prompt_rows() : SIZE_MAX};
    }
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
        : eng(e), points(e.cold_only() ? 0 : (size_t)n_points), point_bytes(points.empty() ? 0 : checkpoint_bytes(e)) {
        for (auto& c : points) {
            if (arena) { c.device = arena; arena += point_bytes; }
            else c.data.assign(point_bytes, 1);        // touched now, so that RAM use does not grow later
        }
        eng.gpu.cu.check(eng.gpu.cu.cuStreamCreate(&copy, CU_STREAM_NON_BLOCKING), "cache stream");
    }
    ~PrefixCache() { if (copy) { eng.gpu.cu.cuStreamSynchronize(copy); eng.gpu.cu.cuStreamDestroy_v2(copy); } }
    // The upper word encodes the prompt pass count and whether reply precision differs.
    // The low word is reserved for layout, K/V format and the drafter.
    static constexpr uint64_t format_id(KvMode kv, bool draft, int int8_passes, bool prefill_only = false) {
        // Draft checkpoints now carry all three rings. The target-only layout is unchanged.
        const uint64_t layout = draft ? 3 : 2;
        // Mixed uses a new domain. All 49 existing uniform file identities are unchanged.
        return (uint64_t)prefill_only << 63 | (uint64_t)int8_passes << 32 |
               (layout * 1000 + (uint64_t)kv * 10 + (draft ? 1 : 0));
    }
    // Use the bytes the engine actually loaded. Reopening a path can identify
    // a replacement file, and sparse samples can miss a changed tensor.
    static uint64_t identity(KvMode kv, bool draft, int int8_passes, uint64_t weights, uint64_t drafter, bool prefill_only = false) {
        uint64_t id = format_id(kv, draft, int8_passes, prefill_only);
        auto mix = [&](uint64_t x) { id = (id ^ x) * 0x9E3779B97F4A7C15ULL; id ^= id >> 32; };
        // Vendor math functions round differently.
        if (POLARIS) mix(0x67667838303302ULL);  // gfx803, native FP32 MAC
        if (BLACKWELL) mix(0x736d31323001ULL);  // sm_120, do not assume identical math across GPU targets
        mix(weights);
        if (draft) mix(drafter);
        return id;
    }
    void open(const std::string& dir, uint64_t max_bytes) {
        if (eng.cold_only()) throw std::logic_error("cold prompts cannot open a cache");
        const uint64_t id = identity(eng.kv_mode, eng.draft_on, eng.int8_count(Neutrino2Engine::Phase::Prompt),
                                     eng.W.identity, eng.draft.identity, eng.mixed_precision());
        // Favour shared states even when the cache size has been reduced since the last start.
        store = std::make_unique<StateStore>(dir, id, max_bytes, [](const StateStore::Entry& e) { return e.find(SHARED, 0) != nullptr; },
                                             eng.mixed_precision() ? inspect<true> : inspect<false>);
        buf.resize(8u << 20);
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
        if (eng.cold_only()) return 0;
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
        if (eng.cold_only()) {
            ReadHooks hooks{};
            hooks.keep_going = keep_going;
            return dec.start(prompt, false, reused, hooks);
        }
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
            if (!read_reply(*store, *e, *meta, saved_key, next, rng)) { store->remove(e); continue; }
            e->reply_key = saved_key;
            if (saved_key != key) continue;
            // Claim before loading so a crash in the GPU or parser cannot keep replaying this reply.
            if (!store->consume(e) || !load_file(e, e->tokens.size(), true)) continue;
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
        const size_t first = Neutrino2Engine::next_chunk(0, last, step);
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
            if (pos == last) {
                // Without RAM checkpoints the last prompt snapshot must reach
                // disk before the zero-pass reply overwrites the sliding rings.
                // A cancelled prefill can be live at P-1 without ever
                // having run this hook. Only a matching file covers it.
                if (eng.mixed_precision() && points.empty() && store && pos + 1 >= min_save) {
                    const auto live = current();
                    const size_t bytes = checkpoint_bytes(eng);
                    const bool saved = std::any_of(store->entries.begin(), store->entries.end(), [&](const auto& file) {
                        const auto* s = file->find(STATE, (uint32_t)pos);
                        return s && s->bytes == bytes && live.common(file->prefix()) == pos;
                    });
                    if (!saved) save(CHAT);
                }
                return keep(pos, false);
            }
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
        } else store->retire(unfinished);
        unfinished.reset();
    }

    // Write the live conversation to a file if reading it again would take a while. covered: tokens that will not be lost.
    void save_live(size_t covered = 0) {
        if (store) store->retry();      // at shutdown there may be nothing to save
        const size_t end = std::min(prompt_end, eng.prompt_rows());
        if (!store || end < covered + min_save) return;
        for (const auto& e : store->entries)
            if (const size_t at = best_state(*e, e->prefix().common(current())); at + min_save > end) return;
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
    Spans rows(size_t a, size_t b, size_t skip = 0) const {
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
    void keep(size_t pos, bool shared, const StateStore::Entry* file = nullptr) {
        if (points.empty() || pos == 0) return;
        if (!file && eng.mixed_precision() && pos != eng.prompt_rows()) throw std::logic_error("checkpoint outside prompt");
        Checkpoint* to = nullptr;
        for (auto& c : points) if (c.pos == pos) to = &c;
        // restore() invalidates everything beyond the reusable prefix. An
        // existing point here is the one just restored, including its rings.
        if (to) {
            to->shared = shared; to->age = ++clock; to->work = work;
            return;
        }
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
        if (file) {
            // Only the ordinary prompt point is optional. A damaged one must
            // not replace the valid final state of a resumed request.
            if (!load(*file, file->find(STATE, (uint32_t)pos),
                      {{to->device, to->device ? nullptr : to->data.data(), point_bytes}})) return;
        } else if (to->device) copy_device(to->device, false);
        else {
            uint8_t* p = to->data.data();
            for (const auto& s : state(eng)) { read(s, 0, p, s.n); p += s.n; }
            sync();
        }
        to->pos = pos; to->shared = shared; to->age = ++clock; to->work = work;
    }

    static bool read_reply(StateStore& source, const StateStore::Entry& e, const StateStore::Section& meta,
                           uint64_t& key, uint32_t& next, std::mt19937& rng) {
        std::array<uint8_t, 16384> data;
        if (meta.bytes > data.size() || !source.load(e, meta, data.data(), data.size(), [](size_t) {})) return false;
        std::istringstream in(std::string((char*)data.data(), (size_t)meta.bytes));
        return (in >> key >> next >> rng) && next < Neutrino2Engine::VOCAB;
    }

    // Called before publishing any disk entry. A rename can retire a reply,
    // but only its checked header can say how its rows were computed.
    template<bool Mixed> static bool inspect(StateStore& source, StateStore::Entry& e) {
        const StateStore::Section* reply = nullptr;
        size_t end = 0;
        for (const auto& s : e.sections) {
            if (s.kind == PROMPT_ROWS && Mixed) {
                if (end || !s.index || s.bytes || s.index > e.tokens.size()) return false;
                end = s.index;
            }
            if (s.kind == REPLY) {
                if (Mixed && reply) return false;
                reply = &s;
            }
        }
        if (Mixed) {
            if (!end || !e.find(STATE, (uint32_t)e.tokens.size())) return false;
            if (reply ? reply->index != end : e.unfinished() || end != e.tokens.size()) return false;
            for (const auto& s : e.sections) if (s.kind == STATE &&
                (!s.index || (s.index > end && s.index != e.tokens.size()))) return false;
            e.transition = end;
        }
        // Slot selection must do no I/O. Recheck this hint on actual use.
        if (reply && e.unfinished()) {
            uint64_t key; uint32_t next; std::mt19937 rng;
            if (read_reply(source, e, *reply, key, next, rng)) e.reply_key = key;
        }
        return true;
    }

    void save_reply(TokenDecoder& dec, uint32_t cur) {
        // A speculative round has sampled one token past the committed K/V, even when several tokens still await delivery.
        std::ostringstream out;
        out << reply_key << ' ' << (dec.pending() ? dec.ahead.back() : cur) << ' ' << dec.rng;
        save(REPLY, out.str());
    }

    // Periodic saves need only the current state. A chat being put away also keeps the last prompt checkpoint.
    bool save(Kind kind, std::string reply = {}) {
        const auto t0 = std::chrono::steady_clock::now();
        eng.tail.sync();
        const bool mixed = eng.mixed_precision();
        const size_t prompt = eng.prompt_rows();
        if (mixed && (!prompt || (kind == REPLY && prompt != prompt_end)))
            throw std::logic_error("invalid precision boundary");
        Checkpoint* last = nullptr;
        if (kind == SHARED || kind == CHAT || (mixed && kind == REPLY)) for (auto& c : points)
            if (c.pos && c.pos < eng.kv_tokens.size() && c.pos <= prompt && c.shared == (kind == SHARED) &&
                (!last || c.pos > last->pos)) last = &c;
        // A completed mixed chat only needs the last pure prompt checkpoint.
        // Its global rows are still valid, but its recurrent state must be
        // taken from the saved point, never from the end of the reply.
        const bool trim = mixed && kind == CHAT && prompt < eng.kv_tokens.size();
        if (trim && !last) return false;
        std::vector<uint32_t> prefix;
        if (trim) prefix.assign(eng.kv_tokens.begin(), eng.kv_tokens.begin() + last->pos);
        const auto& toks = trim ? prefix : eng.kv_tokens;
        const size_t pos = toks.size();
        const size_t transition = mixed ? std::min(prompt, pos) : SIZE_MAX;
        auto secs = store->shared_rows(toks, live_labels, transition);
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
        if (last) add(STATE, last->pos, { { last->device, last->device ? nullptr : last->data.data(), point_bytes } });
        if (!trim) add(STATE, pos, state(eng));
        // The next ordinary prompt always consumes at least one fresh token.
        // Only a suspended reply can need the last drafter input in mixed mode.
        if (eng.draft_on && (!mixed || kind == REPLY)) add(DRAFT, 0, draft_input());
        if (mixed) add(PROMPT_ROWS, transition, {});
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
        }, replace, kind == REPLY, transition);
        if (!now) return false;
        if (last) last->work = 0;
        if (kind == REPLY) {
            now->reply_key = reply_key;
            unfinished = now;
        }
        for (const auto& e : std::vector(store->entries)) {
            if (e == now || e == store->in_use || e->unfinished() || e->find(SHARED, 0)) continue;
            // With --checkpoints 0, a live save at P (or a second
            // suspension) must not retire the only disk retry point at P-1.
            if (mixed && !last && prompt_end > 1 && (kind == REPLY || (kind == CHAT && pos == prompt_end)) &&
                e->find(STATE, (uint32_t)(prompt_end - 1))) continue;
            const size_t common = e->prefix().common(now->prefix());
            if ((kind == CHAT && common >= first_state(*e)) ||
                (kind == READING && common == e->tokens.size()) ||
                (kind == REPLY && e->find(REPLY, (uint32_t)prompt_end) && common >= prompt_end)) store->remove(e);
        }
        fprintf(stderr, "[cache] saved %zu tokens%s (%zu rows reused, %llu bytes written, %.2f s)\n", pos,
                kind == SHARED ? " shared" : kind == REPLY ? " mid-reply" : "", shared, (unsigned long long)(now->bytes + added), since(t0));
        return true;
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

    bool load_file(const StateStore::EntryPtr& file, size_t to, bool resuming = false) {
        if (eng.mixed_precision() && (!file->transition || file->transition > file->tokens.size() ||
            (resuming ? !file->find(REPLY, (uint32_t)file->transition) : to > file->transition)))
            throw std::logic_error("invalid request for mixed cache rows");
        const size_t kept = std::min(current().common(file->prefix()), to);
        store->touch(file);
        store->in_use = file;
        struct Clear { StateStore& s; ~Clear() { s.in_use.reset(); } } clear{ *store };
        save_live(kept);
        const auto t0 = std::chrono::steady_clock::now();
        eng.tail.sync(); sync();
        for (auto& c : points) if (c.pos > kept) c.pos = 0;
        eng.kv_tokens.clear();
        bool ok = load(*file, file->find(STATE, (uint32_t)to), state(eng));
        if (ok && eng.draft_on && (!eng.mixed_precision() || resuming))
            ok = load(*file, file->find(DRAFT, 0), draft_input());
        const size_t stride = bytes(rows(0, 1));
        size_t a = 0;
        for (const auto& s : file->sections) if (s.kind == StateStore::ROWS && ok && a < to) {
            const size_t b = std::min<size_t>(s.index, to);
            const size_t count = s.bytes / stride;
            if (b <= a || count < b - a || count > BLOCK || s.bytes % stride) { ok = false; break; }
            if (b > kept) ok = load(*file, &s, rows(a, b, count - (b - a)));
            a = b;
        }
        if (!ok || a != to) {
            fprintf(stderr, "[cache] dropped a file that cannot be read: %s\n", file->path.c_str());
            store->in_use.reset();
            store->remove(file);
            eng.reset_cache();
            return false;
        }
        eng.restore_history({ file->tokens.begin(), file->tokens.begin() + (ptrdiff_t)to }, std::min(to, file->transition));
        work = 0;
        // A second shutdown can replace the consumed file. Restore the
        // prompt checkpoint to an existing slot as well as the live rings.
        if (resuming && eng.mixed_precision() && file->transition > 1 && file->find(STATE, (uint32_t)file->transition - 1))
            keep(file->transition - 1, false, file.get());
        fprintf(stderr, "[cache] %zu tokens loaded from disk (%.1f s)\n", to, since(t0));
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
        for (;;) {
            const auto& live = eng.kv_tokens;
            for (auto& c : points) if (c.pos > live.size()) c.pos = 0;      // from before an error
            const auto [match, common, best, file_at, point, file, retry] = lookup(incoming);
            if (!file && !point && best == live.size()) return common;      // the prompt goes on where the cache ends

            if (file) {
                if (!load_file(file, file_at)) continue;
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
                fprintf(stderr, "[cache] back to token %zu of %zu; the prompt has %zu\n", to, live.size(), prompt.size());
            } else {
                work = 0;
                for (auto& c : points) c.pos = 0;
                if (match) fprintf(stderr, "[cache] the prompt leaves the live conversation at token %zu of %zu and there is no checkpoint before it: reading all %zu tokens\n",
                                   match, live.size(), prompt.size());
                // prefill() resets the device state for an empty history.
                // Discard the prefix here so it cannot be reused by ID alone.
                eng.kv_tokens.clear();
                return common;
            }
            eng.restore_history({ prompt.begin(), prompt.begin() + (ptrdiff_t)to }, to);
            return common;
        }
    }
};
