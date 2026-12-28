// Checks that reusing a prompt gives exactly the logits of reading all of it.
// test_prefix_cache WEIGHTS [KV [VRAM_ROWS [DRAFTER [--gpu-checkpoints]]]] [--int8-passes N | --int8-prefill-only]
// Takes about 2 minutes on a GTX 1060 and writes ~3 GB to a temporary directory.
#include "n2_prefix_cache.h"
#include <fstream>

using Ids = std::vector<uint32_t>;
static int failed = 0;
static void check(bool ok, const std::string& what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); if (!ok) ++failed; }

// A read stopped before the first short draft window expires can become
// the prefix of a much shorter prompt. Target logits cannot detect stale draft rows.
static void check_draft_rows(Neutrino2Engine& e, const Ids& long_prompt, const std::filesystem::path& dir, CUdeviceptr arena) {
    // Stay strictly below the allocation, so offload cannot borrow wider staging buffers.
    int cut = 128;
    while (cut >= e.chunk_cap) cut /= 2;
    const Ids shorter(long_prompt.begin(), long_prompt.begin() + cut + 1);
    const int chunk = e.prefill_chunk;
    e.prefill_chunk = cut;
    auto state = [&] {
        std::vector<uint8_t> data;
        e.gpu.wait(e.gpu.stream, "read draft state");
        auto read = [&](CUdeviceptr src, size_t bytes) {
            size_t n = data.size();
            data.resize(n + bytes);
            e.gpu.cu.check(e.gpu.cu.cuMemcpyDtoH_v2(data.data() + n, src, bytes), "draft rows");
        };
        for (auto& l : e.draft.L) for (auto base : {l.k_ring, l.v_ring}) read(base, shorter.size() * 2048);
        read(e.draft.fin, e.HIDDEN * sizeof(float));
        return data;
    };
    e.prefill(shorter);
    const auto fresh = state();
    std::mt19937 rng(33);
    auto poison = [&] {
        for (auto& l : e.draft.L) for (auto base : {l.k_ring, l.v_ring})
            e.gpu.cu.check(e.gpu.cu.cuMemsetD8Async(base, 0x55, cut * 2048, e.gpu.stream), "poison draft rows");
    };
    auto retry = [&](PrefixCache& c, const char* label) {
        size_t hit = 0;
        TokenDecoder d(e, 0, 1, 0, rng, ~0u);
        c.start(d, shorter, 0, &hit);
        check(hit == (size_t)cut && state() == fresh, label);
    };
    for (bool disk : {false, true}) {
        e.reset_cache();
        poison();
        auto c = std::make_unique<PrefixCache>(e, 0);
        if (disk) {
            c->open(dir.string(), 1ull << 30);
            c->min_save = 1;
            c->prompt_end = long_prompt.size();
            // A periodic save is possible even with no cancellation callback.
            struct Stop {};
            ReadHooks hooks;
            hooks.progress = [&](size_t, double) { c->save_live(); throw Stop{}; };
            try { e.prefill(long_prompt, nullptr, false, nullptr, hooks); } catch (const Stop&) {}
            e.reset_cache();
            poison();
            c = std::make_unique<PrefixCache>(e, 0);
            c->open(dir.string(), 1ull << 30);
        } else {
            TokenDecoder interrupted(e, 0, 1, 0, rng, ~0u);
            auto t = c->start(interrupted, long_prompt, 0, nullptr, [&] { return e.pos < cut; });
            check(t == e.CANCELLED && e.pos == cut, "cancel after one prefill chunk");
        }
        retry(*c, disk ? "saved read restores all draft rows" : "cancelled read keeps all draft rows");
    }
    std::filesystem::remove_all(dir);

    // Simulate the ring overwrites of a much longer chat. Both the in-memory
    // checkpoint and the earlier state in its file must own their draft rows.
    e.reset_cache();
    {
        PrefixCache c(e, 1, arena);
        TokenDecoder d(e, 0, 1, 0, rng, ~0u);
        c.start(d, shorter, 0, nullptr);
        poison();
        c.open(dir.string(), 1ull << 30);
        c.min_save = 1;
        c.save_live();
        retry(c, "rewind restores all draft rows");
    }
    e.reset_cache();
    poison();
    {
        PrefixCache c(e, 0);
        c.open(dir.string(), 1ull << 30);
        retry(c, "rewind to an earlier file checkpoint restores all draft rows");
    }
    std::filesystem::remove_all(dir);
    e.prefill_chunk = 1;
    poison();
    e.prefill(shorter);
    check(state() == fresh, "tokenwise prefill commits every draft row");
    e.prefill_chunk = chunk;
    e.reset_cache();
}

int main(int argc, char** argv) {
    const bool mixed = argc > 2 && std::string(argv[argc - 1]) == "--int8-prefill-only";
    if (mixed) --argc;
    const char* int8_arg = mixed ? "48" : "0";
    if (argc > 2 && std::string(argv[argc - 2]) == "--int8-passes") { int8_arg = argv[argc - 1]; argc -= 2; }
    if (argc < 2) { fprintf(stderr, "usage: test_prefix_cache WEIGHTS [KV [VRAM_ROWS [DRAFTER [--gpu-checkpoints]]]] [--int8-passes N | --int8-prefill-only]\n"); return 2; }
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("n2_prefix_test_" + std::to_string(std::random_device{}()));
    try {
        KvMode kv = KV_Q8;
        if (argc > 2 && !parse_kv_mode(argv[2], kv)) throw std::runtime_error("unknown KV mode");
        const std::string drafter = argc > 4 ? argv[4] : "";
        Neutrino2Engine e;
        e.kv_vram_rows = argc > 3 ? atoi(argv[3]) : 0;
        e.int8_passes = Neutrino2Engine::parse_int8_passes(int8_arg);
        e.int8_prefill_only = mixed;
        if (!drafter.empty()) e.extra_reserve = Neutrino2Engine::draft_reserve(e.prefill_chunk);
        e.init(argv[1], 4096, kv, 0, 0, true);
        if (mixed) check(e.mixed_precision() && !e.cold_only(), "mixed prompt caching is enabled");
        if (e.int8_count()) printf("[int8] attention projections in the last %d of %d passes\n", e.int8_count(), e.NUM_PASSES);
        if (!drafter.empty()) e.load_drafter(drafter);
        const bool device = argc > 5 && std::string(argv[5]) == "--gpu-checkpoints";
        const auto arena = device ? e.gpu.alloc(3 * PrefixCache::checkpoint_bytes(e), "checkpoints") : 0;
        e.warm_up();
        if (e.draft_on && e.use_cuda_graphs && e.gpu.cu.has_graphs) {
            // A failed capture is also final. Either way, no first attempt in a request.
            for (const auto& slot : e.draft.step_graph) check(slot.owner != nullptr, "draft step warmed");
            if (e.use_single_token(0)) check(e.graph_spec[1].owner != nullptr, "single-token verification warmed");
            if (kv != KV_FP16) for (int n = 2; n <= std::min(e.SMALL_T, e.tail.vram_rows); ++n)
                check(e.graph_spec[n].owner != nullptr, "verification warmed for width " + std::to_string(n));
            check(!e.spec_pick && e.spec_buf.row == -1, "verification state reset");
        }
        // The text embedding table maps out-of-vocabulary IDs to token zero.
        // A picture without an album must instead fail, even in tokenwise prefill.
        bool rejected = false;
        try { e.forward_1tok(image::FIRST_ID, false); } catch (const std::logic_error&) { rejected = true; }
        check(rejected && e.kv_tokens.empty() && e.pos == 0, "one picture token cannot silently become text");
        size_t free0 = 0, free1 = 0, total = 0;
        e.gpu.cu.cuMemGetInfo_v2(&free0, &total);

        const auto pinned = e.gpu.host_pinned_allocated;
        std::mt19937 gen(7), rng(1);
        auto text = [&](size_t n) { Ids t(n); for (auto& x : t) x = 1000 + gen() % 30000; return t; };
        auto cat = [](Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const Ids sys = text(1100), chat1 = cat(sys, text(300)), chat2 = cat(sys, text(120));
        const Ids chat1b = cat(chat1, text(200)), other = text(1200);

        // An ID by itself says nothing about the picture in a new request.
        // Stop before reading embeddings so the test needs no vision model.
        {
            ReadHooks stop;
            stop.keep_going = [] { return false; };
            size_t reused = 1;
            if (mixed) {
                bool refused = false;
                try { e.resume({1000, image::FIRST_ID}); } catch (const std::logic_error&) { refused = true; }
                check(refused, "cannot restore a mixed history from IDs alone");
            } else e.resume({1000, image::FIRST_ID});
            e.prefill({1000, image::FIRST_ID, 1001}, nullptr, true, &reused, stop);
            check(!reused && e.kv_tokens.empty(), "direct prefill rejects unverified picture IDs");
        }

        if (e.draft_on) check_draft_rows(e, chat1b, dir / "draft", arena);
        std::map<const Ids*, std::vector<float>> fresh;
        for (const Ids* p : { &chat1, &chat1b, &chat2 }) { fresh[p].resize(e.VOCAB); e.prefill(*p, fresh[p].data()); }

        auto cache = std::make_unique<PrefixCache>(e, 3, arena);
        check(bool(cache->points[0].device) == device, "checkpoint storage");
        const uint32_t none = ~0u;
        // Reads p through the cache; `want` tokens should come from it. Then generates n tokens.
        auto run = [&](const Ids& p, size_t want, const std::string& what, int n = 0) {
            TokenDecoder dec(e, 1.0f, 0.95f, 64, rng, none);
            size_t reused = 0;
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t t = cache->start(dec, p, sys.size(), &reused);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto it = fresh.find(&p);
            // A successful GPU sample need not copy logits to the host.
            if (it != fresh.end()) e.read_head(dec.logits.data());
            const bool same = it == fresh.end() || memcmp(it->second.data(), dec.logits.data(), e.VOCAB * sizeof(float)) == 0;
            check(reused == want && same, what + ": " + std::to_string(reused) + " of " + std::to_string(p.size()) + " tokens reused" +
                  (reused == want ? "" : ", expected " + std::to_string(want)) + (same ? "" : ", WRONG LOGITS") + " (" + std::to_string(s).substr(0, 4) + " s)");
            for (int i = 0; i < n; ++i) t = dec.next(t, n - i);
        };
        printf("-- checkpoints in RAM\n");
        run(chat1, 0, "first prompt", 40);
        run(chat1b, chat1.size() - 1, "a follow-up without the generated reply", 5);
        run(chat1b, chat1b.size() - 1, "the same prompt again", 5);
        run(chat1, chat1.size() - 1, "back to the prompt before", 5);
        run(chat2, sys.size(), "a new chat with the same system message", 5);

        printf("-- files\n");
        cache->open(dir.string(), 4ull << 30);
        cache->min_save = 150;
        e.reset_cache();
        run(chat1, 0, "first prompt", 40);
        check(cache->store->entries.size() == 1, "the system message is in a file");
        const auto system_bytes = cache->store->total_bytes();
        run(other, 0, "an unrelated prompt", 5);
        check(cache->store->entries.size() == 3, "so is the first chat, and the other system message");
        run(chat1b, chat1.size() - 1, "back to the first chat", 40);
        cache->save_live();
        check(cache->store->entries.size() == 3, "saving it again replaces its older file");
        e.reset_cache();
        cache = std::make_unique<PrefixCache>(e, 3, arena);
        cache->open(dir.string(), 4ull << 30);
        run(chat2, sys.size(), "after a restart: a new chat", 5);
        run(chat1b, chat1b.size() - 1, "after a restart: the first chat");

        // Room for the system messages and one chat, but not for the one that is left as well.
        cache->open(dir.string(), cache->store->total_bytes() + system_bytes);
        cache->min_save = 150;
        const Ids more = text(1400);
        run(more, 0, "a third system message", 5);
        run(chat1b, chat1b.size() - 1, "the chat that is loaded is not deleted to save the one before it");

        for (const auto& f : fs::directory_iterator(dir)) {     // damage every file near its end
            std::fstream io(f.path(), std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(-1000, std::ios::end); io.put('x'); io.put('y');
        }
        e.reset_cache();
        run(chat1b, 0, "damaged files are not used");

        printf("-- interrupted read\n");
        e.reset_cache();
        cache = std::make_unique<PrefixCache>(e, 0);
        cache->open((dir / "progress").string(), 1ull << 30);
        // Force a save at each chunk boundary, then fail after the first chunk beyond the system prompt.
        cache->interval = 0;
        e.prefill_chunk = std::min(e.prefill_chunk, 256);
        const size_t at = sys.size() + Neutrino2Engine::next_chunk(sys.size(), chat1b.size() - sys.size(), e.prefill_chunk);
        bool threw = false;
        try {
            TokenDecoder dec(e, 0, 1, 0, rng, none);
            cache->start(dec, chat1b, sys.size(), nullptr, [&] {
                if (e.kv_tokens.size() >= at) throw std::runtime_error("interrupted");
                return true;
            });
        } catch (const std::runtime_error& ex) { threw = std::string(ex.what()) == "interrupted"; }
        auto& store = *cache->store;
        check(threw && store.entries.size() == 2 && store.entries.front()->tokens.size() == at,
              "only the system prompt and latest read checkpoint survive");
        uint64_t rows = 0;
        for (const auto& f : fs::directory_iterator(dir / "progress")) if (f.path().extension() == ".n2rows") rows += f.file_size();
        const size_t stride = 16 * (kv == KV_FP16 ? 2048 : kv == KV_Q8 ? 1056 : 544);
        check(rows == at * stride, "one copy of every row, including the unaligned system prompt");
        cache->interval = 25;
        e.kv_tokens.clear();       // DropCacheOnError, without restarting the process
        run(chat1b, at, "after an engine exception");
        for (const auto& file : store.entries)
            if (const auto* tail = file->find(StateStore::ROWS, (uint32_t)at)) fs::remove(store.row_path(tail->offset));
        e.reset_cache();
        run(chat1b, sys.size(), "a missing row block falls back to the system prompt");

        // The shared block straddles the VRAM limit when VRAM_ROWS is 1200. Stop inside it, then use that state.
        cache->min_save = 1;
        cache->save_live();
        const auto full = store.entries.front();
        const Ids cut(chat1.begin(), chat1.begin() + 1320);
        TokenDecoder shorter(e, 0, 1, 0, rng, none);
        cache->start(shorter, cut, sys.size(), nullptr);
        cache->save_live();
        // A disk-only retry point can leave the very last token in its own
        // block. Compare with the original block containing the cut.
        const StateStore::Section* whole = nullptr;
        for (const auto& s : full->sections) if (s.kind == StateStore::ROWS && s.index >= cut.size()) { whole = &s; break; }
        const auto* part = store.entries.front()->find(StateStore::ROWS, (uint32_t)cut.size());
        check(full->find(StateStore::ROWS, (uint32_t)chat1b.size()) && whole && whole->index > cut.size() &&
              part && whole->offset == part->offset && whole->hash == part->hash && whole->bytes == part->bytes,
              "cutting a block shares the original rows");
        e.reset_cache();
        run(chat1, cut.size(), "continuing from part of a block");
        cache->min_save = 1024;

        if (mixed) {
            const auto disk = (dir / "before-last").string();
            const auto last = chat1.size() - 1;
            e.reset_cache();
            PrefixCache only(e, 0);
            only.open(disk, 1ull << 30);
            only.interval = 1e6;
            size_t hit = 0;
            TokenDecoder stop(e, 0, 1, 0, rng, none);
            auto t = only.start(stop, chat1, 0, &hit, [&]{ return e.kv_tokens.size() < last; });
            check(t == e.CANCELLED && !hit && e.kv_tokens.size() == last && only.store->entries.empty(),
                  "cancel before P-1 hook with disk only");
            TokenDecoder live(e, 0, 1, 0, rng, none);
            t = only.start(live, chat1, 0, &hit);
            e.read_head(live.logits.data());
            check(hit == last && only.store->entries.size() == 1 &&
                  !memcmp(fresh.at(&chat1).data(), live.logits.data(), e.VOCAB * sizeof(float)),
                  "live P-1 retry saves disk point and matches cold logits");
            t = only.next(live, t, 8);
            only.finish(live, t, false);
            only.save_live();
            e.reset_cache();
            only.open(disk, 1ull << 30);
            TokenDecoder again(e, 0, 1, 0, rng, none);
            only.start(again, chat1, 0, &hit);
            e.read_head(again.logits.data());
            check(hit == last && !again.pending() && !memcmp(fresh.at(&chat1).data(), again.logits.data(), e.VOCAB * sizeof(float)),
                  "post-decode restart restores the cancelled P-1 checkpoint exactly");
        }

        printf("-- interrupted reply\n");
        const auto path = (dir / "reply").string();
        const Ids short_prompt = text(77);
        auto restart = [&] { e.reset_cache(); cache->open(path, 1ull << 30); };
        restart();
        size_t reused = 0;
        constexpr uint64_t key = 17;
        constexpr int length = 106;
        Ids chosen;
        auto rules = [&](TokenDecoder& dec) {
            chosen.clear();
            dec.chosen = [&](uint32_t t) { chosen.push_back(t); };
            dec.allowed = [&](uint32_t t) { return chosen.size() == 9 ? t == 51 : (t + chosen.size()) % 3 != 0; };
            dec.rep_penalty = 1.8f;
        };
        TokenDecoder baseline(e, 0.85f, 0.95f, 64, rng, none);
        rules(baseline);
        uint32_t cur = cache->start(baseline, short_prompt, 0, &reused, {}, key);
        size_t saved = 0;
        Ids expected{ cur };
        for (int i = 1; i < length; ++i) {
            if (i == 70) {
                check(!cache->store->total_bytes() && cache->work > 0, "short requests account for work without saving");
                cache->interval = 0;
            }
            cur = cache->next(baseline, cur, length - i);
            expected.push_back(cur);
            if (!saved && cache->unfinished) {
                saved = e.kv_tokens.size() - short_prompt.size() + 1;
                cache->interval = 25;
            }
        }
        check(saved > 64 && saved < length && chosen == expected, "checkpoint during an uninterrupted sampled reply");
        const auto expected_rng = rng;
        restart();
        Ids edited = short_prompt;
        ++edited.back();
        const std::vector<StateStore::Section> labels, other_picture = {{ StateStore::LABEL, 5, 0, 0, 123 }};
        const StateStore::Prefix incoming{ short_prompt, labels };
        check(cache->affinity(incoming, key) == short_prompt.size() &&
              cache->affinity(incoming, key + 1) < short_prompt.size() &&
              cache->affinity({ edited, labels }, key) < short_prompt.size() &&
              cache->affinity({ short_prompt, other_picture }, key) < short_prompt.size(),
              "only matching messages, pictures and reply parameters get full affinity");
        TokenDecoder edit(e, 0.85f, 0.95f, 64, rng, none);
        cache->start(edit, edited, 0, &reused, {}, key);
        check(!reused && !edit.pending() && !cache->store->entries.empty() && cache->store->entries[0]->unfinished(),
              "an edited prompt neither replays nor consumes");
        restart();
        TokenDecoder changed(e, 0.85f, 0.95f, 64, rng, none);
        cache->start(changed, short_prompt, 0, &reused, {}, key + 1);
        check(!reused && !changed.pending() && !cache->store->entries.empty() && cache->store->entries[0]->unfinished(),
              "different reply parameters neither replay nor consume");
        restart();
        rng.seed(92);
        TokenDecoder resumed(e, 0.85f, 0.95f, 64, rng, none);
        rules(resumed);
        cur = cache->start(resumed, short_prompt, 0, &reused, {}, key);
        check(reused == short_prompt.size() && resumed.pending() + 1 == saved, "same request resumes the whole saved reply");
        Ids got{ cur };
        for (int i = 1; i < length; ++i) {
            cur = cache->next(resumed, cur, length - i);
            got.push_back(cur);
        }
        check(got == expected && chosen == expected && rng == expected_rng && resumed.recent == baseline.recent,
              "tokens, rule transitions, RNG and repetition history match the uninterrupted run");
        check(cache->affinity(incoming, key) < short_prompt.size(), "a consumed reply loses full affinity");
        restart();
        TokenDecoder retry(e, 0.85f, 0.95f, 64, rng, none);
        cur = cache->start(retry, short_prompt, 0, &reused, {}, key);
        check(!reused && !retry.pending(), "a second crash cannot replay the same checkpoint again");
        cache->finish(retry, cur, true);
        restart();
        TokenDecoder stopped(e, 0.85f, 0.95f, 64, rng, none);
        const auto first = cache->start(stopped, short_prompt, 0, &reused, {}, key);
        check(reused == short_prompt.size() && first == cur, "shutdown saves even before the first interval");
        cache->interval = 0;
        cur = cache->next(stopped, first, 10);
        const bool pending = cache->unfinished && cache->unfinished->unfinished();
        cache->finish(stopped, cur, false);     // the client hung up
        cache->interval = 25;
        restart();
        TokenDecoder cancelled(e, 0.85f, 0.95f, 64, rng, none);
        cur = cache->start(cancelled, short_prompt, 0, &reused, {}, key);
        check(pending && !reused && !cancelled.pending(), "a client disconnect leaves no reply to resume");
        cache->finish(cancelled, cur, true);
        check(cache->affinity(incoming, key) == short_prompt.size(), "a new reply is eligible before reopening the store");
        std::string damaged_path;
        for (const auto& file : cache->store->entries) if (file->unfinished()) {
            const auto* meta = file->find(PrefixCache::REPLY, (uint32_t)short_prompt.size());
            if (!meta) continue;
            damaged_path = file->path;
            std::fstream io(file->path, std::ios::in | std::ios::out | std::ios::binary);
            const auto off = (std::streamoff)(meta->offset + meta->bytes - 1);
            io.seekg(off); const int digit = io.get();
            io.seekp(off); io.put(digit == '1' ? '2' : '1');
        }
        restart();
        check(cache->affinity(incoming, key) < short_prompt.size(), "damaged metadata cannot win a slot on restart");
        // Simulate a reply damaged after startup, when the in-memory hint still matches.
        for (const auto& file : cache->store->entries) if (file->unfinished()) file->reply_key = key;
        check(cache->affinity(incoming, key) == short_prompt.size(), "stale hint selects the slot");
        TokenDecoder damaged(e, 0.85f, 0.95f, 64, rng, none);
        cache->start(damaged, short_prompt, 0, &reused, {}, key);
        check(!damaged_path.empty() && !reused && !damaged.pending() && !fs::exists(damaged_path), "a damaged sampler state is discarded");
        check(e.gpu.sealed && pinned == e.gpu.host_pinned_allocated, "pinned memory is unchanged after warm-up");
        e.gpu.cu.cuMemGetInfo_v2(&free1, &total);
        check(free0 == free1, "VRAM use did not change (" + std::to_string(free1 >> 20) + " MiB free)");
    } catch (const std::exception& ex) { fprintf(stderr, "ERROR: %s\n", ex.what()); failed = 1; }
    std::error_code ec; fs::remove_all(dir, ec);
    printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
