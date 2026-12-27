// Checks that reusing a prompt gives exactly the logits of reading all of it.
// test_prefix_cache WEIGHTS [KV [VRAM_ROWS [DRAFTER]]]
// Takes about 2 minutes on a GTX 1060 and writes ~3 GB to a temporary directory.
#include "n2_prefix_cache.h"
#include <fstream>

using Ids = std::vector<uint32_t>;
static int failed = 0;
static void check(bool ok, const std::string& what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); if (!ok) ++failed; }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_prefix_cache WEIGHTS [KV [VRAM_ROWS [DRAFTER]]]\n"); return 2; }
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("n2_prefix_test_" + std::to_string(std::random_device{}()));
    try {
        KvMode kv = KV_Q8;
        if (argc > 2 && !parse_kv_mode(argv[2], kv)) throw std::runtime_error("unknown KV mode");
        const std::string drafter = argc > 4 ? argv[4] : "";
        Neutrino2Engine e;
        e.kv_vram_rows = argc > 3 ? atoi(argv[3]) : 0;
        if (!drafter.empty()) e.extra_reserve = Neutrino2Engine::draft_reserve(e.prefill_chunk);
        e.init(argv[1], 4096, kv, 0, 0, true);
        if (!drafter.empty()) e.load_drafter(drafter);
        e.warm_up();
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
            e.resume({1000, image::FIRST_ID});
            e.prefill({1000, image::FIRST_ID, 1001}, nullptr, true, &reused, stop);
            check(!reused && e.kv_tokens.empty(), "direct prefill rejects unverified picture IDs");
        }

        std::map<const Ids*, std::vector<float>> fresh;
        for (const Ids* p : { &chat1, &chat1b, &chat2 }) { fresh[p].resize(e.VOCAB); e.prefill(*p, fresh[p].data()); }

        auto cache = std::make_unique<PrefixCache>(e, 3);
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
        cache->open(dir.string(), 4ull << 30, argv[1], drafter);
        cache->min_save = 150;
        e.reset_cache();
        run(chat1, 0, "first prompt", 40);
        check(cache->store->entries.size() == 1, "the system message is in a file");
        run(other, 0, "an unrelated prompt", 5);
        check(cache->store->entries.size() == 3, "so is the first chat, and the other system message");
        run(chat1b, chat1.size() - 1, "back to the first chat", 40);
        cache->save_live();
        check(cache->store->entries.size() == 3, "saving it again replaces its older file");
        e.reset_cache();
        cache = std::make_unique<PrefixCache>(e, 3);
        cache->open(dir.string(), 4ull << 30, argv[1], drafter);
        run(chat2, sys.size(), "after a restart: a new chat", 5);
        run(chat1b, chat1b.size() - 1, "after a restart: the first chat");

        // Room for the system messages and one chat, but not for the one that is left as well.
        cache->open(dir.string(), 800'000'000, argv[1], drafter);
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
        cache->open((dir / "progress").string(), 1ull << 30, argv[1], drafter);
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
        const auto* whole = full->find(StateStore::ROWS, (uint32_t)chat1b.size());
        const auto* part = store.entries.front()->find(StateStore::ROWS, (uint32_t)cut.size());
        check(whole && part && whole->offset == part->offset, "cutting a block shares the original rows");
        e.reset_cache();
        run(chat1, cut.size(), "continuing from part of a block");
        cache->min_save = 1024;

        printf("-- interrupted reply\n");
        const auto path = (dir / "reply").string();
        const Ids short_prompt = text(77);
        auto restart = [&] { e.reset_cache(); cache->open(path, 1ull << 30, argv[1], drafter); };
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
