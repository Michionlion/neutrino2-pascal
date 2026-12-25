// Checks that reusing a prompt gives exactly the logits of reading all of it.
// Usage: test_prefix_cache WEIGHTS [KV [VRAM_ROWS [DRAFTER]]]   (about 1 minute on a GTX 1060; writes ~700 MB to a temporary directory)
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
        if (!drafter.empty()) e.extra_reserve = Neutrino2Engine::draft_reserve(256);
        e.init(argv[1], 4096, kv, 0, 0, true);
        if (!drafter.empty()) e.load_drafter(drafter);
        e.warm_up();
        size_t free0 = 0, free1 = 0, total = 0;
        e.gpu.cu.cuMemGetInfo_v2(&free0, &total);

        std::mt19937 gen(7), rng(1);
        auto text = [&](size_t n) { Ids t(n); for (auto& x : t) x = 1000 + gen() % 30000; return t; };
        auto cat = [](Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const Ids sys = text(1100), chat1 = cat(sys, text(300)), chat2 = cat(sys, text(120));
        const Ids chat1b = cat(chat1, text(200)), other = text(1200);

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
        cache->open(dir.string(), 4ull << 30, argv[1]);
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
        cache->open(dir.string(), 4ull << 30, argv[1]);
        run(chat2, sys.size(), "after a restart: a new chat", 5);
        run(chat1b, chat1b.size() - 1, "after a restart: the first chat");

        // Room for the system messages and one chat, but not for the one that is left as well.
        cache->open(dir.string(), 800'000'000, argv[1]);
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
        e.gpu.cu.cuMemGetInfo_v2(&free1, &total);
        check(free0 == free1, "VRAM use did not change (" + std::to_string(free1 >> 20) + " MiB free)");
    } catch (const std::exception& ex) { fprintf(stderr, "ERROR: %s\n", ex.what()); failed = 1; }
    std::error_code ec; fs::remove_all(dir, ec);
    printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
