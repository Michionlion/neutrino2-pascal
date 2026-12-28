// First-chunk system checkpoints, cancellations, and exact retries. No disk cache.
// test_prompt_snapshot WEIGHTS KV [DRAFTER]
#include "n2_prefix_cache.h"

using Ids = std::vector<uint32_t>;
static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Compare the rows that can be read after restoring the checkpoint. A
// prefix ends before the first ring wrap, so later rows have no meaning.
static std::vector<uint8_t> state(Neutrino2Engine& e, int n) {
    std::vector<std::pair<CUdeviceptr, size_t>> spans;
    size_t total = 0;
    auto append = [&](CUdeviceptr p, size_t bytes) {
        spans.emplace_back(p, bytes);
        total += bytes;
    };
    for (const auto& kv : e.passes) {
        for (auto p : { kv.k_sconv, kv.v_sconv }) append(p, 1024 * 3 * sizeof(float));
        for (auto p : { kv.o_sconv, kv.mlp_sconv }) append(p, 2304 * 3 * sizeof(float));
        const size_t width = kv.mode == KV_FP16 ? 2048 : kv.mode == KV_Q8 ? 1024 : 512;
        for (auto p : { kv.k_cache, kv.v_cache }) append(p, n * width);
        if (kv.mode != KV_FP16) for (auto p : { kv.k_sc, kv.v_sc }) append(p, n * 32);
    }
    if (e.draft_on) for (const auto& l : e.draft.L)
        for (auto p : { l.k_ring, l.v_ring }) append(p, n * 2048);
    std::vector<uint8_t> out(total);
    size_t offset = 0;
    for (auto [p, bytes] : spans) {
        e.gpu.cu.check(e.gpu.cu.cuMemcpyDtoHAsync_v2(out.data() + offset, p, bytes, e.gpu.stream), "read state");
        offset += bytes;
    }
    e.gpu.wait(e.gpu.stream, "state copy");
    return out;
}

int main(int argc, char** argv) try {
    KvMode kv = KV_Q8;
    check((argc == 3 || argc == 4) && parse_kv_mode(argv[2], kv), "usage: test_prompt_snapshot WEIGHTS KV [DRAFTER]");
    if (!BLACKWELL) throw std::runtime_error("this test needs a Blackwell build");
    Neutrino2Engine e;
    e.prefill_chunk = 1024;
    if (argc == 4) e.extra_reserve = e.draft_reserve(e.prefill_chunk);
    e.init(argv[1], argc == 4 ? 10240 : 4096, kv, 0, 0, true);
    if (argc == 4) e.load_drafter(argv[3]);
    const auto arena = e.gpu.alloc(3 * PrefixCache::checkpoint_bytes(e), "snapshots");
    e.warm_up();
    std::mt19937 gen(15), rng(777);
    std::vector<float> a(e.VOCAB), b(e.VOCAB), got(e.VOCAB);
    struct Case { int prefix, length; };
    for (auto [n, length] : { Case{2, 61}, {3, 18}, {4, 29}, {6, 45}, {17, 69}, {128, 145},
                              {129, 301}, {511, 530}, {1023, 1025}, {1024, 1090}, {127, 2169} }) {
        printf("system %d / %d\n", n, length);
        fflush(stdout);
        Ids first(length);
        for (auto& t : first) t = 1000 + gen() % 30000;
        const Ids prefix(first.begin(), first.begin() + n);
        Ids other(prefix);
        for (int i = 0; i < 33; ++i) other.push_back(31000 + gen() % 30000);
        e.prefill(prefix);
        auto saved = state(e, n);
        e.prefill(first, a.data());
        e.prefill(other, b.data());
        e.reset_cache();
        e.fill_kv(0xA5);
        PrefixCache cache(e, 3, arena);
        auto run = [&](const Ids& prompt, size_t want, const std::vector<float>& ref) {
            TokenDecoder dec(e, 0, 1, 0, rng, ~0u);
            int chunks = 0;
            size_t reused = 0;
            const uint32_t t = cache.start(dec, prompt, n, &reused, [&] { ++chunks; return true; });
            check(reused == want, "unexpected reused length");
            check(e.read_head(got.data()) == t && !memcmp(got.data(), ref.data(), ref.size() * sizeof(float)),
                  "logits or argmax differ from full prefill");
            return chunks;
        };
        const int chunks = run(first, 0, a);
        if (n >= 3 && n < 1024) check(chunks == (length > 1025 ? 4 : 2), "unexpected split at system mark");
        check(run(first, length - 1, a) == 1, "retry needs more than one step");
        TokenDecoder stopped(e, 0, 1, 0, rng, ~0u);
        size_t reused = 0;
        check(cache.start(stopped, other, n, &reused, [] { return false; }) == e.CANCELLED &&
              reused == (size_t)n && e.kv_tokens == prefix, "cancel did not stop at the system boundary");
        check(state(e, n) == saved, "restored convolutions, K/V or draft rings differ");
        run(other, n, b);
        if (n == 17 || n == 128) {
            e.reset_cache();
            int calls = 0;
            PrefixCache interrupted(e, 2, arena);
            check(interrupted.start(stopped, first, n, &reused, [&] { return ++calls <= 1; }) == e.CANCELLED &&
                  e.pos == length - 1, "cancel during the initial prefill");
            // A 17-token system prefix alone should leave the 68-token slot available for
            // its original chat. A 128-token match out of 144 should attract the new chat.
            // Both checkpoints must still work when the request actually lands here.
            check(interrupted.affinity({first, {}}, 0) == (size_t)length - 1, "cancel lost affinity for the original request");
            check(interrupted.affinity({other, {}}, 0) == (n == 17 ? 0u : 128u), "wrong affinity for a shared system prefix");
            TokenDecoder retry(e, 0, 1, 0, rng, ~0u);
            interrupted.start(retry, other, n, &reused);
            e.read_head(got.data());
            check(reused == (size_t)n && !memcmp(got.data(), b.data(), b.size() * sizeof(float)), "retry after cancellation");
        }
    }
    if (e.draft_on) {
        // Actually overwrite the long draft ring, then revisit the first
        // system prefix. Cancellation can shorten the read to one chunk.
        e.prefill_chunk = 128;
        Ids prompt(9216);
        for (auto& t : prompt) t = 1000 + gen() % 30000;
        struct Read { int system, stop, follow; };
        for (auto [sys, stop, n] : { Read{0, 128, 128}, {29, 128, 128}, {29, 128, 29}, {0, 256, 256},
                                     {29, 256, 256}, {29, 256, 29}, {29, 9216, 29} }) {
            Ids shorter(prompt.begin(), prompt.begin() + n);
            shorter.push_back(44444);
            e.prefill(shorter, a.data());
            const auto want = state(e, n + 1);
            e.reset_cache();
            for (auto& l : e.draft.L) for (auto p : { l.k_ring, l.v_ring })
                e.gpu.cu.check(e.gpu.cu.cuMemsetD8Async(p, 0xA5, l.cap * 2048, e.gpu.stream), "poison draft rows");
            PrefixCache cache(e, 3, arena);
            TokenDecoder first(e, 0, 1, 0, rng, ~0u);
            auto t = cache.start(first, prompt, sys, nullptr, [&] { return e.pos < stop; });
            check(e.pos == stop && (t == e.CANCELLED) == (stop < (int)prompt.size()), "unexpected cutoff");
            size_t reused = 0;
            TokenDecoder retry(e, 0, 1, 0, rng, ~0u);
            t = cache.start(retry, shorter, sys, &reused);
            check(reused == (size_t)n && e.read_head(got.data()) == t && got == a, "shortened prompt logits");
            check(state(e, n + 1) == want, "shortened prompt state");
            printf("system %d stop %d follow %d reused %zu: exact logits and state\n", sys, stop, n + 1, reused);
        }
    }
    puts("PASS first prompt, replay, interrupted reads, full logits and restored state");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
