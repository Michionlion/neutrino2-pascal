#include "n2_engine.h"
#include "bpe_tokenizer.h"
#include "chat_format.h"
#include "state_store.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;
void expect(bool flag, const char *why) {
    if (!flag)
        throw std::runtime_error(why);
}
static int64_t now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}
#include "input.h"

int main(int argc, char **argv) try {
    if (argc < 5)
        throw std::runtime_error("read PUBLIC_TEXT CONTEXT OUTDIR LENGTHS...");
    const int context = std::stoi(argv[2]), chunk = std::stoi(getenv("CHUNK"));
    const Ids ids = benchmark_ids(argv[1], context);
    Neutrino2Engine e;
    init_engine(e, context, chunk, ids.size());
    std::array<uint32_t, 65> out{};
    std::vector<float> fp(e.VOCAB);
    uint32_t x = e.prefill({200002, 200004}, nullptr, false);
    for (int i = 0; i < 6; ++i)
        x = e.forward_1tok(x, true);
    for (int k = 4; k < argc; ++k) {
        const int n = std::stoi(argv[k]);
        expect(n > 0 && (size_t)n <= ids.size() && n + 65 <= context, "insufficient context");
        const Ids p(ids.begin(), ids.begin() + n);
        size_t reused = SIZE_MAX;
        const auto p0 = now();
        out[0] = e.prefill(p, nullptr, false, &reused);
        const auto p1 = now();
        expect(!reused && e.pos == n && e.kv_tokens == p && out[0] < e.VOCAB, "prompt reused or truncated");
        expect(e.read_logits(fp.data()) == out[0] &&
                   std::all_of(fp.begin(), fp.end(), [](float v) { return std::isfinite(v); }),
               "first score");
        {
            std::ofstream f(std::string(argv[3]) + "/" + std::to_string(n) + ".first", std::ios::binary);
            f.write((const char *)fp.data(), fp.size() * sizeof(float));
            f.close();
            expect(bool(f), "first dump failed");
        }
        const auto before = e.decode_graph_launches();
        const auto d0 = now();
        for (size_t i = 1; i < out.size(); ++i)
            out[i] = e.forward_1tok(out[i - 1], true);
        const auto d1 = now();
        const auto graphs = e.decode_graph_launches() - before;
        expect(e.pos == n + 64 && e.kv_tokens.size() == size_t(n + 64) && graphs == 64 &&
                   std::equal(out.begin(), out.end() - 1, e.kv_tokens.begin() + n),
               "short continuation or missing graph");
        expect(e.read_logits(fp.data()) == out.back() &&
                   std::all_of(fp.begin(), fp.end(), [](float f) { return std::isfinite(f); }),
               "final head");
        const std::string name = std::string(argv[3]) + "/" + std::to_string(n);
        std::ofstream dump(name + ".f32", std::ios::binary);
        dump.write(reinterpret_cast<const char *>(fp.data()), sizeof(float) * fp.size());
        dump.close();
        std::ofstream reply(name + ".ids");
        for (uint32_t id : out)
            reply << id << "\n";
        reply.close();
        expect(bool(dump) && bool(reply), "output error");
        printf("ROW n=%d hash=%016" PRIx64 " reuse=%zu ttft_ms=%.3f pp=%.4f tg_ms=%.3f tg=%.4f generated=65 "
               "post=64 graphs=%zu free=%.3f ids=%016" PRIx64 " logits=%016" PRIx64 " start=%" PRId64
               " first=%" PRId64 " decode=%" PRId64 " stop=%" PRId64 "\n",
               n, hash64(p), reused, (p1 - p0) / 1000., n * 1.e6 / (p1 - p0), (d1 - d0) / 1000.,
               64.e6 / (d1 - d0), size_t(graphs), free_mib(e), hash64(out), hash64(fp), p0, p1, d0, d1);
        fflush(stdout);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
}
