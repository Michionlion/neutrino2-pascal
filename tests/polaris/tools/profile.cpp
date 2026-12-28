#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <string>

using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;
void expect(bool b, const char *msg) {
    if (!b)
        throw std::runtime_error(msg);
}
static int64_t now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}
extern "C" hipError_t hipExtModuleLaunchKernel(hipFunction_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                               uint32_t, size_t, hipStream_t, void **, void **, hipEvent_t,
                                               hipEvent_t, uint32_t);
extern "C" hipError_t __real_hipModuleGetFunction(hipFunction_t *, hipModule_t, const char *);
extern "C" hipError_t __real_hipModuleLaunchKernel(hipFunction_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                   uint32_t, uint32_t, uint32_t, hipStream_t, void **, void **);
static void ck(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
namespace trace {
int pass, layer, sliding, bucket;
int mode = 0, num = 0;
bool on = false;
std::unordered_map<hipFunction_t, std::string> names;
struct Launch {
    hipEvent_t a, b;
    hipFunction_t fn;
    int pass, layer, sliding, bucket;
    unsigned gx, gy, gz, bx, by, bz;
};
std::vector<Launch> records;
void init(int n) {
    records.resize(n);
    for (auto &r : records) {
        ck(hipEventCreate(&r.a));
        ck(hipEventCreate(&r.b));
    }
}
void begin() {
    pass = layer = sliding = -1;
    bucket = 0;
    num = 0;
    on = mode != 0;
}
double end(FILE *file, int sample, const char *phase, int pos, int t, int64_t wall) {
    on = false;
    double sum = 0;
    int zeros = 0;
    float max = 0;
    for (int i = 0; i < num; i++) {
        auto &r = records[i];
        float ms = 0;
        ck(hipEventElapsedTime(&ms, r.a, r.b));
        expect(ms >= 0 && ms < 5000, "bad event duration");
        if (ms == 0)
            zeros++;
        if (ms > max)
            max = ms;
        const auto &name = names.at(r.fn);
        sum += ms;
        fprintf(file, "%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%u\t%u\t%u\t%u\t%u\t%u\t%.5f\n", sample, phase,
                pos, t, i, r.pass, r.layer, r.sliding, r.bucket, name.c_str(), r.gx, r.gy, r.gz, r.bx, r.by,
                r.bz, ms * 1000.);
    }
    expect(fflush(file) == 0 && !ferror(file), "event stream write failed");
    printf("CHUNK sample=%d kind=%s pos=%d t=%d calls=%d zeros=%d active_ms=%.3f wall_ms=%.3f max_ms=%.3f\n",
           sample, phase, pos, t, num, zeros, sum, wall / 1000., max);
    if (mode)
        expect(num > 400 && zeros * 20 < num && sum < 1.10 * wall / 1000. && sum > 0, "invalid trace");
    return sum;
}
} // namespace trace
extern "C" hipError_t __wrap_hipModuleGetFunction(hipFunction_t *f, hipModule_t m, const char *name) {
    auto err = __real_hipModuleGetFunction(f, m, name);
    if (err == hipSuccess)
        trace::names[*f] = name;
    return err;
}
extern "C" hipError_t __wrap_hipModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz,
                                                   uint32_t bx, uint32_t by, uint32_t bz, uint32_t shm,
                                                   hipStream_t stream, void **args, void **extra) {
    using namespace trace;
    if (!on)
        return __real_hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shm, stream, args, extra);
    auto &r = records.at(num++);
    r.fn = f;
    r.pass = pass;
    r.layer = layer;
    r.sliding = sliding;
    r.bucket = bucket;
    bucket = 0;
    r.gx = gx;
    r.gy = gy;
    r.gz = gz;
    r.bx = bx;
    r.by = by;
    r.bz = bz;
    if (mode == 1)
        return hipExtModuleLaunchKernel(f, gx * bx, gy * by, gz * bz, bx, by, bz, shm, stream, args, extra, r.a,
                                        r.b, 0);
    ck(hipEventRecord(r.a, stream));
    auto err = __real_hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shm, stream, args, extra);
    if (err == hipSuccess)
        ck(hipEventRecord(r.b, stream));
    return err;
}
#include "n2_engine.h"
#include "bpe_tokenizer.h"
#include "chat_format.h"
#include "state_store.h"
#include "input.h"

// The initial release used the same prefill plan for every precision.
static size_t next(const auto &e, size_t at, size_t left, size_t cap) {
    if constexpr (requires { e.next_chunk(at, left, cap, true); })
        return e.next_chunk(at, left, cap, e.int8_count() != 0);
    else
        return e.next_chunk(at, left, cap);
}

int main(int argc, char **argv) try {
    setbuf(stdout, nullptr);
    expect(argc >= 5, "trace OUTDIR MODE CAP SIZES...");
    std::string dir = argv[1];
    trace::mode = std::stoi(argv[2]);
    const int chunk = std::stoi(argv[3]);
    const int context = std::stoi(getenv("CONTEXT"));
    const Ids ids = benchmark_ids(getenv("FIXTURE"), context);
    Neutrino2Engine e;
    init_engine(e, context, chunk, ids.size());
    int split = 8;
    while (split < 16 && next(e, 0, split + 1, 1024) == 8) ++split;
    const int tile = next(e, 0, 33, 1024) == 32 ? 32 : next(e, 0, 65, 1024) == 64 ? 64 : 0;
    const int wide_tile = next(e, 0, 289, 1024) == 288 ? 32 : next(e, 0, 321, 1024) == 320 ? 64 : 0;
    const int boundary = tile != wide_tile && next(e, 0, 161, 1024) == 161 ? 128 : 256;
    printf("LAYOUT wide_rows=%d split=%d tile=%d wide_tile=%d boundary=%d\n",
           trace_wide_rows, split, tile, wide_tile, boundary);
    const int warm_tokens = std::min({chunk, 512, context - 6});
    auto warm = e.prefill(Ids(ids.begin(), ids.begin() + warm_tokens), nullptr, false);
    for (int i = 0; i < 6; ++i)
        warm = e.forward_1tok(warm, true);
    trace::init(trace::mode ? 6144 : 0);
    FILE *out = fopen((dir + "/events.tsv").c_str(), "wx");
    expect(out, "output events exists");
    fprintf(out,
            "sample\tphase\tpos\tt\tseq\tpass\tlayer\tsliding\tstage\tkernel\tgx\tgy\tgz\tbx\tby\tbz\tus\n");
    for (int k = 4; k < argc; k++) {
        int n = atoi(argv[k]);
        expect(n > 0 && n <= context - 65 && size_t(n) <= ids.size(), "length");
        int sample = k - 4;
        Ids p(ids.begin(), ids.begin() + n), reply(65);
        std::vector<float> fp(e.VOCAB);
        double tot = 0, active = 0;
        if (trace::mode) {
            e.reset_cache();
            e.use_cuda_graphs = false;
            for (int at = 0; at < n;) {
                const int t = next(e, at, n - at, chunk);
                bool last = at + t == n;
                ck(hipStreamSynchronize(e.gpu.stream));
                trace::begin();
                auto s = now();
                auto id = t == 1 ? e.forward_1tok(ids[at], last)
                                 : e.forward_chunk(ids.data() + at, t, last, nullptr, n);
                ck(hipStreamSynchronize(e.gpu.stream));
                auto wall = now() - s;
                tot += wall / 1000.;
                active += trace::end(out, sample, "pp", at, t, wall);
                if (last)
                    reply[0] = id;
                at += t;
            }
        } else {
            size_t reuse = SIZE_MAX;
            auto a = now();
            reply[0] = e.prefill(p, nullptr, false, &reuse);
            tot = (now() - a) / 1000.;
            expect(reuse == 0, "reuse");
        }
        expect(e.kv_tokens == p && e.pos == n, "history");
        std::vector<float> first(e.VOCAB);
        expect(e.read_logits(first.data()) == reply[0] &&
                   std::all_of(first.begin(), first.end(), [](float v) { return std::isfinite(v); }),
               "invalid first logits");
        int64_t dt = 0;
        const int runs = trace::mode ? 6 : 0;
        const auto before = e.decode_graph_launches();
        for (int j = 1; j <= 64; j++) {
            bool sample_token = trace::mode && j <= runs;
            e.use_cuda_graphs = !sample_token;
            if (sample_token)
                trace::begin();
            auto s = now();
            reply[j] = e.forward_1tok(reply[j - 1], true);
            if (sample_token)
                ck(hipStreamSynchronize(e.gpu.stream));
            const int64_t elapsed = now() - s;
            dt += elapsed;
            if (sample_token)
                trace::end(out, sample, "tg", n + j - 1, 1, elapsed);
        }
        e.use_cuda_graphs = true;
        const auto replays = e.decode_graph_launches() - before;
        expect(replays == size_t(64 - runs), "missing graph replay");
        expect(e.pos == n + 64 && e.kv_tokens.size() == size_t(n + 64) &&
                   std::equal(reply.begin(), reply.end() - 1, e.kv_tokens.begin() + n),
               "incomplete decode history");
        expect(e.read_logits(fp.data()) == reply.back() &&
                   std::all_of(fp.begin(), fp.end(), [](float a) { return std::isfinite(a); }),
               "final score");
        auto name = dir + "/" + std::to_string(sample) + "-" + std::to_string(n);
        std::ofstream a(name + ".first", std::ios::binary);
        a.write(reinterpret_cast<const char *>(first.data()), first.size() * sizeof(float));
        a.close();
        expect(bool(a), "first logits write");
        std::ofstream f(name + ".f32", std::ios::binary), r(name + ".ids");
        f.write((char *)fp.data(), fp.size() * 4);
        for (auto id : reply)
            r << id << "\n";
        f.close();
        r.close();
        expect(bool(r) && bool(f), "output write");
        printf("ROW sample=%d n=%d chunk=%d active=%.4f wall=%.4f pp=%.4f tg=%.4f ids=%016" PRIx64
               " logits=%016" PRIx64 " hash=%016" PRIx64 " eager=%d graphs=%zu decode_us=%" PRId64 "\n",
               sample, n, chunk, active, tot, n * 1e3 / tot, 64e6 / dt, hash64(reply), hash64(fp),
               hash64(p), runs, size_t(replays), dt);
    }
    expect(fclose(out) == 0, "event stream close failed");
    for (auto &r : trace::records) {
        ck(hipEventDestroy(r.a));
        ck(hipEventDestroy(r.b));
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
