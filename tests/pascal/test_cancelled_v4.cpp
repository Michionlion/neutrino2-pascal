// Untimed V4 state comparison. Supply the same synthetic 2,049 token IDs to both runs.
// Build only this executable with a separate copy of n2_engine.h from observe-v4.patch.
// Put its include directory before src. Keep the ordinary build and kernels unchanged.
// Usage: test_cancelled_v4 WEIGHTS DRAFT VISION IDS DIRECTORY PASSES record|compare
// Record to a fresh private directory. Compare reads it, checking the result of each computation.
#include "state.h"
#include "bpe_tokenizer.h"
#include <iostream>
using namespace pp;
using IDs = vector<uint32_t>;

#include "coverage.h"
static Engine* current;
static decltype(CudaDriver::cuLaunchKernel) submit;
static int fast_count, old_count;
static CUresult observe(CUfunction fn, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by, unsigned bz,
                        unsigned sm, CUstream stream, void** args, void** extra) {
    coverage.hit(*current, fn, y, args);
    if (fn == current->fn_gqa_reduce_h8q3_256) {
        require(x == 1 && y == 128 && z == 1 && bx == 256 && by == 1 && bz == 1 &&
                !extra && !sm && args && stream == current->gpu.stream, "invalid fast reducer call");
        ++fast_count;
    }
    if (fn == current->fn_gqa_reduce_h8q3) ++old_count;
    return submit(fn, x, y, z, bx, by, bz, sm, stream, args, extra);
}

// Compare only live state. Device addresses in SpecCommitDesc are process-local,
// so they are compared with the immutable copy taken when this engine was loaded.
struct Evidence {
    Engine& e;
    string base;
    bool record;
    vector<uint32_t> desc;
    std::fstream io;
    size_t bytes = 0;
    unsigned heads = 0;

    Evidence(Engine& eng, string prefix, bool save) : e(eng), base(prefix), record(save) {
        e.gpu.wait(e.gpu.stream, "after warm-up");
        desc = device(e.spec_buf.descs, Engine::NUM_PASSES * sizeof(Engine::SpecCommitDesc) / 4);
        require(!desc.empty(), "commit descriptors");
    }
    vector<uint32_t> device(P p, size_t words) {
        vector<uint32_t> data(words);
        require(p && words, "invalid region");
        auto& cu = e.gpu.cu;
        cu.check(cu.cuMemcpyDtoH_v2(data.data(), p, words * 4), "readback");
        return data;
    }
    void open(const string& name, bool save) {
        record = save;
        bytes = heads = 0;
        io.clear();
        io.open(base + name + ".bin", std::ios::binary | (save ? std::ios::out | std::ios::trunc : std::ios::in));
        require(bool(io), "open comparison");
    }
    void check(const void* data, size_t size, const string& field) {
        if (record) io.write(static_cast<const char*>(data), size);
        else {
            vector<char> v(size);
            io.read(v.data(), size);
            require(bool(io), "short comparison " + field);
            if (memcmp(data, v.data(), size)) {
                auto first = std::mismatch(v.begin(), v.end(), static_cast<const char*>(data)).first - v.begin();
                throw std::runtime_error(field + " first mismatch at byte " + std::to_string(first));
            }
        }
        require(bool(io), "I/O failure");
        bytes += size;
    }
    void region(P p, size_t words, const string& name) {
        auto v = device(p, words);
        check(v.data(), 4 * words, name);
    }
    void close() {
        if (!record) require(io.peek() == std::char_traits<char>::eof() && io.eof() && !io.bad(), "extra trace bytes");
        io.close();
        require(!io.fail(), "close trace");
        printf("trace %s bytes %zu heads %u\n", record ? "recorded" : "matched", bytes, heads);
    }
    void state(int n, int rows, int stride, const string& name) {
        check_state(e, base + name, n, record);
        require(e.pos == n && int(e.kv_tokens.size()) == n && device(e.d_pos, 1)[0] == unsigned(n), "position");
        check(e.kv_tokens.data(), n * 4, "token history");
        auto counters = device(e.d_sync_cnt, e.sync_cnt_bytes / 4);
        require(std::all_of(counters.begin(), counters.end(), [](unsigned x) { return !x; }), "stale CTA counter");
        require(device(e.spec_buf.descs, desc.size()) == desc, "overwritten commit descriptors");
        for (auto& l : e.draft.L) {
            size_t valid = size_t(std::min(n, l.cap)) * 512;
            region(l.k_ring, valid, "draft keys");
            region(l.v_ring, valid, "draft values");
        }
        region(e.draft.fin, Engine::HIDDEN, "draft final");
        for (int i = 0; rows && i < 4; ++i)
            region(e.C.taps + size_t(i) * stride * Engine::HIDDEN * 4, rows * Engine::HIDDEN, "tap " + std::to_string(i));
        printf("live state %d, four tap rows %d stride %d, six draft rings, fin, counters and descriptors\n", n, rows, stride);
    }
};
static Evidence* proof;
void v4_capture_head() {
    if (!proof) return;
    vector<float> v(Engine::VOCAB);
    uint32_t best = current->read_head(v.data());
    require(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), "nonfinite score");
    proof->check(&best, 4, "argmax");
    proof->check(v.data(), v.size() * 4, "scores at pick " + std::to_string(proof->heads++));
}

static size_t launches(Engine& e) {
    size_t sum = 0;
    for (const auto& g : e.graph_spec) sum += g.launches;
    return sum;
}

static void poison(Engine& e, unsigned char fill) {
    auto& cu = e.gpu.cu;
    auto set = [&](P addr, size_t size) {
        cu.check(cu.cuMemsetD8Async(addr, fill, size, e.gpu.stream), "poison draft");
    };
    set(e.C.taps, 4ULL * e.C.cap * Engine::HIDDEN * 4);
    set(e.draft.fin, Engine::HIDDEN * 4);
    for (auto& l : e.draft.L) {
        set(l.k_ring, size_t(l.cap) * 2048);
        set(l.v_ring, size_t(l.cap) * 2048);
    }
}

static void run(Evidence& ev, const IDs& ids, bool fast, bool retry, bool short_retry) {
    Engine& e = ev.e;
    const int n = short_retry ? 1153 : 2049;
    const int count = short_retry ? 16 : 64;
    const string suffix = short_retry ? "-short" : "-main";
    require(retry && short_retry, "short retry only");
    ev.open(suffix, !fast);
    coverage.active = true;
    poison(e, (fast ? 0xb1 : 0x26) ^ (retry ? 0x03 : 0));
    e.spec_stats = {};
    e.use_cuda_graphs = !retry;
    std::mt19937 rng(short_retry ? 3107 : 81026);
    auto initial = rng;
    TokenDecoder decoder(e, .6f, .95f, 64, rng, Neutrino2Tokenizer::EOS_ID);
    trace::Record record{};
    trace::start(record);
    proof = &ev;
    fast_count = old_count = 0;
    int progress = 0;
    ReadHooks hooks{};
    hooks.keep_going = [&] { return !retry || progress == 0; };
    hooks.progress = [&](size_t m, double) {
        const int rows = int(m) - progress;
        progress = int(m);
        require(m == 1024 || m == 2048 || int(m) == n, "wrong chunk boundary");
        require(std::equal(e.kv_tokens.begin(), e.kv_tokens.end(), ids.begin()), "changed prefix");
        coverage.boundary(int(m), fast_count, old_count);
        ev.state(int(m), rows, rows == 1 ? 1 : e.C.cap, suffix);
    };
    size_t reused = ~size_t(0);
    if (retry) {
        require(decoder.start(ids, false, &reused, hooks) == Engine::CANCELLED, "cancel did not stop");
        require(reused == 0 && progress == 1024 && e.pos == 1024 && !decoder.pending() &&
                rng == initial && !trace::ip && !trace::id && !trace::ir, "cancel advanced");
        hooks.keep_going = [] { return true; };
    }
    IDs prompt(ids.begin(), ids.begin() + n);
    uint32_t cur = decoder.start(prompt, retry, &reused, hooks);
    require(reused == size_t(retry ? 1024 : 0) && cur != Engine::CANCELLED && progress == n &&
            e.kv_tokens == prompt, "resume state");
    coverage.active = false;
    const int expected = 9 * 47;
    printf("dispatch n %d retry %d reused %zu fast %d legacy %d\n", n, retry, reused, fast_count, old_count);
    require(fast_count == expected && old_count > 0, "fast/legacy reducer count");
    const auto graph_start = launches(e);
    size_t per_width[9] = {};
    for (int i = 1; i <= 8; ++i) per_width[i] = e.graph_spec[i].launches;
    IDs reply{cur};
    for (int j = 1; j < count; ++j) {
        cur = decoder.next(cur, count - j);
        reply.push_back(cur);
    }
    proof = nullptr;
    trace::current = nullptr;
    require(!decoder.pending() && int(trace::ip) == count && int(ev.heads) == count &&
            trace::ir && trace::ir == e.spec_stats.rounds && trace::id && trace::id == e.spec_stats.drafted &&
            e.pos == n + count - 1 && fast_count == expected, "speculation schedule");
    require(std::equal(reply.begin(), reply.end(), record.ids.begin()), "wrong emitted IDs");
    record.proposals = trace::id;
    record.picks = trace::ip;
    record.rounds = trace::ir;
    record.copied = e.spec_stats.copied;
    for (auto& word : record.rng) word = rng();
    ev.check(&record, sizeof(record), "tokens, draft probabilities, accepted lengths or RNG");
    unsigned widths[9] = {}, rejects = 0, full = 0;
    for (unsigned i = 0; i < trace::ir; ++i) {
        auto& r = record.schedule[i];
        ++widths[r.n];
        if (r.accepted < r.n) ++rejects;
        else if (r.n > 1) ++full;
    }
    size_t replayed = launches(e) - graph_start;
    printf("continuation n %d tokens %d proposals %u copied %u rounds %u full %u rejected %u graphs %zu widths",
           n, count, trace::id, record.copied, trace::ir, full, rejects, replayed);
    for (int i = 1; i <= 8; ++i) {
        printf(" %u", widths[i]);
        require(e.graph_spec[i].launches - per_width[i] == (retry ? 0u : widths[i]), "missing or extra verification replay");
    }
    puts("");
    require(replayed == (retry ? 0u : trace::ir), "wrong verification path");
    ev.state(e.pos, 0, 0, suffix);
    ev.close();
}

int main(int argc, char** argv) try {
    require(argc == 8, "test_cancelled_v4 WEIGHTS DRAFT VISION IDS DIRECTORY PASSES record|compare");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int passes = Engine::parse_int8_passes(argv[6]);
    require(passes == 0 || passes == 48, "coverage requires uniform projection precision");
    const bool compare = string(argv[7]) == "compare";
    require(compare || string(argv[7]) == "record", "expect record or compare");
    const auto ids = read_ids(argv[4]);
    require(ids.size() == 2049, "need 2049 token IDs");
    const std::filesystem::path directory(argv[5]);
    require(compare ? std::filesystem::is_directory(directory) : std::filesystem::create_directory(directory),
            "use an existing directory to compare and a new private directory to record");
    Engine e;
    image::Album album;
    e.int8_passes = passes;
    e.prefill_chunk = e.max_chunk = 1024;
    e.min_chunk = e.min_vision_chunk(1024);
    e.kv_vram_rows = -1;
    e.extra_reserve = e.draft_reserve(1024);
    e.init(argv[1], 16384, KV_Q8, 0, 0, true);
    e.load_drafter(argv[2]);
    e.load_vision(argv[3], 1024);
    require(e.draft_on && e.draft.fused == e.C.shared && e.vision && e.chunk_cap == 1024 &&
            e.C.cap == 1024 && !e.tail.on() && !e.W.offloaded_moe_layers && e.int8_count() == passes &&
            e.fn_gqa_reduce_h8q3_256, "unexpected engine plan");
    current = &e;
    submit = e.gpu.cu.cuLaunchKernel;
    e.gpu.cu.cuLaunchKernel = observe;
    e.warm_up(false);
    require(!fast_count, "warm-up dispatch changed");
    e.album = &album;
    auto used = e.gpu.vram_allocated, pinned = e.gpu.host_pinned_allocated;
    printf("passes %d compare %d cap %d gpu %llu pinned %llu\n", passes, compare, e.chunk_cap,
           (unsigned long long)used, (unsigned long long)pinned);
    Evidence ev(e, (directory / "verification").string(), !compare);
    run(ev, ids, compare, true, true);
    e.album = nullptr;
    e.gpu.cu.cuLaunchKernel = submit;
    require(e.gpu.vram_allocated == used && e.gpu.host_pinned_allocated == pinned, "allocation changed");
    puts("PASS exact V4 state, heads, proposals, ID and RNG traces, eager cancellation, short retry and adapter coverage");
    return 0;
} catch (const std::exception& ex) {
    fprintf(stderr, "FAIL %s\n", ex.what());
    return 1;
}
