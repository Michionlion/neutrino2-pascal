// CPU-only test of --int8-passes: which values are accepted, which kernels run at each setting and which saved states it can load.
// The driver's entry points are test doubles, the weights are empty. Build it with tools/build.py --cpp-only, after the kernels.
// Pascal and Blackwell only. test_parity, test_verify and test_prefix_cache check the arithmetic on a GPU.
#include "n2_prefix_cache.h"
#include <set>

namespace fs = std::filesystem;
static int failed = 0;
static void check(bool ok, const std::string& what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) ++failed; }

// ---- A driver that does no work. It notes what the GPU would run, including each replay of a captured graph.
struct Kernel { std::string name; std::vector<size_t> params; unsigned max_threads = 1024; };
struct Launch {
    const Kernel* kernel;
    std::array<unsigned, 4> shape;      // blocks x, y, z and threads per block
    std::vector<uint64_t> args;
    bool operator==(const Launch&) const = default;
};
using Trace = std::vector<Launch>;
static std::map<std::string, Kernel> kernels;       // everything in the embedded PTX
static std::set<std::string> bound;
static Trace trace, *capture = nullptr;
static std::vector<std::unique_ptr<Trace>> graphs;
static CUdeviceptr next_address;

static void read_ptx() {
    const std::string ptx((const char*)g_n2_ptx, g_n2_ptx_len);
    for (size_t at = 0; (at = ptx.find(".entry ", at)) != std::string::npos;) {
        const size_t open = ptx.find('(', at), body = ptx.find("\n{", open);
        Kernel k{ ptx.substr(at + 7, open - at - 7), {} };
        std::istringstream in(ptx.substr(open + 1, body - open - 1));
        for (std::string word; in >> word;) {
            if (word == ".param") {
                in >> word;
                if (word == ".align") {         // a struct: .align A .b8 name[bytes]
                    in >> word >> word >> word;
                    k.params.push_back(std::stoul(word.substr(word.find('[') + 1)));
                } else k.params.push_back(word.ends_with("64") ? 8 : 4);
            } else if (word == ".maxntid") in >> k.max_threads;
        }
        kernels[k.name] = k;
        at = body;
    }
}

static CudaDriver driver() {
    CudaDriver cu;
    cu.cuMemAlloc_v2 = [](CUdeviceptr* p, size_t n) { *p = next_address; next_address += n; return 0; };
    cu.cuMemFree_v2 = [](CUdeviceptr) { return 0; };
    cu.cuMemHostAlloc = [](void** p, size_t n, unsigned) { *p = calloc(1, n); return 0; };
    cu.cuMemHostGetDevicePointer_v2 = [](CUdeviceptr* d, void*, unsigned) { *d = next_address; next_address += 1 << 24; return 0; };
    cu.cuMemFreeHost = [](void* p) { free(p); return 0; };
    cu.cuMemcpyHtoD_v2 = [](CUdeviceptr, const void*, size_t) { return 0; };
    cu.cuMemcpyHtoDAsync_v2 = [](CUdeviceptr, const void*, size_t, CUstream) { return 0; };
    cu.cuMemcpyDtoHAsync_v2 = [](void* p, CUdeviceptr, size_t n, CUstream) { memset(p, 0, n); return 0; };
    cu.cuMemcpyDtoDAsync_v2 = [](CUdeviceptr, CUdeviceptr, size_t, CUstream) { return 0; };
    cu.cuMemsetD8Async = [](CUdeviceptr, unsigned char, size_t, CUstream) { return 0; };
    cu.cuMemsetD32Async = [](CUdeviceptr, unsigned, size_t, CUstream) { return 0; };
    cu.cuModuleGetFunction = [](CUfunction* f, CUmodule, const char* name) {
        const auto it = kernels.find(name);
        if (it == kernels.end()) return 500;    // CUDA_ERROR_NOT_FOUND
        bound.insert(name);
        *f = &it->second;
        return 0;
    };
    cu.cuLaunchKernel = [](CUfunction f, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by, unsigned bz, unsigned, CUstream, void** args, void**) {
        const auto* k = (const Kernel*)f;
        if (!k || !x || !y || !z || !bx || bx > k->max_threads || by != 1 || bz != 1) return 1;     // CUDA_ERROR_INVALID_VALUE
        Launch l{ k, { x, y, z, bx }, {} };
        for (size_t i = 0; i < k->params.size(); ++i) for (size_t at = 0; at < k->params[i]; at += 8) {
            uint64_t v = 0;
            memcpy(&v, (const char*)args[i] + at, std::min<size_t>(8, k->params[i] - at));
            l.args.push_back(v);
        }
        (capture ? *capture : trace).push_back(std::move(l));
        return 0;
    };
    cu.cuStreamCreate = [](CUstream* s, unsigned) { *s = &trace; return 0; };
    cu.cuStreamDestroy_v2 = cu.cuStreamSynchronize = cu.cuStreamQuery = [](CUstream) { return 0; };
    cu.cuEventCreate = [](CUevent* e, unsigned) { *e = &trace; return 0; };
    cu.cuEventDestroy_v2 = cu.cuEventSynchronize = [](CUevent) { return 0; };
    cu.cuEventRecord = [](CUevent, CUstream) { return 0; };
    cu.cuCtxDestroy_v2 = [](CUcontext) { return 0; };
    cu.cuStreamBeginCapture_v2 = [](CUstream, int) { graphs.push_back(std::make_unique<Trace>()); capture = graphs.back().get(); return 0; };
    cu.cuStreamEndCapture = [](CUstream, CUgraph* g) { *g = std::exchange(capture, nullptr); return 0; };
    cu.cuGraphInstantiateWithFlags = [](CUgraphExec* e, CUgraph g, unsigned long long) { *e = g; return 0; };
    cu.cuGraphLaunch = [](CUgraphExec e, CUstream) { const auto& g = *(const Trace*)e; trace.insert(trace.end(), g.begin(), g.end()); return 0; };
    cu.cuGraphExecDestroy = cu.cuGraphDestroy = [](void*) { return 0; };
    cu.has_graphs = true;
    return cu;
}

// ---- Sessions on that driver
using Engine = Neutrino2Engine;
static const Neutrino2Weights& weights() {
    static const Neutrino2Weights w = [] {
        Neutrino2Weights r;
        auto table = std::make_shared<CpuEmbedTable>();
        table->tier_of_tok.assign(Engine::VOCAB, 3);
        table->row_of_tok.assign(Engine::VOCAB, 0);
        table->t0_w.assign(Engine::HIDDEN, 1.0f);
        table->embed_norm_w.assign(Engine::HIDDEN, 1.0f);
        r.embeddings = std::move(table);
        r.identity = 0x1234;
        for (int l = 0; l < 24; ++l) {
            auto& L = r.layers[l];
            L.is_sliding = l % 6 != 5;
            L.kv_is_nf5 = L.has_eora = l >= 6 && l <= 17;
            L.has_attn_res = l > 0;
            CUdeviceptr at = 0x100000 * (l + 1);        // tells the layers and their projections apart
            for (auto* p : { &L.q_pay, &L.q_sc, &L.k_pay, &L.k_sc, &L.v_pay, &L.v_sc, &L.o_pay, &L.o_sc, &L.og_pay, &L.og_sc, &L.rel_pay, &L.rel_sc })
                *p = at += 0x100;
            if (L.has_eora) for (auto* p : { &L.q_eora_A, &L.q_eora_B, &L.o_eora_A, &L.o_eora_B }) *p = at += 0x100;
        }
        return r;
    }();
    return w;
}
static std::unique_ptr<Engine> session(int passes, KvMode kv = KV_Q8, int cc = BLACKWELL ? 120 : 61,
                                       bool mixed = false, bool cold = false) {
    static std::map<int, std::unique_ptr<GpuContext>> owners;
    auto& owner = owners[cc];
    if (!owner) {
        owner = std::make_unique<GpuContext>();
        owner->cu = driver();
        owner->ctx = owner->mod = &trace;
        owner->info.cc_major = cc / 10; owner->info.cc_minor = cc % 10;
    }
    next_address = 1ull << 32;      // the same addresses in every session, so that traces can be compared
    auto e = std::make_unique<Engine>();
    e->int8_passes = passes;
    e->int8_prefill_only = mixed;
    e->cold_prompts = cold;
    e->attach_session(*owner, weights(), 2048, kv, 512, 16ull << 30);
    return e;
}
template<class F> static bool throws(F f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; }

static void check_values() {
    bool ok = true;
    for (int n = 0; n <= Engine::NUM_PASSES; ++n)
        if (n && !Engine::INT8_PROJECTIONS) ok &= throws([&] { Engine::parse_int8_passes(std::to_string(n)); });
        else ok &= Engine::parse_int8_passes(std::to_string(n)) == n;
    check(ok, Engine::INT8_PROJECTIONS ? "0-48 are accepted" : "0 is accepted, 1-48 are refused in this build");
    ok = true;
    for (const char* s : { "", "-1", "-0", "+1", " 1", "1 ", "49", "100", "24.0", "2e1", "0x10", "all", "1,2", "4294967296", "4294967320", "99999999999999999999" })
        ok &= throws([&] { Engine::parse_int8_passes(s); });
    ok &= throws([] { Engine::parse_int8_passes(std::string("8\0", 2)); });
    check(ok, "anything else is refused");

    check(throws([] { session(-1); }) && throws([] { session(49); }), "a session refuses other pass counts, too");
    if (!Engine::INT8_PROJECTIONS) check(throws([] { session(1); }), "a session of this build refuses INT8 passes");
    else for (int cc : { 60, 62, 70, 75, 86, 89 })
        check(throws([&] { session(1, KV_Q8, cc); }) && !session(0, KV_Q8, cc)->int8_count(), "sm_" + std::to_string(cc) + " runs without INT8 passes only");

    auto e = session(0);
    e->int8_passes = 48;
    check(!e->int8_count() && !e->int8_pass(47), "changing the setting of a running session has no effect");
}

static bool is_int8(const std::string& name) { return name.starts_with("n2_i8_") || name == "n2_dense_quant"; }

// What should run with n INT8 passes, made from the trace without any. Everything outside the projections stays, and the projections
// keep their arguments. This also holds for the FP32 passes before them.
static Trace with_int8(const Trace& fp32, int n) {
    const auto kernel = [](const std::string& name) { return &kernels.at(name); };
    Trace out;
    int p = -1;
    for (size_t i = 0; i < fp32.size(); ++i) {
        const Launch& l = fp32[i];
        const std::string& name = l.kernel->name;
        const bool qkv = name.starts_with("n2_attn_qkv_"), q = name == "n2_attn_q_batch", kv = name.starts_with("n2_attn_kv_batch_"), o = name.starts_with("n2_oproj_");
        if (qkv || q) p = (p + 1) % Engine::NUM_PASSES;
        if (!(qkv || q || kv || o) || p < Engine::NUM_PASSES - n) { out.push_back(l); continue; }
        const std::string int8 = "n2_i8_" + name.substr(3);
        auto quant = [&](uint64_t x, uint64_t values) {
            const unsigned groups = (unsigned)(values / 128);
            out.push_back({ kernel("n2_dense_quant"), { (groups + 3) / 4, 1, 1, 128 }, { x, groups } });
        };
        auto run = [&](unsigned x, unsigned y, unsigned threads) { out.push_back({ kernel(int8), { x, y, 1, threads }, l.args }); };
        if (qkv) {
            const unsigned T = (unsigned)l.args[20];
            quant(l.args[10], T * l.args[19]);
            if (T == 1) run(136, 1, 192); else run(34, 1, 128);
        } else if (q) {     // The last pass can skip tokens whose Q nobody needs. K and V always need all of them.
            const Launch& next = fp32.at(i + 1);
            quant(next.args[4], next.args[9] * next.args[8]);
            run((unsigned)(l.args[13] + 15) / 16, 26, 128);
        } else if (kv) run((unsigned)(l.args[9] + 12) / 13, 8, 128);
        else if (name == "n2_oproj_batch") {
            quant(l.args[2], l.args[6] * 3072);
            run((unsigned)(l.args[6] + 15) / 16, 9, 128);
        } else {
            // Five to eight tokens take two launches. Both read what was quantized before the first.
            const auto tokens = [&](size_t k) { return k < fp32.size() && fp32[k].kernel->name.starts_with("n2_oproj_t") ? fp32[k].kernel->name.back() - '0' : 0; };
            if (!tokens(i - 1)) quant(l.args[2], 3072 * std::max(1, tokens(i) + tokens(i + 1)));
            run(36, 1, 256);
        }
    }
    return out;
}

struct Path { std::string name; std::function<void(Engine&)> run; int forwards; };
static std::vector<Path> paths(bool draft) {
    static const std::vector<uint32_t> ids(1100, 1000);
    std::vector<Path> all;
    if (draft) {
        for (int n = 1; n <= Engine::SMALL_T; ++n) for (int keep = n; keep; keep = keep > 1 ? 1 : 0)
            all.push_back({ "check " + std::to_string(n) + " drafted tokens, keep " + std::to_string(keep), [=](Engine& e) {
                e.verify(ids.data(), n, [=](int row) { return row + 1 < keep ? ids[0] : ids[0] + 1; });
                if (e.pos != keep) throw std::logic_error("wrong number of accepted tokens");
            }, 1 });
        all.push_back({ "prompt of 601 tokens with a drafter", [](Engine& e) { e.prefill({ ids.begin(), ids.begin() + 601 }); }, 2 });
        return all;
    }
    all.push_back({ "one token", [](Engine& e) { e.forward_1tok(1000, true); }, 1 });
    all.push_back({ "one token without the head", [](Engine& e) { e.forward_1tok(1000, false); }, 1 });
    for (int n : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 16, 17, 32, 33, 256, 512 }) for (bool head : { true, false })
        all.push_back({ "chunk of " + std::to_string(n) + (head ? "" : " without the head"), [=](Engine& e) { e.forward_chunk(ids.data(), n, head); }, 1 });
    all.push_back({ "prompt of 1100 tokens", [](Engine& e) { e.prefill(ids); }, 3 });
    all.push_back({ "last token of a restored prompt", [](Engine& e) { e.resume({ ids.begin(), ids.begin() + 1099 }); e.prefill(ids, nullptr, true); }, 1 });
    return all;
}

static void check_launches(const std::string& drafter) {
    auto traces = [&](int passes, KvMode kv, bool use_graphs) {
        bound.clear();
        auto e = session(passes, kv);
        e->use_cuda_graphs = use_graphs;
        if (!drafter.empty()) e->load_drafter(drafter);
        std::map<std::string, Trace> all;
        for (const auto& path : paths(!drafter.empty())) {
            Trace first;
            for (bool again : { false, true }) {        // the second run replays a graph, if this path has one
                e->reset_cache();
                trace.clear();
                path.run(*e);
                if (again && trace != first) check(false, path.name + ": another run launches something else");
                first = trace;
            }
            all[path.name] = first;
        }
        e->warm_up();
        return all;
    };
    const std::string what = drafter.empty() ? "" : ", with a drafter";
    for (KvMode kv : { KV_Q8, KV_FP16 }) for (bool use_graphs : { false, true }) {
        const auto fp32 = traces(0, kv, use_graphs);
        const auto names = bound;
        const std::string mode = std::string(kv_mode_name(kv)) + (use_graphs ? ", graphs" : ", no graphs") + what;
        bool clean = std::none_of(bound.begin(), bound.end(), is_int8);
        for (const auto& [name, t] : fp32) for (const auto& l : t) clean &= !is_int8(l.kernel->name);
        check(clean && !fp32.empty(), "0 passes look up and launch no INT8 kernel (" + mode + ")");
        if (Engine::INT8_PROJECTIONS) for (int n : { 1, 2, 24, 47, 48 }) {
            const auto got = traces(n, kv, use_graphs);
            std::set<std::string> added;
            std::set_difference(bound.begin(), bound.end(), names.begin(), names.end(), std::inserter(added, added.end()));
            bool ok = added.size() == 24 && std::all_of(added.begin(), added.end(), is_int8);
            size_t launches = 0;
            for (const auto& path : paths(!drafter.empty())) {
                const Trace &before = fp32.at(path.name), &after = got.at(path.name);
                const auto quantized = std::count_if(after.begin(), after.end(), [](const Launch& l) { return l.kernel->name == "n2_dense_quant"; });
                if (after != with_int8(before, n) || quantized != 2 * n * path.forwards) { ok = false; check(false, path.name + " at " + std::to_string(n) + " passes"); }
                launches += after.size();
            }
            check(ok, std::to_string(n) + (n == 1 ? " pass: " : " passes: ") + std::to_string(got.size()) + " paths, " + std::to_string(launches) + " launches (" + mode + ")");
        }
    }
}

static void check_identities(const fs::path& dir) {
    std::set<uint64_t> formats, ids;
    bool ok = true;
    for (KvMode kv : { KV_FP16, KV_Q8, KV_Q4, KV_Q8Q4 }) for (bool draft : { false, true }) for (int n = 0; n <= 48; ++n) {
        const uint64_t id = PrefixCache::format_id(kv, draft, n);
        ok &= uint32_t(id) == (draft ? 3000u : 2000u) + 10u * kv + draft && id >> 32 == (uint64_t)n;
        formats.insert(id);
        ids.insert(PrefixCache::identity(kv, draft, n, 0x1234, 0x5678));
    }
    check(ok && formats.size() == 392 && ids.size() == 392, "392 combinations of K/V format, drafter and pass count have different identities");
    for (KvMode kv : { KV_FP16, KV_Q8, KV_Q4, KV_Q8Q4 }) for (bool draft : { false, true }) {
        formats.insert(PrefixCache::format_id(kv, draft, 48, true));
        ids.insert(PrefixCache::identity(kv, draft, 48, 0x1234, 0x5678, true));
    }
    check(formats.size() == 400 && ids.size() == 400, "each mixed policy is distinct from all uniform identities");
    // The states people have now. Q8 with a drafter was 3011 before the weights are mixed in.
    uint64_t old = 3011;
    auto mix = [&](uint64_t x) { old = (old ^ x) * 0x9E3779B97F4A7C15ULL; old ^= old >> 32; };
    if (BLACKWELL) mix(0x736d31323001ULL);
    mix(0x1234); mix(0x5678);
    check(PrefixCache::identity(KV_Q8, true, 0, 0x1234, 0x5678) == old, "existing states keep their identity");

    const std::vector<uint32_t> prompt(300, 1000);
    std::mt19937 rng(1);
    auto read = [&](int passes, KvMode kv, bool save, bool mixed = false) {
        auto e = session(passes, kv, BLACKWELL ? 120 : 61, mixed);
        PrefixCache cache(*e, 1);       // a file also gets the checkpoint before the last token, which the same prompt needs
        cache.open(dir.string(), 4ull << 30);
        cache.min_save = 1;
        TokenDecoder dec(*e, 0, 1, 0, rng, ~0u);
        size_t reused = 0;
        trace.clear();
        cache.start(dec, prompt, 0, &reused);
        if (save) cache.save_live();
        return reused;
    };
    if (!Engine::INT8_PROJECTIONS) {
        check(read(0, KV_Q8, true) == 0 && read(0, KV_Q8, false) == 299, "a saved prompt is reused after a restart");
        return;
    }
    // Had the first INT8 pass been added to the format, these two would be the same: 2010 + 24 and 2000 + 34.
    check(read(24, KV_Q8, true) == 0 && read(14, KV_FP16, false) == 0, "FP16 with 14 passes does not load Q8 with 24 passes");
    for (int n : { 0, 23, 25, 48 }) check(read(n, KV_Q8, false) == 0, "nor does Q8 with " + std::to_string(n));
    const bool hit = read(24, KV_Q8, false) == 299;
    const auto quantized = std::count_if(trace.begin(), trace.end(), [](const Launch& l) { return l.kernel->name == "n2_dense_quant"; });
    check(hit && quantized == 48, "Q8 with 24 passes does, and reads the last token with 24 INT8 passes");
    check(read(0, KV_Q8, true) == 0 && read(0, KV_Q8, false) == 299 && read(24, KV_Q8, false) == 299, "both settings can share a directory");
    check(read(48, KV_Q8, true, true) == 0 && read(48, KV_Q8, true) == 0 &&
          read(48, KV_Q8, false, true) == 299 && read(48, KV_Q8, false) == 299 &&
          read(0, KV_Q8, false) == 299 && read(24, KV_Q8, false) == 299,
          "mixed and all three uniform policies share a directory without sharing states");
    for (int policy : {0, 24, 48, 49}) {
        auto e = session(std::min(48, policy), KV_Q8, 61, policy == 49, true);
        PrefixCache cache(*e, 1);
        bool blocked = false;
        try { cache.open(dir.string(), 1ull << 30); } catch (const std::logic_error&) { blocked = true; }
        size_t reused = 7;
        TokenDecoder d(*e, 0, 1, 0, rng, ~0u);
        cache.start(d, prompt, 0, &reused);
        auto follow = prompt;
        follow.push_back(1001);
        cache.start(d, follow, 0, &reused);
        check(blocked && !reused && cache.points.empty(), "explicit cold control refuses reuse for policy " + std::to_string(policy));
    }
}

// The CPU driver writes zeroes. Exercise file admission and token history
// without relying on floating point output or requiring a GPU.
static void check_mixed_recovery(const fs::path& root) {
    if (!Engine::INT8_PROJECTIONS) return;
    using Ids = std::vector<uint32_t>;
    using Section = StateStore::Section;
    constexpr uint64_t limit = 2ull << 30, key = 17;
    const Ids prompt(1111, 1000);
    const uint32_t p = (uint32_t)prompt.size();
    const auto mixed = [] { trace.clear(); return session(48, KV_Q8, 61, true); };
    auto suspend = [&](const fs::path& dir) {
        auto e = mixed();
        PrefixCache c(*e, 1);
        c.open(dir.string(), limit);
        std::mt19937 rng(9);
        TokenDecoder d(*e, 0, 1, 0, rng, ~0u);
        uint32_t t = c.start(d, prompt, 0, nullptr, {}, key);
        for (int i = 0; i < 3; ++i) t = c.next(d, t, 8);
        c.finish(d, t, true);
        const auto file = c.store->entries.at(0);
        check(file->unfinished() && file->transition == p && file->tokens.size() == p + 3 &&
              file->find(PrefixCache::STATE, p-1), "suspended reply owns its earlier prompt point");
        return file;
    };
    {
        const auto dir = root / "twice";
        suspend(dir);
        for (int round = 1; round <= 2; ++round) {
            auto e = mixed();
            PrefixCache c(*e, 1);
            c.open(dir.string(), limit);
            std::mt19937 rng(9);
            TokenDecoder d(*e, 0, 1, 0, rng, ~0u);
            size_t used = 0;
            uint32_t t = c.start(d, prompt, 0, &used, {}, key);
            check(used == p && d.pending() == size_t(2 + round) && e->prompt_rows() == p,
                  "a matching request restores the original transition after restart " + std::to_string(round));
            check(c.points.at(0).pos == p - 1, "reply resume restores the prompt point after restart " + std::to_string(round));
            while (d.pending()) t = c.next(d, t, 8);
            t = c.next(d, t, 8);
            if (round == 1) {
                c.finish(d, t, true);
                const auto file = c.store->entries.at(0);
                check(file->unfinished() && file->find(PrefixCache::STATE, p-1),
                      "a second shutdown keeps the prompt point");
            } else {
                c.finish(d, t, false);
                c.save_live();
            }
        }
        auto e = mixed();
        PrefixCache c(*e, 1);
        c.open(dir.string(), limit);
        std::mt19937 rng(9);
        TokenDecoder d(*e, 0, 1, 0, rng, ~0u);
        size_t used = 0;
        c.start(d, prompt, 0, &used, {}, key);
        check(used == p-1 && !d.pending(), "after two suspensions an ordinary retry reuses the prompt only");
    }
    {
        const auto dir = root / "late";
        const auto saved = suspend(dir);
        auto e = mixed();
        // A file that cannot be opened and a temporarily newer version take
        // the same retry path. Use the latter even where permissions are ignored.
        auto magic = [&](char version) {
            std::fstream io(saved->path, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(7); io.put(version); io.close();
            if (!io) throw std::runtime_error("version fixture");
        };
        magic('3');
        PrefixCache c(*e, 1);
        c.open(dir.string(), limit);
        check(c.store->entries.empty(), "unavailable reply initially excluded");
        magic('2');
        std::mt19937 rng(9);
        Ids longer = saved->tokens;
        longer.push_back(1277);
        TokenDecoder follow(*e, 0, 1, 0, rng, ~0u);
        size_t used = 0;
        c.min_save = 1;
        c.start(follow, longer, 17, &used, {}, key + 1);  // saving SHARED triggers reread()
        const auto shared = c.store->shared_rows(longer, {}, longer.size());
        auto it = std::find_if(c.store->entries.begin(), c.store->entries.end(), [](const auto& f){return f->unfinished();});
        check(!used && it != c.store->entries.end() && (*it)->transition == p && (*it)->reply_key == key,
              "late arrival validated and keyed on admission");
        check(!shared.empty() && shared.back().index == p, "no generated suffix shared with a new longer prompt");
        if (it != c.store->entries.end()) {
            check(c.current().common((*it)->prefix()) == p, "retained device rows stop at the earlier transition");
            c.save_live();
            const auto& chat = *c.store->entries.front();
            const auto* rows = chat.find(StateStore::ROWS, p);
            const auto* saved_rows = saved->find(StateStore::ROWS, (uint32_t)saved->tokens.size());
            check(rows && saved_rows && rows->offset == saved_rows->offset &&
                  !chat.find(StateStore::ROWS, (uint32_t)saved->tokens.size()), "new chat references only the safe part of the older block");
            bool ok = false;
            try {
                TokenDecoder retry(*e, 0, 1, 0, rng, ~0u);
                c.start(retry, prompt, 0, &used, {}, key);
                ok = used == p && retry.pending() == 3 && e->prompt_rows() == p;
            } catch (const std::logic_error&) {}
            check(ok, "late reply remains resumable after a new chat with identical token IDs");
        }
    }
    {
        const auto dir = root / "cancelled";
        std::mt19937 rng(93);
        const auto check_disk = [&](const Ids& ids) {
            auto e = mixed();
            auto open = [&]() {
                e->reset_cache();
                auto c = std::make_unique<PrefixCache>(*e, 0);
                c->open(dir.string(), limit);
                c->interval = 1e6;
                return c;
            };
            auto c = open();
            const auto before = c->store->entries.size();
            size_t used = SIZE_MAX;
            TokenDecoder interrupted(*e, 0, 1, 0, rng, ~0u);
            auto t = c->start(interrupted, ids, 0, &used, [&]{ return e->kv_tokens.size() < p-1; });
            check(t == Engine::CANCELLED && used == 0 && e->prompt_rows() == p-1 &&
                  c->store->entries.size() == before, "cancel exactly at P-1 before the disk hook");
            TokenDecoder live(*e, 0, 1, 0, rng, ~0u);
            t = c->start(live, ids, 0, &used);
            check(used == p-1 && c->store->entries.size() == before + 1,
                  "live retry persists the previously unsaved prompt point");
            t = c->next(live, t, 8);
            c->finish(live, t, false);
            c->save_live();
            const auto path = c->store->entries.empty() ? "" : c->store->entries.front()->path;
            c = open();
            TokenDecoder restart(*e, 0, 1, 0, rng, ~0u);
            c->start(restart, ids, 0, &used);
            check(used == p-1 && !restart.pending() && !path.empty() && c->store->entries.front()->path == path,
                  "disk-only restart reuses the cancelled point without rewriting it");
        };
        check_disk(prompt);
        auto different = prompt;
        ++different.front();
        check_disk(different);    // same length, different history
    }
    {
        const auto dir = root / "broken";
        auto e = mixed();
        const auto fp = PrefixCache::identity(KV_Q8, false, 48, e->W.identity, e->draft.identity, true);
        const auto end = PrefixCache::PROMPT_ROWS;
        StateStore raw(dir.string(), fp, limit);
        for (const auto& meta : std::vector<std::vector<Section>>{
            {}, {{end, 0}}, {{end, p+1}}, {{end, p-1}}, {{end, p}, {end, p}},
            {{end, p}, {PrefixCache::REPLY, p-1}}, {{end, p}, {PrefixCache::REPLY, p}, {PrefixCache::REPLY, p}}
        }) {
            auto sections = meta;
            sections.push_back({PrefixCache::STATE, p});
            if (!raw.save(prompt, sections, [](size_t, const StateStore::Put&){})) throw std::runtime_error("bad boundary fixture");
        }
        PrefixCache c(*e, 0);
        c.open(dir.string(), limit);
        check(c.store->entries.empty(), "missing, duplicate and inconsistent boundaries rejected before use");
    }
}

// A drafter with nothing but zeros
static void write_drafter(const fs::path& path) {
    constexpr uint64_t H = DraftHead::H;
    std::string js = "{\"entries\": [";
    uint64_t at = 1u << 20;
    auto add = [&](const std::string& name, uint64_t bytes) {
        js += (js.back() == '[' ? "" : ", ") + ("{\"name\": \"" + name) + "\", \"offset\": " + std::to_string(at) + ", \"nbytes\": " + std::to_string(bytes) + "}";
        at += bytes;
    };
    auto mat = [&](const std::string& name, uint64_t rows, uint64_t cols) { add(name + ".pay", rows * cols / 2); add(name + ".sc", rows * (cols / 128) * 2); };
    for (const char* n : { "tap_norm.0", "tap_norm.1", "tap_norm.2", "tap_norm.3", "input_dflare_norm", "step_bias", "gate_tgt", "gate_rec", "rec_norm", "norm.weight" }) add(n, H * 4);
    add("fuse_ch_weight", 16 * H * 4);
    for (const std::string e : { "E0.", "E1.", "E2." }) {
        for (const char* n : { "dflare_norm", "in_norm", "post_norm" }) add(e + n, H * 4);
        for (const char* n : { "q_norm", "k_norm", "k_norm_ctx" }) add(e + n, 512);
        mat(e + "attn.q_proj", 3072, H); mat(e + "attn.o_proj", H, 3072);
        for (const char* n : { "k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx" }) mat(e + "attn." + n, 1024, H);
        mat(e + "mlp.gate_proj", 9216, H); mat(e + "mlp.up_proj", 9216, H); mat(e + "mlp.down_proj", H, 9216);
    }
    js += "]}";
    const uint64_t n = js.size();
    std::ofstream f(path, std::ios::binary);
    f.write("FEAG3M01", 8).write((const char*)&n, 8) << js;
    f.close();
    fs::resize_file(path, at);
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("n2_int8_test_" + std::to_string(std::random_device{}()));
    try {
        fs::create_directories(dir);
        read_ptx();
        check_values();
        check_launches("");
        write_drafter(dir / "draft.bin");
        check_launches((dir / "draft.bin").string());
        check_identities(dir / "cache");
        check_mixed_recovery(dir / "mixed");
    } catch (const std::exception& e) { check(false, e.what()); }
    std::error_code ec;
    fs::remove_all(dir, ec);
    printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
