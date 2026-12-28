// Host-only stand-in for src/n2_engine.h, for tests. No GPU, no weights. A toy recurrence keeps its state in the same buffers
// as the real engine (short convolution, sliding ring, global rows), so a leak between slots or a bad restore changes the text.
// Built by build.sh, which extracts ReadHooks, KvMode, prefill() and TokenDecoder verbatim from the real header.
#pragma once
#include "cuda_drv.h"
#include "n2_launch.h"
#include "state_store.h"
#include "image_input.h"
#include "n2_kv_tail.h"
#include "sampler.h"
#include <atomic>
#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>
#include "real_types.inc"

namespace stub {
struct Stream { std::atomic<bool> lost{ false }; };
inline long env(const char* n, long d) { const char* v = getenv(n); return v ? atol(v) : d; }
inline uint64_t mix(uint64_t a, uint64_t b) { a ^= b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2); a *= 0xBF58476D1CE4E5B9ull; return a ^ (a >> 29); }
inline void nap(long us) { if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us)); }
inline CUresult state(CUstream s) { return s && static_cast<Stream*>(s)->lost ? 999 : 0; }
inline void bind(CudaDriver& c) {
    c.cuCtxSetCurrent = [](CUcontext) { return 0; };
    c.cuCtxDestroy_v2 = [](CUcontext) { return 0; };
    c.cuModuleUnload = [](CUmodule) { return 0; };
    c.cuStreamCreate = [](CUstream* s, unsigned) { *s = new Stream; return 0; };
    c.cuStreamDestroy_v2 = [](CUstream s) { delete static_cast<Stream*>(s); return 0; };
    c.cuStreamSynchronize = [](CUstream s) { return state(s); };
    c.cuStreamQuery = [](CUstream s) { return state(s); };
    c.cuMemAlloc_v2 = [](CUdeviceptr* p, size_t n) { *p = (CUdeviceptr)calloc(1, n); return *p ? 0 : 2; };
    c.cuMemFree_v2 = [](CUdeviceptr p) { free((void*)p); return 0; };
    c.cuMemFreeHost = [](void* p) { free(p); return 0; };
    c.cuMemGetInfo_v2 = [](size_t* f, size_t* t) { *f = 48ull << 30; *t = 96ull << 30; return 0; };
    // N2_STUB_COPY_US slows every read-back, i.e. a slow save.
    c.cuMemcpyDtoHAsync_v2 = [](void* h, CUdeviceptr d, size_t n, CUstream s) { static const long us = env("N2_STUB_COPY_US", 0); nap(us); if (state(s)) return 999; memcpy(h, (void*)d, n); return 0; };
    c.cuMemcpyDtoDAsync_v2 = [](CUdeviceptr d, CUdeviceptr f, size_t n, CUstream s) { if (state(s)) return 999; memcpy((void*)d, (void*)f, n); return 0; };
    c.cuMemcpyHtoDAsync_v2 = [](CUdeviceptr d, const void* h, size_t n, CUstream s) { if (state(s)) return 999; memcpy((void*)d, h, n); return 0; };
}
}

struct VisionEncoder { uint64_t cache_key() { return 77; } };

struct Neutrino2Engine {
    static constexpr int HIDDEN = 2304, VOCAB = 200058, NUM_PASSES = 2, MAX_CHUNK = 1024, SMALL_T = 8, SLIDING_WINDOW = 1024;
    static constexpr int DENSE_NT = n2_launch::QTokens;
    static constexpr uint32_t CANCELLED = ~0u;
    static constexpr uint64_t SLOT_HEADROOM = 2048ULL << 20;
    static size_t draft_reserve(int) { return 0; }
    static size_t estimate_kv_and_scratch_bytes(int, KvMode, int = 0) { return 1; }

    GpuContext gpu;
    struct { uint64_t identity = 1, gpu_weight_bytes = 0; int offloaded_moe_layers = 0; } W;
    KvMode kv_mode = KV_Q8;
    int max_seq = 0, kv_vram_rows = 0, pos = 0, last_start = 0, prefill_chunk = 1024, max_chunk = 1024, min_chunk = 16, chunk_cap = 1024, small_t = SMALL_T, picture_tokens = 0;
    size_t extra_reserve = 0, kv_bytes_total = 0, scratch_bytes_total = 0;
    bool use_cuda_graphs = true, draft_on = false;
    int int8_passes = 0;        // built like Blackwell, which has none
    static int parse_int8_passes(const std::string& n) { if (n != "0") throw std::runtime_error("--int8-passes needs the Pascal build"); return 0; }
    static int int8_count() { return 0; }
    KvTail tail;
    struct { int cap = 0; } wide;
    size_t decode_graph_launches() const { return 0; }
    static bool use_single_token(int) { return true; }
    static int min_vision_chunk(int) { return 16; }
    CUdeviceptr checkpoint_state = 0; size_t checkpoint_size = 0;    // short-conv states and sliding rings in snapshot order, as in the real engine
    PassKvState passes[NUM_PASSES];
    struct Draft { struct Layer { int cap; CUdeviceptr k_ring, v_ring; }; std::vector<Layer> L; CUdeviceptr fin = 0; uint64_t identity = 5; } draft;
    std::unique_ptr<VisionEncoder> vision;
    image::Album* album = nullptr;
    std::vector<uint32_t> kv_tokens;
    uint64_t session_budget() const { return 1ull << 30; }
    uint64_t attached_budget() const { return session_budget(); }

    void init(const std::string&, int ctx, KvMode m, uint64_t cap_mib, int, bool, int) {
        fprintf(stderr, "STUB: GPU INIT\n");
        if (cap_mib && cap_mib < 1024) throw std::runtime_error("STUB: OUT OF VRAM");
        stub::bind(gpu.cu);
        gpu.ctx = (void*)1; gpu.mod = (void*)1; gpu.info.name = "HOST STUB"; gpu.info.total_vram = 96ull << 30; gpu.info.free_vram = gpu.vram_cap_bytes = 90ull << 30;
        gpu.cu.cuStreamCreate(&gpu.stream, 1);
        setup(ctx, m);
    }
    void attach_session(const GpuContext& owner, const decltype(W)& w, int ctx, KvMode m, int chunk, uint64_t budget) { gpu.attach(owner, budget); W = w; prefill_chunk = chunk; setup(ctx, m); }
    void setup(int ctx, KvMode m) {
        max_seq = ctx; kv_mode = m; chunk_cap = prefill_chunk = std::clamp(prefill_chunk, 1, MAX_CHUNK);
        for (int round = 0; round < 2; ++round) {       // first the size, then the slices
            size_t used = 0;
            auto put = [&](CUdeviceptr& p, size_t n) { p = checkpoint_state + used; used += n; };
            for (int p = 0; p < NUM_PASSES; ++p) {
                auto& k = passes[p];
                k.is_sliding = p == 0; k.mode = pass_kv_mode(m, k.is_sliding); k.cap = p ? ctx : 1024;
                const size_t w = k.mode == KV_FP16 ? 2048 : k.mode == KV_Q8 ? 1024 : 512;
                put(k.k_sconv, 1024 * 12); put(k.v_sconv, 1024 * 12); put(k.o_sconv, 2304 * 12); put(k.mlp_sconv, 2304 * 12);
                if (k.is_sliding) { put(k.k_cache, k.cap * w); put(k.v_cache, k.cap * w); put(k.k_sc, k.cap * 32); put(k.v_sc, k.cap * 32); }
                else if (round) { k.k_cache = gpu.alloc(k.cap * w); k.v_cache = gpu.alloc(k.cap * w); k.k_sc = gpu.alloc(k.cap * 32); k.v_sc = gpu.alloc(k.cap * 32); }
            }
            if (!round) checkpoint_state = gpu.alloc(checkpoint_size = used);
        }
        reset_cache();
    }
    void load_drafter(const std::string&) {
        draft.fin = gpu.alloc(HIDDEN * 4);
        for (int cap : { 1024, 1024, 8192 }) { const auto k = gpu.alloc((size_t)cap * 2048), v = gpu.alloc((size_t)cap * 2048); draft.L.push_back({ cap, k, v }); }
        draft_on = true;
    }
    void attach_drafter(const Draft& owner) {
        if (!owner.fin) throw std::logic_error("STUB: no owner drafter");
        load_drafter({});  // Each session keeps its own input and rings.
        draft.identity = owner.identity;
    }
    void load_vision(const std::string&, int n) { vision = std::make_unique<VisionEncoder>(); picture_tokens = n; }
    void warm_up(bool) { gpu.sealed = true; }
    void wait_embed() {}
    ~Neutrino2Engine() { if (gpu.stream) gpu.cu.cuStreamSynchronize(gpu.stream); }

    void seek(int p) { pos = p; kv_tokens.assign((size_t)p, 1000); gpu.cu.check(stub::state(gpu.stream), "set d_pos"); }
    void resume(std::vector<uint32_t> t) { seek((int)t.size()); kv_tokens = std::move(t); directives(); }
    void reset_cache() { seek(0); for (auto& p : passes) { memset((void*)p.k_sconv, 0, 1024 * 12); memset((void*)p.v_sconv, 0, 1024 * 12); } }

    // Two requests on one engine at once is the failure this whole change must exclude.
    std::atomic<int> inside{ 0 };
    struct Alone { std::atomic<int>& n; Alone(std::atomic<int>& x) : n(x) { if (n++) { fprintf(stderr, "STUB: ENGINE SHARED\n"); abort(); } } ~Alone() { --n; } };

    struct Row { uint64_t pos, x; };
    uint64_t& h() { return *(uint64_t*)passes[0].k_sconv; }
    Row& ring(size_t p) { return *(Row*)(passes[0].k_cache + (p % 1024) * 1024); }
    Row& row(size_t p) { return *(Row*)(passes[1].k_cache + p * 1024); }
    Row& draft_row(const Draft::Layer& l, size_t p) { return *(Row*)(l.k_ring + (p % l.cap) * 2048); }
    void check_draft() {    // a stale draft ring or input only costs speed in the real engine, so report it here
        if (*(uint64_t*)draft.fin != h()) fprintf(stderr, "STUB: STALE DRAFT INPUT at %d\n", pos);
        for (const auto& l : draft.L) for (int d : { 1, 500, 1024, 5000, 8192 }) if (d <= l.cap && d <= pos) {
            const Row a = draft_row(l, pos - d), b = row(pos - d);
            if (a.pos != b.pos || a.x != b.x) fprintf(stderr, "STUB: STALE DRAFT ROW cap %d, %d holds %zu\n", l.cap, pos - d, (size_t)a.pos);
        }
    }
    void step(uint32_t tok) {
        if (pos >= max_seq) throw std::runtime_error("Context length exceeded max_seq.");
        uint64_t x = tok;
        if (tok >= image::FIRST_ID) {
            if (!album) throw std::logic_error("a picture's token without pictures");
            const auto& p = album->of(tok); StateStore::Hash f; f.update(p.file.data(), p.file.size()); x = stub::mix(f.finish(), tok - p.first_id);
        }
        uint64_t s = stub::mix(h(), x);
        for (size_t d : { 1, 7, 100, 1000 }) if ((size_t)pos >= d) { const Row r = ring(pos - d); s = stub::mix(s, r.x + r.pos); }
        if (pos) for (int i = 0; i < 3; ++i) { const size_t j = stub::mix(s, i) % (size_t)pos; const Row r = row(j); if (r.pos != j) { fprintf(stderr, "STUB: STALE ROW %zu holds %zu\n", j, (size_t)r.pos); } s = stub::mix(s, r.x + r.pos); }
        ring(pos) = row(pos) = { (uint64_t)pos, x };
        h() = s;
        if (draft_on) { for (const auto& l : draft.L) draft_row(l, pos) = { (uint64_t)pos, x }; *(uint64_t*)draft.fin = s; }
        kv_tokens.push_back(tok); ++pos;
    }
    // Test controls travel in the prompt text: the last @name=N; wins.
    long slow = 0, chunk_slow = 0, len = 60, fail_at = 0, lose_at = 0, made = 0;
    void directives() {
        std::string t; for (uint32_t k : kv_tokens) t.push_back(k < 128 ? (char)k : '\1');
        auto get = [&](const char* n, long d) { const auto p = t.rfind(n); return p == std::string::npos ? d : atol(t.c_str() + p + strlen(n)); };
        static const long len0 = stub::env("N2_STUB_LEN", 60), slow0 = stub::env("N2_STUB_SLOW", 0);
        slow = get("@slow=", slow0); chunk_slow = get("@pslow=", 0); len = get("@len=", len0); fail_at = get("@throw=", 0); lose_at = get("@lose=", 0);
    }
    uint32_t forward_chunk(const uint32_t* t, int n, bool, float* out = nullptr, int = 0, PromptSnapshot snap = {}) {
        Alone a(inside);
        last_start = pos;
        for (int i = 0; i < n; ++i) {
            step(t[i]);
            if (snap.rows && i + 1 == snap.rows) memcpy((void*)snap.device, (void*)checkpoint_state, checkpoint_size);
        }
        directives(); made = 0; stub::nap(chunk_slow);
        gpu.cu.check(stub::state(gpu.stream), "launch");
        return read_head(out);
    }
    uint32_t forward_1tok(uint32_t tok, bool, float* out = nullptr, bool = true, bool = false) {
        Alone a(inside);
        last_start = pos; step(tok); stub::nap(slow); ++made;
        if (lose_at && made == lose_at) static_cast<stub::Stream*>(gpu.stream)->lost = true;
        if (fail_at && made == fail_at) throw std::runtime_error("injected failure");
        gpu.cu.check(stub::state(gpu.stream), "launch");
        return read_head(out);
    }
    uint32_t grammar(uint64_t s) {
        const uint32_t last = kv_tokens.back();
        if (last == 200001) { for (size_t i = kv_tokens.size(); i-- && kv_tokens[i] != 200002;) if (kv_tokens[i] == 200008) return 200004; return 200008; }
        if (last == 200010) {     // the prompt's or a thinking message's end starts a message, the answer's end ends the reply
            for (size_t i = kv_tokens.size(); i--;) { if (kv_tokens[i] == 200002 || kv_tokens[i] == 200008) return 200001; if (kv_tokens[i] == 200001) return 200006; }
            return 200001;
        }
        size_t n = 0; while (kv_tokens[kv_tokens.size() - 1 - n] < 256) ++n;
        if (n >= (size_t)(kv_tokens[kv_tokens.size() - 1 - n] == 200008 ? 12 : len)) return 200010;
        return s % 27 == 26 ? ' ' : 'a' + (uint32_t)(s % 27);
    }
    uint32_t read_head(float* lg) {
        const uint32_t best = grammar(h());
        if (lg) {
            std::fill(lg, lg + VOCAB, -1000.f);
            for (int c = 32; c < 127; ++c) lg[c] = (float)(stub::mix(h(), c) % 900) / 100.f;
            for (uint32_t s : { 200001u, 200004u, 200006u, 200010u, 200049u }) lg[s] = 7;
            lg[best] = 10;
        }
        return best;
    }
    uint32_t sample_head_gpu(float, float, int, const std::vector<uint32_t>&, float, std::mt19937& rng, std::vector<float>&) { return grammar(stub::mix(h(), rng())); }
    void speculate(uint32_t cur, int max_k, float, const std::function<uint32_t(int)>& pick, std::vector<uint32_t>& out, uint32_t stop = ~0u) {
        check_draft();
        max_k = std::min({ max_k, SMALL_T - 1, max_seq - pos - 1 });
        const int n = 1 + (int)(h() >> 40) % (std::max(max_k, 0) + 1);
        for (int t = 0;; ++t) {
            forward_1tok(cur, true); cur = pick(t);
            out.push_back(cur);
            if (t + 1 >= n || cur == stop) return;
        }
    }
#include "real_prefill.inc"
};
#include "real_decoder.inc"
