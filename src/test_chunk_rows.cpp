// CPU-only test of the rows forward_chunk() keeps for test_quality --chunk: every token gets one, where read_row() looks for it, and
// nothing changes without them. The driver's entry points are test doubles, so this checks launches and addresses, not arithmetic.
// Build and run: python3 -m unittest tests.test_chunk_rows
#include "n2_engine.h"
#include <map>
#include <set>

using Engine = Neutrino2Engine;
static int failed = 0;
static long checks = 0;
static void check(bool ok, const std::string& what) { ++checks; if (!ok && failed++ < 20) printf("FAIL %s\n", what.c_str()); }

static constexpr CUresult OK = CUDA_SUCCESS;
static constexpr CUdeviceptr FINAL_QUERY = 0x40;        // the final mix, told apart by its weights
static constexpr size_t ROW = Engine::HIDDEN * sizeof(float);
static Engine* eng;
static std::map<CUdeviceptr, int> x_norm, x_rot;        // address of a finished row -> its position in the text
static int logits, launches, quantized;                 // whose logits the head wrote (-1: nobody's)
struct Range { int first, n; };
static std::vector<Range> convs;                        // rows each residual conv went over

static int row_at(const std::map<CUdeviceptr, int>& rows, CUdeviceptr p) { const auto it = rows.find(p); return it == rows.end() ? -1 : it->second; }
static CUresult overwrite(CUdeviceptr p, size_t n) {
    for (auto* rows : { &x_norm, &x_rot }) for (auto it = rows->begin(); it != rows->end();)
        it = it->first < p + n && p < it->first + ROW ? rows->erase(it) : std::next(it);
    return OK;
}

static CUresult launch(CUfunction fn, unsigned, unsigned gy, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void** args, void**) {
    const std::string& name = *reinterpret_cast<const std::string*>(fn);
    const auto ptr = [&](int i) { return *static_cast<CUdeviceptr*>(args[i]); };
    const auto is = [&](const char* start) { return name.rfind(start, 0) == 0; };
    const Engine::ChunkBufs& C = eng->C;
    ++launches;
    if (is("n2_res_rmsnorm_r51_s") && ptr(2) == FINAL_QUERY && ptr(1) >= C.start && ptr(1) < C.start + eng->chunk_bytes_total) {
        const int first = (int)((ptr(1) - C.hidden) / ROW), stride = *static_cast<int*>(args[11]);
        check(ptr(0) - C.stack == ptr(1) - C.hidden && stride == Engine::HIDDEN, "the final mix reads other rows of the stack");
        for (unsigned t = 0; t < gy; ++t) {
            const CUdeviceptr norm = ptr(8) + t * ROW, rot = ptr(9) + t * ROW;
            check(norm >= C.taps + 3 * C.cap * ROW && norm + ROW <= C.taps + 4 * C.cap * ROW, "a norm outside its tap");
            check(rot >= C.shared && rot + ROW <= C.start + eng->chunk_bytes_total, "a rotated row outside the chunk buffers");
            x_norm[norm] = x_rot[rot] = eng->pos + first + (int)t;
        }
    } else if (is("n2_dense_quant")) {      // in place, over the rotated rows or the attention output
        ++quantized;
        return overwrite(ptr(0), (size_t)*static_cast<int*>(args[1]) * 128 * sizeof(float));
    } else if (is("n2_sconv_resid_chunk")) convs.push_back({ (int)((ptr(3) - C.hidden) / ROW), (int)gy });
    else if (is("n2_lmhead_t1")) { check(name == "n2_lmhead_t1_nf4_t1", "a head for several rows"); logits = row_at(x_rot, ptr(2)); }
    else if (is("n2_lmhead_t0")) { if (row_at(x_norm, ptr(1)) != logits) logits = -1; }
    return OK;
}

static CUresult read_back(void* out, CUdeviceptr from, size_t n, CUstream) {
    if (from == eng->head_out.logits && n == Engine::VOCAB * sizeof(float)) static_cast<float*>(out)[0] = static_cast<float*>(out)[Engine::VOCAB - 1] = (float)logits;
    return OK;
}

struct TestEngine : Engine {
    TestEngine(KvMode mode, int ctx, int chunk, int vram_rows = 0, int int8 = 0) {
        eng = this;
        int8_passes = int8;
        if (int8) gpu.info.cc_major = 6, gpu.info.cc_minor = 1;
        auto& cu = gpu.cu;
        cu.cuMemAlloc_v2 = [](CUdeviceptr* p, size_t n) { static CUdeviceptr next = 1 << 20; *p = next; next += n + 4096; return OK; };
        cu.cuMemFree_v2 = [](CUdeviceptr) { return OK; };
        cu.cuMemHostAlloc = [](void** p, size_t n, unsigned) { *p = calloc(1, n); return OK; };
        cu.cuMemFreeHost = [](void* p) { free(p); return OK; };
        cu.cuMemHostGetDevicePointer_v2 = [](CUdeviceptr* d, void* p, unsigned) { *d = (CUdeviceptr)p; return OK; };
        cu.cuModuleGetFunction = [](CUfunction* f, CUmodule, const char* name) {
            static std::set<std::string> names;
            *f = (CUfunction)&*names.insert(name).first;
            return OK;
        };
        cu.cuModuleUnload = [](CUmodule) { return OK; };
        cu.cuStreamCreate = [](CUstream* s, unsigned) { *s = (CUstream)1; return OK; };
        cu.cuStreamDestroy_v2 = cu.cuStreamSynchronize = cu.cuStreamQuery = [](CUstream) { return OK; };
        cu.cuStreamWaitEvent = [](CUstream, CUevent, unsigned) { return OK; };
        cu.cuEventCreate = [](CUevent* e, unsigned) { *e = (CUevent)1; return OK; };
        cu.cuEventDestroy_v2 = cu.cuEventSynchronize = [](CUevent) { return OK; };
        cu.cuEventRecord = [](CUevent, CUstream) { return OK; };
        cu.cuMemcpyHtoDAsync_v2 = [](CUdeviceptr d, const void*, size_t n, CUstream) { return overwrite(d, n); };
        cu.cuMemcpyDtoDAsync_v2 = [](CUdeviceptr d, CUdeviceptr, size_t n, CUstream) { return overwrite(d, n); };
        cu.cuMemsetD8Async = [](CUdeviceptr d, unsigned char, size_t n, CUstream) { return overwrite(d, n); };
        cu.cuMemsetD32Async = [](CUdeviceptr d, unsigned, size_t n, CUstream) { return overwrite(d, 4 * n); };
        cu.cuMemcpyDtoHAsync_v2 = read_back;
        cu.cuLaunchKernel = launch;
#ifndef N2_POLARIS
        gpu.ctx = (CUcontext)1;
        gpu.owns_context = false;
#endif
        gpu.stream = (CUstream)1;
        auto table = std::make_shared<CpuEmbedTable>();
        table->tier_of_tok.assign(VOCAB, 3);
        table->row_of_tok.assign(VOCAB, 0);
        table->t0_w.assign(HIDDEN, 1.0f);
        table->embed_norm_w.assign(HIDDEN, 1.0f);
        W.embeddings = table;
        W.final_res_q = FINAL_QUERY;
        for (int l = 0; l < 24; ++l) {      // as in Neutrino2Weights::load()
            W.layers[l].is_sliding = l % 6 != 5;
            W.layers[l].kv_is_nf5 = W.layers[l].has_eora = l >= 6 && l <= 17;
            W.layers[l].has_attn_res = l > 0;
        }
        kv_mode = mode; max_seq = ctx; prefill_chunk = chunk; kv_vram_rows = vram_rows;
        bind_session_kernels();
        allocate_session(true);
    }
};

static const std::vector<uint32_t> tokens(4096, 1000);
static std::vector<float> out(Engine::VOCAB);

static void forget() { x_norm.clear(); x_rot.clear(); convs.clear(); logits = -1; launches = quantized = 0; }

// What the last pass did: rows of its two residual convs.
static bool last_convs(int attention, int experts, int T) {
    if (convs.size() != 2 * Engine::NUM_PASSES) return false;
    const Range a = convs[convs.size() - 2], b = convs.back();
    return a.first == attention && a.n == T - attention && b.first == experts && b.n == T - experts;
}

static void one_chunk(Engine& e, int at, int T, const std::string& where) {
    const std::string what = where + ", " + std::to_string(T) + " tokens at " + std::to_string(at);
    // An ordinary chunk takes only the last tokens through the last pass.
    e.seek(at); forget();
    e.forward_chunk(tokens.data(), T, true, out.data());
    const bool small = T <= Engine::SMALL_T;
    const int regular = launches;
    check(last_convs(small ? 0 : std::max(0, T - 7), small ? 0 : T - 4, T), what + ": the ordinary last pass changed");
    check(x_norm.size() == 1 && x_rot.size() == 1 && out[0] == at + T - 1, what + ": the ordinary chunk finished other rows than its last");
    e.seek(at); forget();
    e.forward_chunk(tokens.data(), T, false);
    check(x_norm.empty() && logits == -1, what + ": a chunk without head finished rows");

    e.seek(at); forget();
    ChunkRows rows;
    out[0] = out.back() = -5.0f;
    e.forward_chunk(tokens.data(), T, true, out.data(), 0, {}, &rows);
    check(quantized == 2 * e.int8_count(), what + ": " + std::to_string(quantized) + " INT8 inputs");
    check(rows.n == T && e.pos == at + T && (int)e.kv_tokens.size() == at + T, what + ": wrong number of rows");
    check(last_convs(0, 0, T), what + ": the last pass skipped a token");
    check((int)x_norm.size() == T && (int)x_rot.size() == T, what + ": rows lost or overwritten");
    check(out[0] == at + T - 1, what + ": another last row than without capture");
    check(T > 1 || launches == regular, what + ": more work for a single token");
    for (int t : { T - 1, 0 }) for (int i = 0; i < T; ++i) {        // in any order, more than once
        const int row = t ? T - 1 - i : i;
        e.read_row(rows, row, out.data());
        if (out[0] != at + row || out.back() != at + row) { check(false, what + ": row " + std::to_string(row) + " has the logits of " + std::to_string(out[0])); return; }
    }
    check((int)x_norm.size() == T && e.pos == at + T, what + ": reading rows changed the state");
}

template <class F> static void refuses(Engine& e, F f, const std::string& what) {
    const int pos = e.pos; launches = 0;
    try { f(); check(false, what + " was accepted"); }
    catch (const std::logic_error&) { check(true, what); }
    catch (const std::exception& x) { check(false, what + ": " + x.what()); }
    check(e.pos == pos && launches == 0, what + " did some work first");
}

int main() {
    try {
        for (KvMode mode : { KV_Q8, KV_Q4, KV_Q8Q4, KV_FP16 }) {
            const int ctx = 2200;
            TestEngine e(mode, ctx, 256);
            for (int T : { 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 48, 64, 96, 127, 129, 159, 255, 256 })
                for (int at : { 0, 5, 16, 1023, 1024, ctx - T }) one_chunk(e, at, T, kv_mode_name(mode));
        }
        for (int cap : { 2, 9, 37, Engine::MAX_CHUNK }) {
            TestEngine e(KV_Q8, 2200, cap);
            for (int T : { 1, cap / 2, cap - 1, cap }) if (T) for (int at : { 0, 1000, 2200 - T }) one_chunk(e, at, T, "capacity " + std::to_string(cap));
        }
        // INT8 passes overwrite the buffer the rotated rows end up in, with and without capture.
        if constexpr (Engine::INT8_PROJECTIONS) for (int passes : { 1, 24, Engine::NUM_PASSES }) {
            TestEngine e(KV_Q8, 2200, 256, 0, passes);
            for (int T : { 1, 2, 4, 5, 7, 8, 9, 16, 17, 64, 159, 256 })
                for (int at : { 0, 1023, 1024, 2200 - T }) one_chunk(e, at, T, std::to_string(passes) + " INT8 passes");
        }
        {
            TestEngine e(KV_Q8, 256, 64);
            ChunkRows rows;
            auto chunk = [&](int T, ChunkRows* r) { e.forward_chunk(tokens.data(), T, true, nullptr, 0, {}, r); };
            refuses(e, [&] { e.read_row(rows, 0, out.data()); }, "a row before any chunk");
            chunk(20, &rows);
            for (int t : { -1, 20, 64 }) refuses(e, [&] { e.read_row(rows, t, out.data()); }, "row " + std::to_string(t) + " of 20");
            const ChunkRows old = rows;
            chunk(30, nullptr);
            refuses(e, [&] { e.read_row(old, 3, out.data()); }, "a row of an earlier chunk");
            chunk(20, &rows);
            e.reset_cache();
            refuses(e, [&] { e.read_row(rows, 3, out.data()); }, "a row after a reset");

            chunk(20, &rows);
            e.draft_on = true;
            refuses(e, [&] { chunk(20, &rows); }, "rows with a drafter");
            e.draft_on = false;
            refuses(e, [&] { e.read_row(rows, 0, out.data()); }, "a row of a refused chunk");
            e.spec_pick = [](int) { return 0u; };
            refuses(e, [&] { chunk(4, &rows); }, "rows while verifying a draft");
            e.spec_pick = nullptr;
            e.reset_cache();
            refuses(e, [&] { e.forward_chunk(tokens.data(), 64, true, nullptr, 0, { 4096, 20 }, &rows); }, "rows with a snapshot");
        }
        {
            // Global K/V in RAM: the next rows are fetched as soon as a chunk is done, and larger chunks borrow their staging buffers.
            TestEngine e(KV_Q8, 8192, 64, 1024);
            for (int T : { 1, 8, 40, 64 }) for (int at : { 0, 1000, 1024, 5000 }) one_chunk(e, at, T, "K/V in RAM");
            check(e.wide.cap > 64, "no wide chunks to refuse");
            ChunkRows rows;
            e.reset_cache();
            refuses(e, [&] { e.forward_chunk(tokens.data(), 80, true, nullptr, 0, {}, &rows); }, "rows of a chunk in borrowed memory");
            e.forward_chunk(tokens.data(), 80, true, out.data());
            check(e.pos == 80, "the same chunk without rows");
        }
    } catch (const std::exception& e) { check(false, e.what()); }
    printf(failed ? "%d of %ld checks FAILED\n" : "%d failures in %ld checks (%s)\n", failed, checks, n2_launch::Edition);
    return failed != 0;
}
