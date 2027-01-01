// CPU-only test of the rows forward_chunk() keeps for test_quality --chunk: every token gets one, where read_row() looks for it, and
// nothing changes without them. The driver's entry points are test doubles, so this checks launches and addresses, not arithmetic.
// Build and run: python3 -m unittest tests.test_chunk_rows
// Use the Polaris launch constants with the same mock driver as the CUDA tests.
#ifdef N2_TEST_POLARIS
#define N2_POLARIS 1
#include "n2_launch.h"
#undef N2_POLARIS
#endif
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
static int expanded, projected, packed_nf5;
#ifdef N2_USE_PASCAL_REDUCER256
static int reduced256;
static CUdeviceptr prep_offset256;
#endif
static int draft_attn, draft_merge;
struct Projection {
    int a, b, c, cols;
    unsigned blocks, tokens, threads;
    bool operator==(const Projection&) const = default;
};
static std::vector<Projection> projections;
static int short_gu, short_dn, expert_rows;
static unsigned q8_sliding, q8_global;                  // queries handled by the small resident Q8 path
static int logits, launches, quantized;                 // whose logits the head wrote (-1: nobody's)
struct Range { int first, n; };
static std::vector<Range> convs;                        // rows each residual conv went over

static int row_at(const std::map<CUdeviceptr, int>& rows, CUdeviceptr p) { const auto it = rows.find(p); return it == rows.end() ? -1 : it->second; }
static CUresult overwrite(CUdeviceptr p, size_t n) {
    for (auto* rows : { &x_norm, &x_rot }) for (auto it = rows->begin(); it != rows->end();)
        it = it->first < p + n && p < it->first + ROW ? rows->erase(it) : std::next(it);
    return OK;
}

static CUresult launch(CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned, unsigned, unsigned, CUstream, void** args, void**) {
    const std::string& name = *reinterpret_cast<const std::string*>(fn);
    const auto ptr = [&](int i) { return *static_cast<CUdeviceptr*>(args[i]); };
    const auto value = [&](int i) { return *static_cast<const int*>(args[i]); };
    const auto is = [&](const char* start) { return name.rfind(start, 0) == 0; };
    const Engine::ChunkBufs& C = eng->C;
    ++launches;
    if (name == "n2_gqa_verify_q8") {
        check(BLACKWELL && gx == 8 && gy == 16 && gz >= 2 && gz <= 8 && bx == 128, "Q8 verification grid");
        check(ptr(0) == C.q_ready && ptr(5) == C.k_stage && ptr(6) == C.v_stage &&
              ptr(7) == C.k_stage_sc && ptr(8) == C.v_stage_sc, "Q8 staged input rows");
        check(ptr(9) == C.rel_bias && ptr(11) == C.part_out && ptr(12) == C.part_m && ptr(13) == C.part_l, "Q8 partial rows");
        check(value(14) == eng->pos && !ptr(17), "Q8 direct position");
        check(!value(15) || (value(15) == Engine::SLIDING_WINDOW && value(16) == value(15)), "Q8 sliding window");
        (value(15) ? q8_sliding : q8_global) += gz;
    } else if (BLACKWELL && name == "n2_moe_group") {
        expert_rows = *static_cast<int*>(args[1]);
        const int group = *static_cast<int*>(args[2]);
        check(group == (eng->small_t && expert_rows <= 8 ? 4 : Engine::MOE_NT), "expert segment capacity");
    } else if (name == "n2_moe_gu_short" || name == "n2_moe_dn_short") {
        const bool down = name == "n2_moe_dn_short";
        check(BLACKWELL && eng->small_t && expert_rows >= 2 && expert_rows <= 8, "unexpected short expert launch");
        check(gx == (down ? 18u : 36u) && gy == unsigned(expert_rows * 8) && bx == 256, "short expert grid");
        if (down) ++short_dn; else ++short_gu;
    } else if (name == "n2d_gemv") {
        const auto tiles = [&](int i) { return static_cast<const DraftHead::Mat*>(args[i])->tiles; };
        projections.push_back({ tiles(0), tiles(1), tiles(2), *static_cast<int*>(args[4]), gx, gy, bx });
    } else if (name == "n2d_attn") {
        // One query per Blackwell block, three per Pascal block. The two paths read identical rings.
        const int win = DraftHead::WIN[draft_attn % 3];
        check(draft_merge == draft_attn, "unmerged draft attention");
        check(gx == (BLACKWELL || POLARIS ? 24u : 8u) && bx == (BLACKWELL || POLARIS ? 256u : 128u), "draft query grid");
        check(gy == unsigned(win / 1024) && *static_cast<int*>(args[7]) == win && *static_cast<int*>(args[8]) == win, "draft window");
        ++draft_attn;
    } else if (name == "n2d_attn_merge") {
        check(gx == 24 && gy == 1 && bx == 128 && draft_merge + 1 == draft_attn, "draft merge grid");
        check(*static_cast<int*>(args[3]) == DraftHead::WIN[draft_merge % 3] / 1024, "draft split count");
        ++draft_merge;
    } else if (is("n2_res_rmsnorm_r51_s") && ptr(2) == FINAL_QUERY && ptr(1) >= C.start && ptr(1) < C.start + eng->chunk_bytes_total) {
        const int first = (int)((ptr(1) - C.hidden) / ROW), stride = *static_cast<int*>(args[11]);
        check(ptr(0) - C.stack == ptr(1) - C.hidden && stride == Engine::HIDDEN, "the final mix reads other rows of the stack");
        for (unsigned t = 0; t < gy; ++t) {
            const CUdeviceptr norm = ptr(8) + t * ROW, rot = ptr(9) + t * ROW;
            check(norm >= C.taps + 3 * C.cap * ROW && norm + ROW <= C.taps + 4 * C.cap * ROW, "a norm outside its tap");
            check(rot >= C.shared && rot + ROW <= C.start + eng->chunk_bytes_total, "a rotated row outside the chunk buffers");
            x_norm[norm] = x_rot[rot] = eng->pos + first + (int)t;
        }
    } else if (is("n2_expand_kv_nf5")) {
        check(BLACKWELL && gy == 2 && ++expanded == projected + 1, "an expansion per K/V pair");
        check(ptr(2) == C.k_stage && ptr(2) >= C.v_raw + 1024ULL * 4 * C.cap, "expansion overwrites a live projection");
        check(ptr(2) + 2 * n2_launch::KV5MatrixBytes <= C.start + eng->chunk_bytes_total, "expansion outside scratch");
    } else if (is("n2_attn_kv_batch_nf5_expanded")) {
        check(++projected == expanded && ptr(0) == C.k_stage && ptr(2) == ptr(0) + n2_launch::KV5MatrixBytes, "wrong expanded K/V inputs");
        const int n = *static_cast<int*>(args[9]);
        const bool wide = n == 512 || n >= 896;
        const int nt = wide ? n2_launch::WideQKV : n2_launch::KV5ExpandedTokens;
        const int rows = wide ? 1 : n2_launch::KV5ExpandedRows;
        check(wide == is("n2_attn_kv_batch_nf5_expanded_wide"), "wrong expanded K/V kernel");
        check(gx == unsigned((n + nt - 1) / nt) && gy == 64u / (n2_launch::DenseWarps * rows) &&
              bx == n2_launch::DenseThreads, "wrong expanded K/V grid");
    } else if (name == "n2_attn_kv_batch_nf5") {
        ++packed_nf5;
    } else if (POLARIS && (is("n2_i8_attn_qkv_") || is("n2_attn_qkv_"))) {
        const int n = *static_cast<int*>(args[20]);
        check(n >= 1 && n <= 8 && name.back() - '0' == n && gx == (n < 5 ? 272u : 136u) &&
              gy == 1 && gz == 1 && bx == 192, "small QKV grid");
    } else if (POLARIS && (is("n2_i8_oproj_t") || is("n2_oproj_t") ||
                           name == "n2_i8_oproj_sconv_resid_1tok" || name == "n2_oproj_sconv_resid_1tok")) {
        check(gx == 72 && gy == 1 && gz == 1 && bx == 256, "small O grid");
    } else if (POLARIS && (name == "n2_i8_attn_q_batch" || is("n2_i8_attn_kv_batch_") || name == "n2_i8_oproj_batch")) {
        const bool q = name == "n2_i8_attn_q_batch", o = name == "n2_i8_oproj_batch";
        const int n = *static_cast<int*>(args[q ? 13 : o ? 6 : 9]);
        const unsigned rows = q ? 68 : o ? 24 : 32;
        check(n > 0 && gx == unsigned((n + 63) / 64) && gy == rows && gz == 1 && bx == 256, "INT8 projection grid");
    } else if (is("n2_dense_quant")) {      // in place, over the rotated rows or the attention output
        ++quantized;
        return overwrite(ptr(0), (size_t)*static_cast<int*>(args[1]) * 128 * sizeof(float));
#ifdef N2_USE_PASCAL_REDUCER256
    } else if (name == "n2_kv_qkv_prep_prompt") {
        prep_offset256 = ptr(0) - C.q_raw;
    } else if (name == "n2_gqa_batch_stage1" || name == "n2_gqa_batch_stage1_window") {
        // Stage one indexes from the chunk start. Both reducers read from row zero
        // of this batch, even when the first 16-query group starts before the chunk.
        const int base = value(14), first = std::max(base, value(18));
        const size_t rows = size_t(first - base);
        check(rows * 3072 * sizeof(float) == prep_offset256, "attention batch start");
        const size_t offset = rows * 24 * 16 * sizeof(float);
        check(ptr(11) + offset * 128 == C.part_out && ptr(12) + offset == C.part_m && ptr(13) + offset == C.part_l,
              "batch-local attention partials");
    } else if (name == "n2_gqa_reduce_h8q3_256") {
        ++reduced256;
        const int pass = int(convs.size() / 2) % Engine::NUM_PASSES;
        const auto& layer = eng->W.layers[eng->pass_layer[pass]];
        check(pass < Engine::NUM_PASSES - 1 && gx == 1 && gy == 128 && gz == 1 && bx == 256, "SM61 reduction grid");
        check(ptr(0) == C.part_out && ptr(1) == C.part_m && ptr(2) == C.part_l && ptr(3) == C.sink, "local partials and sink");
        check(ptr(4) == C.og_raw + prep_offset256 && ptr(8) == C.o_rot + prep_offset256 &&
              prep_offset256 % (3072 * 4) == 0 && prep_offset256 / (3072 * 4) + gy <= unsigned(C.cap), "SM61 gate and rotation rows");
        check(ptr(5) == layer.sg_o_in && ptr(6) == layer.Q_o_in && ptr(7) == (layer.has_eora ? C.o_unrot : 0), "SM61 signs, Q3 and adapter");
        check(((ptr(0) | ptr(4) | ptr(5) | ptr(7)) & 15) == 0, "SM61 reduction vector alignment");
#endif
    } else if (is("n2_gqa_reduce_h8q3")) {
#ifdef N2_USE_PASCAL_REDUCER256
        check(ptr(0) == C.part_out && ptr(1) == C.part_m && ptr(2) == C.part_l, "regular reducer partials");
#endif
        const bool prompt = BLACKWELL && gy >= 32;
        check(prompt == (name == "n2_gqa_reduce_h8q3_prompt"), "wrong attention reduction for this batch");
        check(gx == (prompt ? 1u : 24u) && bx == (prompt ? 768u : 128u), "wrong attention reduction grid");
        if (prompt) {
            check(((ptr(0) | ptr(4) | ptr(5) | ptr(7)) & 15) == 0, "unaligned vector in attention reduction");
            check(ptr(8) && ptr(4) - C.og_raw == ptr(8) - C.o_rot, "rotation and gates cover different rows");
        }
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
        if (int8 && !POLARIS) gpu.info.cc_major = 6, gpu.info.cc_minor = 1;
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
#ifdef N2_USE_PASCAL_REDUCER256
            W.layers[l].sg_o_in = 0x10000 + l * 0x4000;
            W.layers[l].Q_o_in = W.layers[l].sg_o_in + 0x3000;
#endif
            W.layers[l].has_attn_res = l > 0;
        }
        kv_mode = mode; max_seq = ctx; prefill_chunk = chunk; kv_vram_rows = vram_rows;
        bind_session_kernels();
        // An all-Q8 Pascal session can specialize both single-token paths.
        // The mixed cache needs the generic pair even on its Q8 window passes.
        // Blackwell and Ampere have a pair for all-Q4 sessions instead.
        const std::string split = !POLARIS && !BLACKWELL && mode == KV_Q8 ? "n2_gqa_splitk_q8" : BLACKWELL && mode == KV_Q4 ? "n2_gqa_splitk_q4" : "n2_gqa_splitk_stage1";
        check(fn_gqa_splitk1 == gpu.get_fn(split.c_str()), "resident attention binding");
        check(fn_gqa_splitk1_tail == gpu.get_fn((split + "_tail").c_str()), "tail attention binding");
        allocate_session(true);
    }
};

static const std::vector<uint32_t> tokens(4096, 1000);
static std::vector<float> out(Engine::VOCAB);

static void forget() { x_norm.clear(); x_rot.clear(); convs.clear(); logits = -1; launches = quantized = expanded = projected = packed_nf5 = 0; }

// What the last pass did: rows of its two residual convs.
static bool last_convs(int attention, int experts, int T) {
    if (convs.size() != 2 * Engine::NUM_PASSES) return false;
    const Range a = convs[convs.size() - 2], b = convs.back();
    return a.first == attention && a.n == T - attention && b.first == experts && b.n == T - experts;
}

static void one_chunk(Engine& e, int at, int T, const std::string& where) {
    const std::string what = where + ", " + std::to_string(T) + " tokens at " + std::to_string(at);
#ifdef N2_USE_PASCAL_REDUCER256
    const bool eligible = e.gpu.info.cc_major == 6 && e.gpu.info.cc_minor == 1 && e.kv_mode == KV_Q8 && !e.tail.on();
    const int first_short = T > 128 && at % 16 ? 128 - at % 16 : 0;
    const int initial = reduced256, expected256 = eligible ? (Engine::NUM_PASSES - 1) * ((T - first_short) / 128) : 0;
#endif
    // An ordinary chunk takes only the last tokens through the last pass.
    e.seek(at); forget();
    q8_sliding = q8_global = 0;
    e.forward_chunk(tokens.data(), T, true, out.data());
    if (e.kv_mode == KV_Q4 || e.kv_mode == KV_FP16)
        check(!q8_sliding && !q8_global, "Q8 attention used for another cache format");
    const bool small = T <= Engine::SMALL_T;
#ifdef N2_USE_PASCAL_REDUCER256
    check(reduced256 == initial + expected256, what + " SM61 reduction count");
#endif
    const int regular = launches;
    const int expected = BLACKWELL && T >= n2_launch::KV5ExpandStart ? 36 : 0;
    check(expanded == expected && projected == expected, what + ": wrong expanded K/V launch count");
    check(last_convs(small ? 0 : std::max(0, T - 7), small ? 0 : T - 4, T), what + ": the ordinary last pass changed");
    check(x_norm.size() == 1 && x_rot.size() == 1 && out[0] == at + T - 1, what + ": the ordinary chunk finished other rows than its last");
    e.seek(at); forget();
    e.forward_chunk(tokens.data(), T, false);
#ifdef N2_USE_PASCAL_REDUCER256
    check(reduced256 == initial + 2 * expected256, what + " SM61 reduction count without head");
#endif
    check(x_norm.empty() && logits == -1, what + ": a chunk without head finished rows");

    e.seek(at); forget();
    ChunkRows rows;
    out[0] = out.back() = -5.0f;
    e.forward_chunk(tokens.data(), T, true, out.data(), 0, {}, &rows);
#ifdef N2_USE_PASCAL_REDUCER256
    check(reduced256 == initial + 2 * expected256, what + " row capture uses ordinary reduction");
#endif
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

// Exercise the first and subsequent V4 steps on either side of the long ring boundary.
static void draft_launches() {
    TestEngine e(KV_Q8, 16384, 64);
    auto& d = e.draft;
    d.start(e.gpu, 64, e.C.start);
    for (auto& w : d.W) {
        w.q.tiles = 3072 / 32; w.k.tiles = w.v.tiles = w.kc.tiles = w.vc.tiles = 1024 / 32;
        w.gate.tiles = w.up.tiles = 9216 / 32; w.down.tiles = w.o.tiles = d.H / 32;
    }
    // Each draft layer projects QKV, output, gate/up and down in that order.
    // Pascal handles four tiles per block and Polaris one. Blackwell uses
    // two for gate/up and larger K/V commits, one for the other projections.
    constexpr unsigned tiles = POLARIS ? 1 : BLACKWELL ? 2 : 4;
    constexpr unsigned step_tiles = BLACKWELL ? 1 : tiles;
    std::vector<Projection> step;
    for (int layer = 0; layer < 3; ++layer) {
        step.push_back({ 96, 32, 32, 2304, 160 / step_tiles, 1, 192 });
        step.push_back({ 72, 0, 0, 3072, 72 / step_tiles, 1, 256 });
        step.push_back({ 288, 288, 0, 2304, 576 / tiles, 1, 192 });
        step.push_back({ 72, 0, 0, 9216, 72 / step_tiles, 1, 256 });
    }
    for (int pos : { 0, 8191, 8192 }) for (int k : { 0, 1, 6 }) {
        draft_attn = draft_merge = 0;
        projections.clear();
        d.step(k, pos, 0, 0, 0, [](auto, auto, auto) {}, false);
        check(draft_attn == 3 && draft_merge == 3, "one attention and merge per draft layer");
        check(projections == step, "draft projection grids");
    }
    // At three tokens Blackwell switches from one to two K/V tiles per block.
    auto kv = [](unsigned n) -> Projection {
        const unsigned per_block = BLACKWELL && n <= 2 ? 1 : tiles;
        return { 32, 32, 0, 2304, 64 / per_block, n, 192 };
    };
    for (unsigned n : { 1, 2, 3, 4, 7, 8, 64 }) {
        projections.clear();
        d.commit(e.C.taps, 64, n, 0, n);
        check(projections == std::vector<Projection>(3, kv(n)), "draft K/V commit grids");
    }
    // Only two of the eight tokens are still needed in the two short windows.
    projections.clear();
    d.commit(e.C.taps, 64, 8, 0, 1030);
    check(projections == std::vector<Projection>{ kv(2), kv(8), kv(2) }, "windowed draft K/V commit grids");
}

// At the VRAM boundary the new K/V rows are still in staging. One position later,
// the global passes must also read a previously committed row from host memory.
static void check_q8_dispatch() {
    for (KvMode mode : { KV_Q8, KV_Q8Q4 }) {
        TestEngine e(mode, 2048, 64, 1024);
        for (int at : { 1023, 1024, 1025 }) for (int n = 1; n <= 9; ++n) {
            e.seek(at); forget();
            q8_sliding = q8_global = 0;
            e.forward_chunk(tokens.data(), n, false);
            const unsigned count = BLACKWELL && n >= 2 && n <= 8 ? n : 0;
            check(q8_sliding == 40 * count, "Q8 sliding queries");
            check(q8_global == (mode == KV_Q8 && at <= 1024 ? 8 * count : 0), "Q8 resident global queries");
        }
    }
}

// Check projections pass by pass. The grids alone cannot distinguish
// FP32 and INT8 decode, or tell which rows each piece of O will read.
static void check_polaris_int8(int passes) {
    struct Call {
        std::string name;
        std::vector<CUdeviceptr> pointers;
        std::vector<int> counts = {};
    };
    static std::vector<Call> expected;
    static size_t next;
    static std::string path;
    TestEngine e(KV_Q8, 2048, 128, 0, passes);
    for (int l = 0; l < 24; ++l) {
        auto& L = e.W.layers[l];
        CUdeviceptr at = 0x80000 + 0x1000 * l;
        for (auto* p : { &L.q_pay, &L.q_sc, &L.og_pay, &L.og_sc, &L.rel_pay, &L.rel_sc, &L.k_pay, &L.k_sc,
                         &L.v_pay, &L.v_sc, &L.o_pay, &L.o_sc, &L.q_eora_A, &L.q_eora_B, &L.o_eora_A, &L.o_eora_B })
            *p = at += 0x100;
    }
    e.gpu.cu.cuLaunchKernel = [](CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                  unsigned, CUstream, void** args, void**) {
        const auto& name = *reinterpret_cast<const std::string*>(fn);
        if (!name.starts_with("n2_i8_") && !name.starts_with("n2_attn_") &&
            !name.starts_with("n2_oproj_") && !name.starts_with("n2_eora_b_") && name != "n2_dense_quant") return OK;
        if (next == expected.size()) throw std::logic_error(path + "extra " + name);
        const auto& want = expected[next++];
        if (name != want.name) throw std::logic_error(path + "expected " + want.name + ", got " + name);
        // Each projection takes pointers, then its shape arguments.
        int i = 0;
        auto arg = [&](auto value, const char* kind) {
            check(*static_cast<decltype(value)*>(args[i]) == value, path + name + kind + std::to_string(i));
            ++i;
        };
        for (auto ptr : want.pointers) arg(ptr, " pointer ");
        for (int n : want.counts) arg(n, " count ");
        if (name == "n2_dense_quant")
            check(gx == unsigned(want.counts[0] + 3) / 4 && gy == 1 && gz == 1 && bx == 128, path + "quantization grid");
        return launch(fn, gx, gy, gz, bx, by, bz, 0, nullptr, args, nullptr);
    };
    auto run = [&](int T, bool head, bool decode = false) {
        path = std::to_string(passes) + " INT8 passes, " + (decode ? "decode" : "chunk " + std::to_string(T)) + (head ? " with head, " : " without head, ");
        expected.clear();
        next = 0;
        const auto& C = e.C;
        const auto x = decode ? e.d_x_rot : C.x_rot;
        constexpr size_t O = 3072 * sizeof(float), U = 32 * sizeof(float);
        for (int p = 0; p < Engine::NUM_PASSES; ++p) {
            const auto& L = e.W.layers[e.pass_layer[p]];
            const bool i8 = p >= Engine::NUM_PASSES - passes;
            const std::string prefix = i8 ? "n2_i8_" : "n2_", nf = L.kv_is_nf5 ? "nf5" : "nf4";
            const int xs = Engine::HIDDEN * (L.is_sliding && !e.pass_loop_idx[p] ? 1 : 3);
            // K/V still needs all rows. The final attention keeps six for the two convs, plus one for the head.
            const int n = p == Engine::NUM_PASSES - 1 && T > 8 ? 6 + head : T;
            const int skip = T - n;
            // These cases each fit one attention batch (at most 128 tokens).
            auto wide = [i8](int rows) { return !i8 && rows >= 97 ? "_wide" : ""; };
            const auto qa = L.has_eora ? L.q_eora_A : 0;
            const auto oa = L.has_eora ? L.o_eora_A : 0;
            const CUdeviceptr u = L.has_eora ? (decode ? e.d_eora_u : C.eora_u + skip * U) : 0;
            auto adapter = [](int rows) { return rows > 8 ? "n2_eora_b_batch" : rows > 1 ? "n2_eora_b_t4" : "n2_eora_b_t1"; };
            if (L.has_eora && !decode)
                expected.push_back({ adapter(n), {L.q_eora_B, C.x_norm + skip * xs * sizeof(float), u},
                                    {Engine::HIDDEN, xs, n} });
            if (i8) expected.push_back({ "n2_dense_quant", {x}, {T * xs / 128} });
            if (T <= 8) {
                expected.push_back({ prefix + "attn_qkv_" + nf + "_t" + std::to_string(T),
                    {L.q_pay, L.q_sc, L.og_pay, L.og_sc, L.rel_pay, L.rel_sc,
                     L.k_pay, L.k_sc, L.v_pay, L.v_sc,
                     x, qa, u, decode ? e.d_q_raw : C.q_raw, decode ? e.d_og_raw : C.og_raw,
                     decode ? e.d_rel_raw : C.rel_raw, decode ? e.d_k_raw : C.k_raw, decode ? e.d_v_raw : C.v_raw},
                    {xs == Engine::HIDDEN, xs, T} });
            } else {
                expected.push_back({ prefix + "attn_q_batch" + wide(n),
                    {L.q_pay, L.q_sc, L.og_pay, L.og_sc, L.rel_pay, L.rel_sc,
                     x + skip * xs * sizeof(float), qa, u, C.q_raw + skip * O,
                     C.og_raw + skip * O, C.rel_raw + skip * 384 * sizeof(float)}, {xs, n} });
                expected.push_back({ prefix + "attn_kv_batch_" + nf + wide(T),
                    {L.k_pay, L.k_sc, L.v_pay, L.v_sc, x, C.k_raw, C.v_raw},
                    {xs == Engine::HIDDEN, xs, T} });
            }
            const auto rot = decode ? e.d_o_rot : C.o_rot + skip * O;
            if (L.has_eora) {
                if (decode) expected.push_back({ "n2_eora_b_rotate", {L.o_eora_B, e.d_o_unrot, u, e.d_o_mid, L.Q_o_in, rot} });
                else {
                    // Attention covers whole 16-row groups. O consumes only the retained suffix.
                    const int first = skip / 16 * 16;
                    expected.push_back({ adapter(T - first), {L.o_eora_B, C.o_unrot, C.eora_u + first * U},
                                         {3072, 3072, T - first} });
                }
            }
            if (i8) expected.push_back({ "n2_dense_quant", {rot}, {n * 3072 / 128} });
            if (decode) expected.push_back({ prefix + "oproj_sconv_resid_1tok",
                {L.o_pay, L.o_sc, rot, oa, u, L.post_attn_conv, e.passes[p].o_sconv, e.d_hidden, e.d_resid} });
            else if (n > 8) expected.push_back({ prefix + "oproj_batch" + wide(n),
                {L.o_pay, L.o_sc, rot, oa, u, C.o_out}, {n} });
            else {
                // Input and adapter start at skip. Output is compact, starting at row zero.
                auto piece = [&](int t, int rows) {
                    expected.push_back({ prefix + "oproj_t" + std::to_string(rows),
                        {L.o_pay, L.o_sc, rot + t * O, oa, u ? u + t * U : 0, C.o_out + t * ROW} });
                };
                const int first = n > (i8 ? 4 : 7) ? (n + 1) / 2 : n;
                piece(0, first);
                if (first < n) piece(first, n - first);
            }
        }
        e.reset_cache(); forget();
        if (decode) e.forward_1tok(tokens[0], head);
        else e.forward_chunk(tokens.data(), T, head);
        check(next == expected.size(), path + "missing Polaris projection");
    };
    for (bool head : { false, true }) {
        run(1, head, true);
        for (int n : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 65, 97 }) run(n, head);
    }
    e.W.layers[e.pass_layer[Engine::NUM_PASSES - 1]].has_eora = true;   // exercise both offsets together
    run(9, true);
    run(65, true);
}

// Check the real Q and O dispatch for every tail size, including partial pairs.
static void check_polaris_dense() {
    TestEngine e(KV_Q8, 2048, Engine::MAX_CHUNK);
    struct Grid {
        CUfunction fn;
        unsigned x, y, z, bx, by, bz;
        bool operator==(const Grid&) const = default;
    };
    static std::vector<Grid> calls;
    e.gpu.cu.cuLaunchKernel = [](CUfunction fn, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by, unsigned bz,
                                  unsigned, CUstream, void**, void**) {
        calls.push_back({ fn, x, y, z, bx, by, bz });
        return OK;
    };
    for (int n = 1; n <= Engine::MAX_CHUNK; ++n) for (bool output : { false, true }) {
        const bool wide = (97 <= n && n <= 128) || (161 <= n && n <= 192) || n >= 225;
        const unsigned nt = wide ? 64 : 32, tiles = (n + nt - 1) / nt;
        const unsigned rows = (output ? 2304 : 3072 + 3072 + 384) / (wide ? 128 : 64);
        const unsigned x = wide && tiles % 2 == 0 ? 2 : tiles;
        const auto name = output ? (wide ? "n2_oproj_batch_wide" : "n2_oproj_batch")
                                 : (wide ? "n2_attn_q_batch_wide" : "n2_attn_q_batch");
        calls.clear();
        e.project_dense(output, n, nullptr);
        check(calls == std::vector<Grid>{ { e.gpu.get_fn(name), x, rows, tiles / x, 256, 1, 1 } },
              std::string(name) + " grid for " + std::to_string(n) + " tokens");
    }
}

int main() {
    try {
        // Check prompt tails on both projection paths and with a narrower chunk cap.
        for (bool int8 : {false, true}) {
            auto next = [=](size_t n) { return Engine::next_chunk(7, n, 1024, int8); };
            check(next(10) == 8 && next(11) == (POLARIS && !int8 ? 11 : 8), "small prompt boundary");
            check(next(16) == (POLARIS && !int8 ? 16 : 8) && next(17) == 17, "two small batches");
            for (size_t n : {32, 64, 96, 128, 160, 224, 256, 288, 320, 352, 512, 992}) {
                const bool single = POLARIS && (n % 64 == 0 || (!int8 && n <= 128));
                check(next(n) == n && next(n + 2) == n + 2, "full projection tile and two extra rows");
                check(next(n + 1) == (single ? n : n + 1), "one extra row");
            }
            check(Engine::next_chunk(959, 65, 512, int8, 1024) == (POLARIS ? 64 : 65), "resident last token");
            check(Engine::next_chunk(960, 65, 512, int8, 1024) == 65, "first RAM token");
            check(Engine::next_chunk(4096, 65, 512, int8, 1024) == 65, "no extra K/V fetch");
            for (size_t n = 9; n <= 16; ++n) {
                const size_t crossing = POLARIS && !int8 && n > 10 ? n : 8;
                check(Engine::next_chunk(1016, n, 512, int8, 1024) == crossing, "crossing into RAM");
                check(Engine::next_chunk(1024, n, 512, int8, 1024) == crossing, "empty RAM tail");
                check(Engine::next_chunk(4096, n, 512, int8, 1024) == (POLARIS && !int8 ? n : 8), "existing RAM tail");
            }
            check(Engine::next_chunk(7, 65, 32, int8) == 25 && Engine::next_chunk(7, 33, 7, int8) == 7, "chunk cap");
        }
        draft_launches();
        check_q8_dispatch();
        if constexpr (POLARIS) {
            check_polaris_dense();
            for (int passes : { 0, 1, 24, Engine::NUM_PASSES }) check_polaris_int8(passes);
        }
        if constexpr (BLACKWELL) {
            // Capture every row to prevent the last pass from shortening the expert range.
            TestEngine e(KV_Q8, 2048, 64);
            for (int limit : { 0, Engine::SMALL_T }) for (int n = 1; n <= 9; ++n) {
                e.small_t = limit;
                e.reset_cache(); forget();
                short_gu = short_dn = 0;
                ChunkRows rows;
                e.forward_chunk(tokens.data(), n, true, out.data(), 0, {}, &rows);
                const int count = limit && n >= 2 && n <= 8 ? Engine::NUM_PASSES : 0;
                check(short_gu == count && short_dn == count, "missing or extra short expert projections");
            }
        }
        for (KvMode mode : { KV_Q8, KV_Q4, KV_Q8Q4, KV_FP16 }) {
            const int ctx = 2200;
            TestEngine e(mode, ctx, 256);
            for (int T : { 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 48, 63, 64, 65, 96, 127, 129, 159, 255, 256 })
                for (int at : { 0, 5, 16, 1023, 1024, ctx - T }) one_chunk(e, at, T, kv_mode_name(mode));
        }
        for (int cap : { 2, 9, 32, 33, 37, Engine::MAX_CHUNK }) {
            TestEngine e(KV_Q8, 2200, cap);
            for (int T : { 1, cap / 2, cap - 1, cap }) if (T) for (int at : { 0, 1000, 2200 - T }) one_chunk(e, at, T, "capacity " + std::to_string(cap));
        }
        if constexpr (BLACKWELL) {
            TestEngine e(KV_Q8, 2200, Engine::MAX_CHUNK);
            for (int T : { 511, 512, 513, 895, 896, 897 })
                one_chunk(e, 0, T, "expanded K/V " + std::to_string(T));
        }
#ifdef N2_USE_PASCAL_REDUCER256
        for (int cc : { 60, 61, 62, 75 }) for (KvMode mode : { KV_Q8, KV_Q8Q4 }) {
            TestEngine e(mode, 2200, 256);
            e.gpu.info.cc_major = cc / 10;
            e.gpu.info.cc_minor = cc % 10;
            e.bind_session_kernels();
            check(bool(e.fn_gqa_reduce_h8q3_256) == (cc == 61), "SM61 reducer binding");
            one_chunk(e, 15, 128, "one full attention batch");
            one_chunk(e, 15, 241, "short then full attention batch");
            one_chunk(e, 0, 256, "two full attention batches");
        }
        // V4 can consume the four taps once the last pass is complete. Verify
        // actual reducer launches and their arguments, including on partial reads.
        for (KvMode mode : { KV_Q8, KV_Q4, KV_Q8Q4, KV_FP16 }) {
            TestEngine e(mode, 16384, 1024);
            e.gpu.info.cc_major = 6;
            e.gpu.info.cc_minor = 1;
            e.bind_session_kernels();
            image::Album album;
            e.album = &album;
            auto run = [&](int pos, int count, int until, int groups, bool head = true) {
                e.seek(pos); forget();
                const int before = reduced256;
                e.forward_chunk(tokens.data(), count, head, nullptr, until);
                check(reduced256 - before == groups * (Engine::NUM_PASSES - 1), "V4 prompt reduction count");
                check(e.pos == pos + count, "V4 prompt advance");
            };
            run(0, 128, 128, 0);       // plain HTTP still has an album
            e.draft.start(e.gpu, e.chunk_cap, e.C.shared);
            for (auto& layer : e.draft.W) layer.kc.tiles = layer.vc.tiles = 32;
            e.draft_on = true;
            run(0, 1024, 2049, mode == KV_Q8 ? 8 : 0, false);
            if (mode != KV_Q8) continue;
            run(1024, 1024, 2048, 8);
            run(1, 1024, 1025, 7);     // 127, seven full groups, one
            run(1, 128, 129, 0);
            run(0, 127, 127, 0);
            run(0, 128, 128, 1);
            run(0, 129, 129, 1);
            run(0, 128, 0, 0);         // direct warm-up
            run(0, 256, 255, 0);
            run(0, 8, 8, 0);
            album.pictures.emplace_back();
            run(0, 256, 256, 0);
            e.album = nullptr;
            run(0, 256, 256, 2);
            e.W.offloaded_moe_layers = 1;
            run(0, 256, 256, 0);
            e.W.offloaded_moe_layers = 0;
            const auto saved = e.draft.fused;
            e.draft.fused = e.C.start;
            run(0, 128, 128, 0);
            e.draft.fused = saved;
            e.draft.batch = 512;
            run(0, 128, 128, 0);
            e.draft.batch = e.chunk_cap;
            run(0, 1024, 10000, 8, false);  // draft rows older than every window
            e.attn_batch = 64;
            run(0, 256, 256, 0);
            e.attn_batch = 128;
            e.reset_cache(); forget();
            refuses(e, [&] { e.forward_chunk(tokens.data(), 256, true, nullptr, 256, {4096, 16}); }, "no prompt snapshot arena");
            ChunkRows rows;
            refuses(e, [&] { e.forward_chunk(tokens.data(), 128, true, nullptr, 128, {}, &rows); }, "V4 captured rows");
        }
        for (int vram : { 0, 2048 }) {
            TestEngine e(KV_Q8, 16384, vram ? 1024 : 512, vram);
            e.gpu.info.cc_major = 6;
            e.gpu.info.cc_minor = 1;
            e.bind_session_kernels();
            e.draft.start(e.gpu, e.chunk_cap, e.C.shared);
            for (auto& layer : e.draft.W) layer.kc.tiles = layer.vc.tiles = 32;
            e.draft_on = true;
            const int before = reduced256;
            forget();
            e.forward_chunk(tokens.data(), 256, true, nullptr, 256);
            check(before == reduced256, "V4 small buffer and streamed K/V");
        }
#endif
        // Graphs and saved prefixes must keep the pass count chosen at session creation.
        if constexpr (Engine::INT8_PROJECTIONS) for (int passes : { 0, 24, Engine::NUM_PASSES }) {
            TestEngine e(KV_Q8, 2200, 256, 0, passes);
            e.bind_int8_kernels();
            e.int8_passes = passes ? 0 : Engine::NUM_PASSES;
            refuses(e, [&] { e.bind_int8_kernels(); }, "changed INT8 pass count");
            check(e.int8_count() == passes && e.int8_pass(47) == (passes != 0), "stable INT8 dispatch");
        }
        // INT8 passes overwrite the buffer the rotated rows end up in, with and without capture.
        if constexpr (Engine::INT8_PROJECTIONS) for (int passes : { 1, 24, Engine::NUM_PASSES }) {
            TestEngine e(KV_Q8, 2200, 256, 0, passes);
            for (int T : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 63, 64, 65, 129, 159, 256 })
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
            forget();
            e.forward_chunk(tokens.data(), 80, true, out.data());
            check(e.pos == 80, "the same chunk without rows");
            if constexpr (BLACKWELL)
                check(expanded == 36 && projected == 36 && !packed_nf5, "a borrowed chunk with room for both NF5 matrices");
        }
        if constexpr (BLACKWELL) {
            // Same 80 tokens, but only K would fit before the staging buffers. Both must stay packed.
            TestEngine e(KV_Q8, 8192, 48, 1024);
            const auto end = e.C.start + e.chunk_bytes_total;
            const auto after_k = e.wide.k_stage + n2_launch::KV5MatrixBytes;
            check(e.wide.cap >= 80 && after_k <= end && after_k + n2_launch::KV5MatrixBytes > end, "expected room for K alone");
            forget();
            e.forward_chunk(tokens.data(), 80, true, out.data());
            check(!expanded && !projected && packed_nf5 == 36, "a borrowed chunk without room for both NF5 matrices");
        }
    } catch (const std::exception& e) { check(false, e.what()); }
    printf(failed ? "%d of %ld checks FAILED\n" : "%d failures in %ld checks (%s)\n", failed, checks, n2_launch::Edition);
    return failed != 0;
}
