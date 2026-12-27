#pragma once
// Neutrino-2-Draft: Fermion Research's 131 MB speculative drafting head, run on the target engine's GPU context.
// Reads the FEAG3M01 container (neutrino-2-draft-mac-v4.weights). See the kernels under NEUTRINO-2-DRAFT.
#include <fstream>
#include <map>
#include "cuda_drv.h"
#include "json.h"
#include "state_store.h"

struct DraftHead {
    static constexpr int H = 2304, MAX_STEPS = 7, WIN[3] = { 1024, 8192, 1024 };
    static constexpr int DRAFT_VOCAB = 32768 + 58;
    struct Mat { CUdeviceptr pay = 0, sc = 0, out = 0; int tiles = 0, pad = 0; };
    struct Layer {
        CUdeviceptr in_norm, post_norm, q_norm, k_norm, k_norm_ctx, k_ring, v_ring, own_k, own_v;
        Mat q, k, v, kc, vc, o, gate, up, down;
        int cap;
    } L[3];
    struct Out { float p; int id; };

    GpuContext* gpu = nullptr;
    CUdeviceptr tap_norm = 0, fuse_w = 0, fuse_out_norm = 0, step_bias = 0, gate_tgt = 0, gate_rec = 0, rec_norm = 0, norm_w = 0;
    CUdeviceptr fused = 0, k_raw = 0, v_raw = 0, x = 0, h = 0, emb = 0, fin = 0, q_raw = 0, q = 0, part = 0, part_ml = 0;
    CUdeviceptr o_in = 0, o_out = 0, g = 0, u = 0, dn = 0, x_norm = 0, x_rot = 0, logits = 0, top_part = 0, top = 0, d_args = 0;
    CUfunction f_fuse, f_gemv, f_ctx, f_compose, f_norm, f_add_rmsnorm_r51, f_prep, f_attn, f_merge, f_swiglu, f_top1, f_top2;
    CUgraphExec step_graph[2] = { nullptr, nullptr };
    float* h_emb = nullptr;
    Out* h_out = nullptr;
    volatile int* h_args = nullptr;
    int batch = 0;
    uint64_t bytes = 0;
    uint64_t identity = 0;

    ~DraftHead() {
        if (gpu) {
            for (auto& g_ : step_graph) if (g_) { gpu->cu.cuGraphExecDestroy(g_); g_ = nullptr; }
        }
    }

    // scratch: 11 * 1024 floats per token of a batch, only in use while a call of commit() or step() runs on the GPU
    void load(GpuContext& g_, const std::string& path, int max_batch, int /*vocab*/, CUdeviceptr scratch) {
        gpu = &g_; batch = max_batch; auto& cu = gpu->cu;
        const uint64_t before = gpu->vram_allocated;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open drafter " + path);
        char magic[8] = {}; uint64_t n = 0;
        f.read(magic, 8); f.read((char*)&n, 8);
        if (memcmp(magic, "FEAG3M01", 8) != 0 || n > (1u << 20)) throw std::runtime_error("not a Neutrino-2-Draft (FEAG3M01) file: " + path);
        std::string js((size_t)n, '\0'); f.read(js.data(), (std::streamsize)n);
        const json::Value m = json::parse(js);
        StateStore::Hash hash;
        hash.update(js.data(), js.size());
        std::map<std::string, std::pair<uint64_t, uint64_t>> ent;
        for (auto& kv : m.obj) if (kv.second.is_array()) for (auto& e : kv.second.arr) {
            const json::Value *nm = e.find("name"), *off = e.find("offset"), *nb = e.find("nbytes");
            if (nm && off && nb) ent[nm->str] = { (uint64_t)off->num(), (uint64_t)nb->num() };
        }
        std::vector<char> buf;
        auto read = [&](const std::string& name, uint64_t want) {
            auto it = ent.find(name);
            if (it == ent.end() || it->second.second != want) throw std::runtime_error("drafter tensor missing or of unexpected size: " + name);
            buf.resize((size_t)want); f.seekg((std::streamoff)it->second.first); f.read(buf.data(), (std::streamsize)want);
            if (!f) throw std::runtime_error("drafter file is truncated at " + name);
            hash.update(buf.data(), buf.size());
        };
        auto up = [&](const std::string& name, uint64_t want) {
            read(name, want); CUdeviceptr d = gpu->alloc((size_t)want, name.c_str());
            cu.check(cu.cuMemcpyHtoD_v2(d, buf.data(), (size_t)want), name.c_str()); return d;
        };
        auto up_rows = [&](std::initializer_list<const char*> names) {      // [n][2304] from separate vectors
            CUdeviceptr d = gpu->alloc(names.size() * H * 4, "draft_rows"); size_t i = 0;
            for (auto nm : names) { read(nm, H * 4); cu.check(cu.cuMemcpyHtoD_v2(d + (i++) * H * 4, buf.data(), H * 4), nm); }
            return d;
        };
        auto mat = [&](const std::string& name, int rows, int cols, CUdeviceptr out) {
            Mat r; r.pay = up(name + ".pay", (uint64_t)rows * cols / 2); r.sc = up(name + ".sc", (uint64_t)rows * (cols / 128) * 2);
            r.out = out; r.tiles = rows / 32; return r;
        };
        auto F = [&](size_t floats, const char* tag) { return gpu->alloc(floats * 4, tag); };
        fused = scratch; k_raw = fused + (uint64_t)4 * batch * H * 4; v_raw = k_raw + (uint64_t)batch * 1024 * 4;
        x = F(H, "d_x"); h = F(H, "d_h"); fin = F(H, "d_fin"); q_raw = F(3072, "d_qraw"); q = F(3072, "d_q");
        part = F(24 * 8 * 128, "d_part"); part_ml = F(24 * 8 * 2, "d_ml"); o_in = F(3072, "d_oin"); o_out = F(H, "d_o");
        g = F(9216, "d_g"); u = F(9216, "d_u"); dn = F(H, "d_dn"); x_norm = F(H, "d_xn"); x_rot = F(H, "d_xr");
        logits = F(DRAFT_VOCAB, "d_logits"); top_part = F(192, "d_tp"); top = F(2, "d_top");
        tap_norm = up_rows({ "tap_norm.0", "tap_norm.1", "tap_norm.2", "tap_norm.3" });
        fuse_w = up("fuse_ch_weight", 16 * H * 4);
        fuse_out_norm = up_rows({ "E0.dflare_norm", "E1.dflare_norm", "E2.dflare_norm", "input_dflare_norm" });
        step_bias = up("step_bias", H * 4); gate_tgt = up("gate_tgt", H * 4); gate_rec = up("gate_rec", H * 4);
        rec_norm = up("rec_norm", H * 4); norm_w = up("norm.weight", H * 4);
        for (int i = 0; i < 3; ++i) {
            const std::string e = "E" + std::to_string(i) + "."; Layer& l = L[i];
            l.in_norm = up(e + "in_norm", H * 4); l.post_norm = up(e + "post_norm", H * 4);
            l.q_norm = up(e + "q_norm", 512); l.k_norm = up(e + "k_norm", 512); l.k_norm_ctx = up(e + "k_norm_ctx", 512);
            l.q = mat(e + "attn.q_proj", 3072, H, q_raw); l.k = mat(e + "attn.k_proj", 1024, H, k_raw); l.v = mat(e + "attn.v_proj", 1024, H, v_raw);
            l.kc = mat(e + "attn.k_proj_ctx", 1024, H, k_raw); l.vc = mat(e + "attn.v_proj_ctx", 1024, H, v_raw);
            l.o = mat(e + "attn.o_proj", H, 3072, o_out);
            l.gate = mat(e + "mlp.gate_proj", 9216, H, g); l.up = mat(e + "mlp.up_proj", 9216, H, u); l.down = mat(e + "mlp.down_proj", H, 9216, dn);
            l.cap = WIN[i];
            l.k_ring = gpu->alloc((size_t)l.cap * 1024 * 2, "d_kring"); l.v_ring = gpu->alloc((size_t)l.cap * 1024 * 2, "d_vring");
            l.own_k = F((MAX_STEPS + 1) * 1024, "d_ok"); l.own_v = F((MAX_STEPS + 1) * 1024, "d_ov");
        }
        f_fuse = gpu->get_fn("n2d_fuse"); f_gemv = gpu->get_fn("n2d_gemv"); f_ctx = gpu->get_fn("n2d_ctx_store"); f_compose = gpu->get_fn("n2d_compose");
        f_norm = gpu->get_fn("n2d_add_norm"); f_add_rmsnorm_r51 = gpu->get_fn("n2d_add_rmsnorm_r51"); f_prep = gpu->get_fn("n2d_qkv_prep");
        f_attn = gpu->get_fn("n2d_attn"); f_merge = gpu->get_fn("n2d_attn_merge");
        f_swiglu = gpu->get_fn("n2d_swiglu"); f_top1 = gpu->get_fn("n2d_top1"); f_top2 = gpu->get_fn("n2d_top1_merge");
        void* hp = nullptr; emb = gpu->alloc_mapped_host(H * 4 + 128, &hp, "draft_io");   // embedding + out + {k, anchor, pos}
        h_emb = (float*)hp; h_out = (Out*)(h_emb + H);
        h_args = (volatile int*)(h_emb + H + 8);
        d_args = emb + (uint64_t)(H + 8) * 4;
        cu.check(cu.cuStreamSynchronize(gpu->stream), "draft load"); bytes = gpu->vram_allocated - before;
        identity = hash.finish();
    }

    void run(CUfunction f, unsigned gx, unsigned gy, unsigned block, void** a) {
        gpu->cu.check(gpu->cu.cuLaunchKernel(f, gx, gy, 1, block, 1, 1, 0, gpu->stream, a, nullptr), "draft kernel");
    }
    void gemv(Mat a, Mat b, Mat c, CUdeviceptr in, int stride, int groups, int warps, int T = 1) {
        int gpw = groups / warps; void* p[] = { &a, &b, &c, &in, &stride, &groups, &gpw };
        run(f_gemv, (unsigned)(a.tiles + b.tiles + c.tiles) / 2, (unsigned)T, (unsigned)warps * 32, p);
    }
    // First of the T tokens at positions pos.. that a draft can look at once the text has reached `until`.
    static int first_needed(int pos, int T, int until, int win = std::max({ WIN[0], WIN[1], WIN[2] })) { return std::clamp(until - win - pos, 0, T); }
    // Add T <= batch tokens at positions pos.. that the target has accepted. taps: [4][tap_stride][2304]. until: see first_needed().
    void commit(CUdeviceptr taps, int tap_stride, int T, int pos, int until) {
        const int t0 = first_needed(pos, T, until);
        if (t0 == T) return;
        taps += (uint64_t)t0 * H * 4;
        void* a[] = { &taps, &tap_stride, &tap_norm, &fuse_w, &fuse_out_norm, &fused, &batch };
        run(f_fuse, 4, (unsigned)(T - t0), 256, a);
        for (int i = 0; i < 3; ++i) {
            const int t = first_needed(pos, T, until, WIN[i]); int at = pos + t;
            if (t == T) continue;
            gemv(L[i].kc, L[i].vc, Mat{}, fused + ((uint64_t)i * batch + t - t0) * H * 4, H, 18, 6, T - t);
            void* s[] = { &k_raw, &v_raw, &L[i].k_norm_ctx, &L[i].k_ring, &L[i].v_ring, &L[i].cap, &at };
            run(f_ctx, 8, (unsigned)(T - t), 128, s);
        }
        gpu->cu.check(gpu->cu.cuMemcpyDtoDAsync_v2(fin, fused + ((uint64_t)3 * batch + T - 1 - t0) * H * 4, H * 4, gpu->stream), "draft fin");
    }
    // Draft step k (0-based) after the token embedded in h_emb; anchor = last committed position.
    // head(x_norm, x_rot, logits) runs the target's output head for the compact draft vocabulary (32,826 contiguous rows).
    // Uses 2 pre-captured CUDA Graphs (k==0 and k>0), collapsing 35 ungraphed launches/draft-token -> 1 cuGraphLaunch!
    template <class Head> Out step(int k, int anchor, CUdeviceptr head_sg, CUdeviceptr head_Q, CUdeviceptr inv_perm, Head&& head, bool use_graphs = true) {
        auto& cu = gpu->cu;
        h_args[0] = k; h_args[1] = anchor; h_args[2] = anchor + 1 + k;
        const int gi = k ? 1 : 0;
        auto emit_step = [&]() {
            CUdeviceptr null = 0;
            { void* a[] = { &emb, &step_bias, gi ? &gate_rec : &gate_tgt, gi ? &x : &fin, gi ? &rec_norm : &null, &x }; run(f_compose, 1, 1, 256, a); }
            CUdeviceptr add = 0;
            for (int i = 0; i < 3; ++i) {
                Layer& l = L[i];
                { void* a[] = { &x, &add, &l.in_norm, &h }; run(f_norm, 1, 1, 256, a); }
                gemv(l.q, l.k, l.v, h, H, 18, 6);
                { void* a[] = { &q_raw, &k_raw, &v_raw, &l.q_norm, &l.k_norm, &q, &l.own_k, &l.own_v, &d_args }; run(f_prep, 40, 1, 128, a); }
                int win = WIN[i], splits = win / 1024;
                { void* a[] = { &q, &l.k_ring, &l.v_ring, &l.own_k, &l.own_v, &part, &part_ml, &l.cap, &win, &d_args }; run(f_attn, 8, (unsigned)splits, 128, a); }
                { void* a[] = { &part, &part_ml, &o_in, &splits }; run(f_merge, 24, 1, 128, a); }
                gemv(l.o, Mat{}, Mat{}, o_in, 3072, 24, 8);
                { void* a[] = { &x, &o_out, &l.post_norm, &h }; run(f_norm, 1, 1, 256, a); }
                gemv(l.gate, l.up, Mat{}, h, H, 18, 6);
                { void* a[] = { &g, &u }; run(f_swiglu, 36, 1, 256, a); }
                gemv(l.down, Mat{}, Mat{}, g, 9216, 72, 8);
                add = dn;
            }
            { void* a[] = { &x, &add, &norm_w, &head_sg, &head_Q, &x_norm, &x_rot }; run(f_add_rmsnorm_r51, 1, 1, 256, a); }
            head(x_norm, x_rot, logits);
            int vocab = DRAFT_VOCAB, n_blks = 64;
            { void* a[] = { &logits, &top_part, &vocab }; run(f_top1, (unsigned)n_blks, 1, 256, a); }
            { void* a[] = { &top_part, &inv_perm, &n_blks, &top }; run(f_top2, 1, 1, 32, a); }
            cu.check(cu.cuMemcpyDtoHAsync_v2(h_out, top, 8, gpu->stream), "draft top");
        };
        if (use_graphs && cu.has_graphs) {
            if (!step_graph[gi]) {
                cu.check(cu.cuStreamSynchronize(gpu->stream), "draft pre-capture");
                if (cu.cuStreamBeginCapture_v2(gpu->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
                    CUgraph gr = nullptr;
                    try { emit_step(); } catch (...) { cu.cuStreamEndCapture(gpu->stream, &gr); if (gr) cu.cuGraphDestroy(gr); throw; }
                    if (cu.cuStreamEndCapture(gpu->stream, &gr) == CUDA_SUCCESS && gr) {
                        if (cu.cuGraphInstantiateWithFlags) cu.cuGraphInstantiateWithFlags(&step_graph[gi], gr, 0ULL);
                        else cu.cuGraphInstantiate_v2(&step_graph[gi], gr, nullptr, nullptr, 0);
                        cu.cuGraphDestroy(gr);
                    }
                }
            }
            if (step_graph[gi]) cu.check(cu.cuGraphLaunch(step_graph[gi], gpu->stream), "draft graph launch");
            else emit_step();
        } else {
            emit_step();
        }
        gpu->wait(gpu->stream, "draft step");
        return *h_out;
    }
};
