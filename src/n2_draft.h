#pragma once
// Neutrino-2-Draft: Fermion Research's 131 MB speculative drafting head, run on the target engine's GPU context.
// Reads the FEAG3M01 container (neutrino-2-draft-mac-v4.weights). See the kernels under NEUTRINO-2-DRAFT.
#include <fstream>
#include <map>
#include "cuda_drv.h"
#include "n2_launch.h"
#include "json.h"
#include "state_store.h"

// The drafter's tensors. No kernel writes to them, so sessions on one context can share the owner's buffers and only copy these handles.
struct DraftWeights {
    static constexpr int H = 2304;
    struct Packed { CUdeviceptr pay = 0, sc = 0; int tiles = 0; };
    struct LayerWeights {
        CUdeviceptr in_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0, k_norm_ctx = 0;
        Packed q, k, v, kc, vc, o, gate, up, down;
    } W[3];
    CUdeviceptr tap_norm = 0, fuse_w = 0, fuse_out_norm = 0, step_bias = 0, gate_tgt = 0, gate_rec = 0, rec_norm = 0, norm_w = 0;
    uint64_t identity = 0;

    // VRAM that upload() takes. Every size is a multiple of the allocator's 256 bytes.
    static constexpr uint64_t vram_bytes() {
        auto mat = [](uint64_t rows, uint64_t cols) { return rows * cols / 2 + rows * (cols / 128) * 2; };
        const uint64_t layer = 2 * H * 4 + 3 * 512 + mat(3072, H) + 4 * mat(1024, H) + mat(H, 3072) + 2 * mat(9216, H) + mat(H, 9216);
        return 3 * layer + (4 + 16 + 4 + 5) * H * 4;
    }

    void upload(GpuContext& gpu, const std::string& path) {
        auto& cu = gpu.cu;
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
            read(name, want); CUdeviceptr d = gpu.alloc((size_t)want, name.c_str());
            cu.check(cu.cuMemcpyHtoD_v2(d, buf.data(), (size_t)want), name.c_str()); return d;
        };
        auto up_rows = [&](std::initializer_list<const char*> names) {      // [n][2304] from separate vectors
            CUdeviceptr d = gpu.alloc(names.size() * H * 4, "draft_rows"); size_t i = 0;
            for (auto nm : names) { read(nm, H * 4); cu.check(cu.cuMemcpyHtoD_v2(d + (i++) * H * 4, buf.data(), H * 4), nm); }
            return d;
        };
        auto mat = [&](const std::string& name, int rows, int cols) {
            Packed r; r.pay = up(name + ".pay", (uint64_t)rows * cols / 2); r.sc = up(name + ".sc", (uint64_t)rows * (cols / 128) * 2);
            r.tiles = rows / 32; return r;
        };
        tap_norm = up_rows({ "tap_norm.0", "tap_norm.1", "tap_norm.2", "tap_norm.3" });
        fuse_w = up("fuse_ch_weight", 16 * H * 4);
        fuse_out_norm = up_rows({ "E0.dflare_norm", "E1.dflare_norm", "E2.dflare_norm", "input_dflare_norm" });
        step_bias = up("step_bias", H * 4); gate_tgt = up("gate_tgt", H * 4); gate_rec = up("gate_rec", H * 4);
        rec_norm = up("rec_norm", H * 4); norm_w = up("norm.weight", H * 4);
        for (int i = 0; i < 3; ++i) {
            const std::string e = "E" + std::to_string(i) + "."; LayerWeights& w = W[i];
            w.in_norm = up(e + "in_norm", H * 4); w.post_norm = up(e + "post_norm", H * 4);
            w.q_norm = up(e + "q_norm", 512); w.k_norm = up(e + "k_norm", 512); w.k_norm_ctx = up(e + "k_norm_ctx", 512);
            w.q = mat(e + "attn.q_proj", 3072, H); w.k = mat(e + "attn.k_proj", 1024, H); w.v = mat(e + "attn.v_proj", 1024, H);
            w.kc = mat(e + "attn.k_proj_ctx", 1024, H); w.vc = mat(e + "attn.v_proj_ctx", 1024, H);
            w.o = mat(e + "attn.o_proj", H, 3072);
            w.gate = mat(e + "mlp.gate_proj", 9216, H); w.up = mat(e + "mlp.up_proj", 9216, H); w.down = mat(e + "mlp.down_proj", H, 9216);
        }
        // Copies from pageable memory can return before they arrive, and no session's stream waits for the one they are on.
        cu.check(cu.cuStreamSynchronize(nullptr), "draft weights");
        identity = hash.finish();       // set once every tensor is in place
    }
};

struct DraftHead : DraftWeights {
    static constexpr int MAX_STEPS = 7, WIN[3] = { 1024, 8192, 1024 };
    static constexpr int DRAFT_VOCAB = 32768 + 58;
    // A matrix and where its product goes, as the kernel takes them.
    struct Mat {
        CUdeviceptr pay = 0, sc = 0, out = 0; int tiles = 0, pad = 0;
        Mat() = default;
        Mat(const Packed& m, CUdeviceptr to) : pay(m.pay), sc(m.sc), out(to), tiles(m.tiles) {}
    };
    struct Layer { CUdeviceptr k_ring, v_ring, own_k, own_v; int cap; } L[3];
    struct Out { float p; int id; };

    GpuContext* gpu = nullptr;
    CUdeviceptr fused = 0, k_raw = 0, v_raw = 0, x = 0, h = 0, emb = 0, fin = 0, q_raw = 0, q = 0, part = 0, part_ml = 0;
    CUdeviceptr o_in = 0, o_out = 0, g = 0, u = 0, dn = 0, x_norm = 0, x_rot = 0, logits = 0, top_part = 0, top = 0, d_args = 0;
    CUfunction f_fuse, f_gemv, f_ctx, f_compose, f_norm, f_add_rmsnorm_r51, f_prep, f_attn, f_merge, f_swiglu, f_top1, f_top2;
    GpuContext::Graph step_graph[2];
    float* h_emb = nullptr;
    Out* h_out = nullptr;
    volatile int* h_args = nullptr;
    int batch = 0;

    // scratch: 11 * 1024 floats per token of a batch, only in use while a call of commit() or step() runs on the GPU
    void load(GpuContext& g_, const std::string& path, int max_batch, CUdeviceptr scratch) {
        upload(g_, path);
        start(g_, max_batch, scratch);
    }
    // For another session on the owner's context. The owner has to outlive it.
    void attach(GpuContext& g_, const DraftWeights& owner, int max_batch, CUdeviceptr scratch) {
        if (!owner.identity) throw std::logic_error("the drafter to share is not loaded");
        static_cast<DraftWeights&>(*this) = owner;
        start(g_, max_batch, scratch);
    }

    // The session's own state, scratch and host buffers.
    void start(GpuContext& g_, int max_batch, CUdeviceptr scratch) {
        gpu = &g_; batch = max_batch;
        auto F = [&](size_t floats, const char* tag) { return gpu->alloc(floats * 4, tag); };
        fused = scratch; k_raw = fused + (uint64_t)4 * batch * H * 4; v_raw = k_raw + (uint64_t)batch * 1024 * 4;
        x = F(H, "d_x"); h = F(H, "d_h"); fin = F(H, "d_fin"); q_raw = F(3072, "d_qraw"); q = F(3072, "d_q");
        part = F(24 * 8 * 128, "d_part"); part_ml = F(24 * 8 * 2, "d_ml"); o_in = F(3072, "d_oin"); o_out = F(H, "d_o");
        g = F(9216, "d_g"); u = F(9216, "d_u"); dn = F(H, "d_dn"); x_norm = F(H, "d_xn"); x_rot = F(H, "d_xr");
        logits = F(DRAFT_VOCAB, "d_logits"); top_part = F(192, "d_tp"); top = F(2, "d_top");
        for (int i = 0; i < 3; ++i) {
            Layer& l = L[i];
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
    }

    void run(CUfunction f, unsigned gx, unsigned gy, unsigned block, void** a) {
        gpu->cu.check(gpu->cu.cuLaunchKernel(f, gx, gy, 1, block, 1, 1, 0, gpu->stream, a, nullptr), "draft kernel");
    }
    void gemv(Mat a, Mat b, Mat c, CUdeviceptr in, int cols, int T = 1) {
        void* p[] = { &a, &b, &c, &in, &cols };
        // On Blackwell use one tile per block for output/down (72 tiles), QKV (160)
        // and 1-2 token K/V commits (64 per token). Reuse inputs across two tiles
        // for gate/up and larger commits, where there are already enough blocks.
        const int tiles = a.tiles + b.tiles + c.tiles;
        const int rows = BLACKWELL && (cols != H || tiles * T <= 160) ? 1 : n2_launch::DraftRows;
        run(f_gemv, tiles / rows, T, cols == H ? 192 : 256, p);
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
            gemv({ W[i].kc, k_raw }, { W[i].vc, v_raw }, {}, fused + ((uint64_t)i * batch + t - t0) * H * 4, H, T - t);
            void* s[] = { &k_raw, &v_raw, &W[i].k_norm_ctx, &L[i].k_ring, &L[i].v_ring, &L[i].cap, &at };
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
                Layer& l = L[i]; LayerWeights& w = W[i];
                { void* a[] = { &x, &add, &w.in_norm, &h }; run(f_norm, 1, 1, 256, a); }
                gemv({ w.q, q_raw }, { w.k, k_raw }, { w.v, v_raw }, h, H);
                { void* a[] = { &q_raw, &k_raw, &v_raw, &w.q_norm, &w.k_norm, &q, &l.own_k, &l.own_v, &d_args }; run(f_prep, 40, 1, 128, a); }
                int win = WIN[i], splits = win / 1024;
                { void* a[] = { &q, &l.k_ring, &l.v_ring, &l.own_k, &l.own_v, &part, &part_ml, &l.cap, &win, &d_args }; run(f_attn, POLARIS || BLACKWELL ? 24 : 8, (unsigned)splits, n2_launch::DraftWarps * 32, a); }
                { void* a[] = { &part, &part_ml, &o_in, &splits }; run(f_merge, 24, 1, 128, a); }
                gemv({ w.o, o_out }, {}, {}, o_in, 3072);
                { void* a[] = { &x, &o_out, &w.post_norm, &h }; run(f_norm, 1, 1, 256, a); }
                gemv({ w.gate, g }, { w.up, u }, {}, h, H);
                { void* a[] = { &g, &u }; run(f_swiglu, 36, 1, 256, a); }
                gemv({ w.down, dn }, {}, {}, g, 9216);
                add = dn;
            }
            { void* a[] = { &x, &add, &norm_w, &head_sg, &head_Q, &x_norm, &x_rot }; run(f_add_rmsnorm_r51, 1, 1, 256, a); }
            head(x_norm, x_rot, logits);
            int vocab = DRAFT_VOCAB, n_blks = 64;
            { void* a[] = { &logits, &top_part, &vocab }; run(f_top1, (unsigned)n_blks, 1, 256, a); }
            { void* a[] = { &top_part, &inv_perm, &n_blks, &top }; run(f_top2, 1, 1, 32, a); }
            cu.check(cu.cuMemcpyDtoHAsync_v2(h_out, top, 8, gpu->stream), "draft top");
        };
        if (!use_graphs || !gpu->replay(step_graph[gi], emit_step)) emit_step();
        gpu->wait(gpu->stream, "draft step");
        return *h_out;
    }
};
