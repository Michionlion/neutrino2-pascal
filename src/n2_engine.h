#pragma once
#include "cuda_drv.h"
#include "fv51_weights.h"
#include "embedded_kernels.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <random>

enum KvMode : int {
    KV_FP16 = 0,
    KV_Q8   = 1,
    KV_Q4   = 2,
};

struct PassKvState {
    bool is_sliding = true;
    int cap = 1024;
    CUdeviceptr k_cache = 0;
    CUdeviceptr v_cache = 0;
    CUdeviceptr k_sc = 0;
    CUdeviceptr v_sc = 0;
    CUdeviceptr k_sconv = 0;   // [1024, 3] fp32
    CUdeviceptr v_sconv = 0;   // [1024, 3] fp32
    CUdeviceptr o_sconv = 0;   // [2304, 3] fp32
    CUdeviceptr mlp_sconv = 0; // [2304, 3] fp32
};

struct Neutrino2Engine {
    static constexpr int HIDDEN = 2304;
    static constexpr int VOCAB = 200058;
    static constexpr int NUM_PASSES = 48;
    static constexpr int SLIDING_WINDOW = 1024;

    GpuContext gpu;
    Neutrino2Weights W;
    KvMode kv_mode = KV_Q8;
    int max_seq = 16384;
    int pos = 0;

    // Compiled CUDA functions
    CUfunction fn_block_attn_res = nullptr;
    CUfunction fn_msg_gate_norm = nullptr;
    CUfunction fn_msg_gate_down_par = nullptr;
    CUfunction fn_msg_gate_apply_par = nullptr;
    CUfunction fn_rmsnorm_r51_2304 = nullptr;
    CUfunction fn_eora_b = nullptr;
    CUfunction fn_attn_qkv_uber = nullptr;
    CUfunction fn_kv_qkv_prep_1tok = nullptr;
    CUfunction fn_gqa_splitk1 = nullptr;
    CUfunction fn_gqa_splitk2 = nullptr;
    CUfunction fn_o_h8q3 = nullptr;
    CUfunction fn_oproj_sconv_resid = nullptr;
    CUfunction fn_router_logits = nullptr;
    CUfunction fn_router_select = nullptr;
    CUfunction fn_moe_gu = nullptr;
    CUfunction fn_swiglu_r51_dn = nullptr;
    CUfunction fn_moe_dn = nullptr;
    CUfunction fn_moe_reduce = nullptr;
    CUfunction fn_lm_t1 = nullptr;
    CUfunction fn_lm_t2 = nullptr;
    CUfunction fn_lm_t3 = nullptr;
    CUfunction fn_lm_t0 = nullptr;
    CUfunction fn_argmax1 = nullptr;
    CUfunction fn_argmax2 = nullptr;
    CUfunction fn_inc_pos = nullptr;

    // CUDA Graph execs (eliminates ~800 Windows WDDM kernel launches per token!)
    CUgraphExec graph_decode_exec = nullptr;
    CUgraphExec graph_body_exec = nullptr;
    bool use_cuda_graphs = true;

    // Per-pass KV & short-conv states (48 passes)
    PassKvState passes[NUM_PASSES];
    int pass_layer[NUM_PASSES] = {};
    int pass_loop_idx[NUM_PASSES] = {};

    // Static scratch arena (zero runtime allocs!)
    CUdeviceptr d_hidden = 0;        // [2304]
    CUdeviceptr d_resid = 0;         // [2304]
    CUdeviceptr d_stack = 0;         // [6, 2304] (block attention residual stack)
    CUdeviceptr d_prelude_h = 0;     // [2304]
    CUdeviceptr d_prelude_s0 = 0;    // [2304]
    CUdeviceptr d_bank = 0;          // [2, 2304] (previous loop pass [stack[2], hidden])
    CUdeviceptr d_msgs = 0;          // [4, 2304]
    CUdeviceptr d_attn_mix = 0;      // [3, 2304]
    CUdeviceptr d_gated = 0;         // [3, 2304]
    CUdeviceptr d_mg_xn = 0;         // [3, 2304]
    CUdeviceptr d_mg_mn = 0;         // [3, 2304]
    CUdeviceptr d_mg_g = 0;          // [3, 64]
    CUdeviceptr d_x_norm = 0;        // [3, 2304]
    CUdeviceptr d_x_rot = 0;         // [3, 2304]
    CUdeviceptr d_eora_u = 0;        // [32]
    CUdeviceptr d_q_raw = 0;         // [3072]
    CUdeviceptr d_og_raw = 0;        // [3072]
    CUdeviceptr d_rel_raw = 0;       // [384]
    CUdeviceptr d_k_raw = 0;         // [1024]
    CUdeviceptr d_v_raw = 0;         // [1024]
    CUdeviceptr d_q_ready = 0;       // [3072]
    CUdeviceptr d_rel_bias = 0;      // [24, 1024]
    CUdeviceptr d_sink = 0;          // [24]
    CUdeviceptr d_attn_part_out = 0; // [24, 16, 128]
    CUdeviceptr d_attn_part_m = 0;   // [24, 16]
    CUdeviceptr d_attn_part_l = 0;   // [24, 16]
    CUdeviceptr d_o_mid = 0;         // [3072]
    CUdeviceptr d_o_unrot = 0;       // [3072]
    CUdeviceptr d_o_rot = 0;         // [3072]
    CUdeviceptr d_router_scores = 0; // [128]
    CUdeviceptr d_router_biased = 0; // [128]
    CUdeviceptr d_top8_ids = 0;      // [8]
    CUdeviceptr d_top8_wts = 0;      // [8]
    CUdeviceptr d_moe_gu = 0;        // [8, 2304]
    CUdeviceptr d_moe_dn_rot = 0;    // [8, 1152]
    CUdeviceptr d_moe_dn = 0;        // [8, 2304]
    CUdeviceptr d_logits = 0;        // [200058]
    CUdeviceptr d_arg_vals = 0;      // [256]
    CUdeviceptr d_arg_ids = 0;       // [256]
    CUdeviceptr d_arg_out_id = 0;    // [1]
    CUdeviceptr d_arg_out_val = 0;   // [1]
    CUdeviceptr d_pos = 0;           // [1] int32 device-side token position (for CUDA Graphs!)

    // Pinned host staging ring (256 slots -> zero CPU/GPU overwrite race during long prefills!)
    static constexpr int EMBED_RING = 256;
    float* h_embed_ring = nullptr;
    int embed_ring_idx = 0;
    uint32_t* h_argmax_id = nullptr;
    float* h_argmax_val = nullptr;
    std::vector<uint32_t> kv_tokens; // Exact tokens currently loaded in KV+sconv cache (enables prefix reuse!)

    uint64_t kv_bytes_total = 0;
    uint64_t scratch_bytes_total = 0;

    // Optional per-stage GPU profiler (12 buckets)
    struct StageProfile {
        static constexpr int N = 13;
        static constexpr const char* NAMES[N] = {
            "embed+d2d", "res+msggate", "rmsnorm+r51", "eora_b",
            "attn_qkv", "kv_prep", "gqa_attn", "o_proj+rot",
            "router", "moe_gu", "swiglu+r51", "moe_dn+red", "lm_head+arg"
        };
        double ms[N] = {};
        int launches[N] = {};
        int steps = 0;
        CUevent ev_a = nullptr, ev_b = nullptr;
    };
    StageProfile* prof = nullptr;

    static size_t estimate_kv_and_scratch_bytes(int max_seq_val, KvMode mode) {
        size_t elem_b = (mode == KV_FP16) ? 2 : 1; // Q4 is 0.5 handled below
        size_t total = 0;
        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = (p < 6) ? p : ((p < 42) ? (6 + ((p - 6) % 12)) : (18 + (p - 42)));
            bool sliding = !((l == 5) || (l == 11) || (l == 17) || (l == 23));
            int cap = sliding ? SLIDING_WINDOW : max_seq_val;
            size_t kv_per_tensor = (mode == KV_Q4) ? ((size_t)cap * 8 * 64) : ((size_t)cap * 8 * 128 * elem_b);
            total += kv_per_tensor * 2;
            if (mode == KV_Q8) total += (size_t)cap * 8 * sizeof(float) * 2;
            else if (mode == KV_Q4) total += (size_t)cap * 8 * 4 * sizeof(float) * 2;
            total += (1024 * 3 * 2 + 2304 * 3 * 2) * sizeof(float);
        }
        // Plus ~16 MiB scratch arena + alignment slack
        return total + (16ULL << 20);
    }

    void init(const std::string& weights_path, int ctx_len = 16384, KvMode mode = KV_Q8,
              uint64_t vram_cap_mib = 0, int dev_idx = 0, bool quiet = false) {
        max_seq = ctx_len;
        kv_mode = mode;

        // Build 48-pass schedule
        int idx = 0;
        for (int l = 0; l < 6; ++l) { pass_layer[idx] = l; pass_loop_idx[idx] = 0; idx++; }
        for (int lp = 0; lp < 3; ++lp) {
            for (int l = 6; l < 18; ++l) { pass_layer[idx] = l; pass_loop_idx[idx] = lp; idx++; }
        }
        for (int l = 18; l < 24; ++l) { pass_layer[idx] = l; pass_loop_idx[idx] = 0; idx++; }

        gpu.init(dev_idx, vram_cap_mib);
        if (!quiet) {
            printf("[gpu] %s (sm_%d%d, %d SMs, %.0f MiB total, %.0f MiB free, ~%.0f GB/s, cap=%.0f MiB)\n",
                   gpu.info.name.c_str(), gpu.info.cc_major, gpu.info.cc_minor, gpu.info.sm_count,
                   gpu.info.total_vram / 1048576.0, gpu.info.free_vram / 1048576.0,
                   gpu.info.est_bw_gbs, gpu.vram_cap_bytes / 1048576.0);
        }

        gpu.load_module(g_n2_sm61_cubin, g_n2_sm61_cubin_len, g_n2_compute61_ptx, g_n2_compute61_ptx_len);
        fn_block_attn_res     = gpu.get_fn("n2_block_attn_res");
        fn_msg_gate_norm      = gpu.get_fn("n2_msg_gate_norm");
        fn_msg_gate_down_par  = gpu.get_fn("n2_msg_gate_down_par");
        fn_msg_gate_apply_par = gpu.get_fn("n2_msg_gate_apply_par");
        fn_rmsnorm_r51_2304   = gpu.get_fn("n2_rmsnorm_r51_2304");
        fn_eora_b             = gpu.get_fn("n2_eora_b");
        fn_attn_qkv_uber      = gpu.get_fn("n2_attn_qkv_uber");
        fn_kv_qkv_prep_1tok   = gpu.get_fn("n2_kv_qkv_prep_1tok");
        fn_gqa_splitk1        = gpu.get_fn("n2_gqa_splitk_stage1");
        fn_gqa_splitk2        = gpu.get_fn("n2_gqa_splitk_reduce_ogate_fwht128");
        fn_o_h8q3             = gpu.get_fn("n2_o_h8q3");
        fn_oproj_sconv_resid  = gpu.get_fn("n2_oproj_sconv_resid_1tok");
        fn_router_logits      = gpu.get_fn("n2_router_logits");
        fn_router_select      = gpu.get_fn("n2_router_select_top8");
        fn_moe_gu             = gpu.get_fn("n2_moe_gu_trellis");
        fn_swiglu_r51_dn      = gpu.get_fn("n2_swiglu_r51_dn");
        fn_moe_dn             = gpu.get_fn("n2_moe_dn_trellis");
        fn_moe_reduce         = gpu.get_fn("n2_moe_reduce_sconv_resid_1tok");
        fn_lm_t1              = gpu.get_fn("n2_lmhead_t1_nf4");
        fn_lm_t2              = gpu.get_fn("n2_lmhead_t2_nf3");
        fn_lm_t3              = gpu.get_fn("n2_lmhead_t3_trellis_r8");
        fn_lm_t0              = gpu.get_fn("n2_lmhead_t0_ctrl");
        fn_argmax1            = gpu.get_fn("n2_argmax_stage1");
        fn_argmax2            = gpu.get_fn("n2_argmax_stage2");
        fn_inc_pos            = gpu.get_fn("n2_inc_pos");

        // Load weights while reserving exact room for KV + scratch inside the VRAM cap!
        size_t reserve = estimate_kv_and_scratch_bytes(max_seq, kv_mode);
        W.load(weights_path, gpu, reserve, quiet);

        // Allocate KV cache & short-conv states for all 48 passes
        uint64_t before_kv = gpu.vram_allocated;
        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = pass_layer[p];
            auto& st = passes[p];
            st.is_sliding = W.layers[l].is_sliding;
            st.cap = st.is_sliding ? SLIDING_WINDOW : max_seq;
            size_t kv_sz = (kv_mode == KV_FP16) ? ((size_t)st.cap * 8 * 128 * 2)
                         : (kv_mode == KV_Q8)   ? ((size_t)st.cap * 8 * 128)
                                                : ((size_t)st.cap * 8 * 64);
            st.k_cache = gpu.alloc(kv_sz, "kv_k");
            st.v_cache = gpu.alloc(kv_sz, "kv_v");
            if (kv_mode != KV_FP16) {
                size_t sc_mult = (kv_mode == KV_Q4) ? 4 : 1;
                size_t sc_sz = (size_t)st.cap * 8 * sc_mult * sizeof(float);
                st.k_sc = gpu.alloc(sc_sz, "kv_ksc");
                st.v_sc = gpu.alloc(sc_sz, "kv_vsc");
            }
            st.k_sconv   = gpu.alloc(1024 * 3 * sizeof(float), "k_sconv");
            st.v_sconv   = gpu.alloc(1024 * 3 * sizeof(float), "v_sconv");
            st.o_sconv   = gpu.alloc(2304 * 3 * sizeof(float), "o_sconv");
            st.mlp_sconv = gpu.alloc(2304 * 3 * sizeof(float), "mlp_sconv");
        }
        kv_bytes_total = gpu.vram_allocated - before_kv;

        // Allocate static scratch buffers (~3 MiB total!)
        uint64_t before_scr = gpu.vram_allocated;
        d_hidden      = gpu.alloc(HIDDEN * sizeof(float), "hidden");
        d_resid       = gpu.alloc(HIDDEN * sizeof(float), "resid");
        d_stack       = gpu.alloc(6 * HIDDEN * sizeof(float), "stack");
        d_prelude_h   = gpu.alloc(HIDDEN * sizeof(float), "prelude_h");
        d_prelude_s0  = gpu.alloc(HIDDEN * sizeof(float), "prelude_s0");
        d_bank        = gpu.alloc(2 * HIDDEN * sizeof(float), "bank");
        d_msgs        = gpu.alloc(4 * HIDDEN * sizeof(float), "msgs");
        d_attn_mix    = gpu.alloc(3 * HIDDEN * sizeof(float), "attn_mix");
        d_gated       = gpu.alloc(3 * HIDDEN * sizeof(float), "gated");
        d_mg_xn       = gpu.alloc(3 * HIDDEN * sizeof(float), "mg_xn");
        d_mg_mn       = gpu.alloc(3 * HIDDEN * sizeof(float), "mg_mn");
        d_mg_g        = gpu.alloc(3 * 64 * sizeof(float), "mg_g");
        d_x_norm      = gpu.alloc(3 * HIDDEN * sizeof(float), "x_norm");
        d_x_rot       = gpu.alloc(3 * HIDDEN * sizeof(float), "x_rot");
        d_eora_u      = gpu.alloc(32 * sizeof(float), "eora_u");
        d_q_raw       = gpu.alloc(3072 * sizeof(float), "q_raw");
        d_og_raw      = gpu.alloc(3072 * sizeof(float), "og_raw");
        d_rel_raw     = gpu.alloc(384 * sizeof(float), "rel_raw");
        d_k_raw       = gpu.alloc(1024 * sizeof(float), "k_raw");
        d_v_raw       = gpu.alloc(1024 * sizeof(float), "v_raw");
        d_q_ready     = gpu.alloc(3072 * sizeof(float), "q_ready");
        d_rel_bias    = gpu.alloc(24 * 1024 * sizeof(float), "rel_bias");
        d_sink        = gpu.alloc(24 * sizeof(float), "sink");
        d_attn_part_out = gpu.alloc(24 * 16 * 128 * sizeof(float), "attn_part_out");
        d_attn_part_m = gpu.alloc(24 * 16 * sizeof(float), "attn_part_m");
        d_attn_part_l = gpu.alloc(24 * 16 * sizeof(float), "attn_part_l");
        d_o_mid       = gpu.alloc(3072 * sizeof(float), "o_mid");
        d_o_unrot     = gpu.alloc(3072 * sizeof(float), "o_unrot");
        d_o_rot       = gpu.alloc(3072 * sizeof(float), "o_rot");
        d_router_scores = gpu.alloc(128 * sizeof(float), "router_sc");
        d_router_biased = gpu.alloc(128 * sizeof(float), "router_bi");
        d_top8_ids    = gpu.alloc(8 * sizeof(uint32_t), "top8_ids");
        d_top8_wts    = gpu.alloc(8 * sizeof(float), "top8_wts");
        d_moe_gu      = gpu.alloc(8 * 2304 * sizeof(float), "moe_gu");
        d_moe_dn_rot  = gpu.alloc(8 * 1152 * sizeof(float), "moe_dn_rot");
        d_moe_dn      = gpu.alloc(8 * 2304 * sizeof(float), "moe_dn");
        d_logits      = gpu.alloc(VOCAB * sizeof(float), "logits");
        d_arg_vals    = gpu.alloc(256 * sizeof(float), "arg_vals");
        d_arg_ids     = gpu.alloc(256 * sizeof(uint32_t), "arg_ids");
        d_arg_out_id  = gpu.alloc(sizeof(uint32_t), "arg_out_id");
        d_arg_out_val = gpu.alloc(sizeof(float), "arg_out_val");
        d_pos         = gpu.alloc(sizeof(int32_t), "pos");
        scratch_bytes_total = gpu.vram_allocated - before_scr;

        void* h_tmp = nullptr;
        gpu.alloc_mapped_host((size_t)EMBED_RING * HIDDEN * sizeof(float) + 256, &h_tmp, "pinned_io");
        h_embed_ring = reinterpret_cast<float*>(h_tmp);
        h_argmax_id  = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(h_tmp) + (size_t)EMBED_RING * HIDDEN * sizeof(float));
        h_argmax_val = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(h_tmp) + (size_t)EMBED_RING * HIDDEN * sizeof(float) + 64);

        reset_cache();
        if (!quiet) {
            const char* kvl = (kv_mode == KV_FP16) ? "FP16" : (kv_mode == KV_Q8 ? "Q8_0 (INT8 dp4a)" : "Q4_0 (INT4 dp4a)");
            printf("[engine] Ready! VRAM allocated=%.1f MiB (weights=%.1f, KV[%s@%d]=%.1f, scratch=%.1f)\n",
                   gpu.vram_allocated / 1048576.0,
                   W.gpu_weight_bytes / 1048576.0, kvl, max_seq,
                   kv_bytes_total / 1048576.0, scratch_bytes_total / 1048576.0);
        }
    }

    void destroy_graphs() {
        if (graph_decode_exec) { gpu.cu.cuGraphExecDestroy(graph_decode_exec); graph_decode_exec = nullptr; }
        if (graph_body_exec)   { gpu.cu.cuGraphExecDestroy(graph_body_exec);   graph_body_exec = nullptr; }
    }

    ~Neutrino2Engine() { destroy_graphs(); }

    void reset_cache() {
        pos = 0;
        kv_tokens.clear();
        gpu.cu.check(gpu.cu.cuMemsetD32Async(d_pos, 0, 1, gpu.stream), "zero d_pos");
        for (int p = 0; p < NUM_PASSES; ++p) {
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].k_sconv, 0, 1024 * 3 * sizeof(float), gpu.stream), "zero k_sconv");
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].v_sconv, 0, 1024 * 3 * sizeof(float), gpu.stream), "zero v_sconv");
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].o_sconv, 0, 2304 * 3 * sizeof(float), gpu.stream), "zero o_sconv");
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].mlp_sconv, 0, 2304 * 3 * sizeof(float), gpu.stream), "zero mlp_sconv");
        }
        gpu.cu.check(gpu.cu.cuStreamSynchronize(gpu.stream), "reset sync");
    }

    // Emit the 100% static GPU kernel graph for 1 token (all 48 passes + optional LM head + argmax + d_pos++)
    void emit_1tok_kernels(bool compute_head) {
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const float eps = 1e-6f;
        const float qk_clip = 22.627416997969522f;
        const float rel_clip = 8.0f;
        const float softcap = 30.0f;
        int stack_len = 0;
        const int stack_tok_stride = HIDDEN;

        auto launch_b = [&](int bucket, CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t bx, uint32_t by, uint32_t bz, void** args) {
            if (!prof) {
                cu.check(cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, st, args, nullptr), "cuLaunchKernel");
            } else {
                cu.cuEventRecord(prof->ev_a, st);
                cu.check(cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, st, args, nullptr), "cuLaunchKernel");
                cu.cuEventRecord(prof->ev_b, st);
                cu.cuEventSynchronize(prof->ev_b);
                float dt = 0.0f;
                cu.cuEventElapsedTime(&dt, prof->ev_a, prof->ev_b);
                prof->ms[bucket] += dt;
                prof->launches[bucket]++;
            }
        };

        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = pass_layer[p];
            int lp = pass_loop_idx[p];
            const auto& L = W.layers[l];
            auto& kv = passes[p];

            if (p == 6) {
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_prelude_h, d_hidden, HIDDEN * sizeof(float), st), "save prelude_h");
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_prelude_s0, d_stack, HIDDEN * sizeof(float), st), "save prelude_s0");
            } else if (p == 18 || p == 30) {
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_bank, d_stack + 2ULL * HIDDEN * sizeof(float), HIDDEN * sizeof(float), st), "save bank0");
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_bank + (uint64_t)HIDDEN * sizeof(float), d_hidden, HIDDEN * sizeof(float), st), "save bank1");
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_hidden, d_prelude_h, HIDDEN * sizeof(float), st), "restore prelude_h");
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_stack, d_prelude_s0, HIDDEN * sizeof(float), st), "restore prelude_s0");
                stack_len = 1;
            }

            bool has_msg = (l >= 6 && l <= 17 && lp > 0);
            if (has_msg) {
                CUdeviceptr qptr = W.msg_input_query + (uint64_t)(l - 6) * 4ULL * HIDDEN * sizeof(float);
                CUdeviceptr b0 = d_bank;
                CUdeviceptr b1 = d_bank + (uint64_t)HIDDEN * sizeof(float);
                int n_st = 1, n_q = 4, sstride = HIDDEN;
                float feps = eps;
                void* args[] = { &b0, &b1, &qptr, &d_msgs, &n_st, &sstride, &n_q, &feps };
                launch_b(1, fn_block_attn_res, 1, 1, 1, 256, 1, 1, args);
            }

            // ---- Attention Block-AttnRes Mix ----
            CUdeviceptr attn_src = d_hidden;
            int n_attn_streams = 1;
            if (L.has_attn_res) {
                int n_q = L.is_sliding ? 1 : 3;
                int n_st = stack_len, sstride = stack_tok_stride;
                float feps = eps;
                CUdeviceptr qptr = L.attn_res_q;
                void* args[] = { &d_stack, &d_hidden, &qptr, &d_attn_mix, &n_st, &sstride, &n_q, &feps };
                launch_b(1, fn_block_attn_res, 1, 1, 1, 256, 1, 1, args);
                attn_src = d_attn_mix;
                n_attn_streams = n_q;
            }

            // ---- Fused + Parallel Message Gates for Q, K, V (all 3 gates in 3 launches instead of 6!) ----
            if (has_msg) {
                int x3 = (n_attn_streams == 3) ? 1 : 0;
                int mb = 0;
                float feps = eps;
                void* args_n[] = { &attn_src, &d_msgs, &d_mg_xn, &d_mg_mn, &x3, &mb, &feps };
                launch_b(1, fn_msg_gate_norm, 3, 1, 1, 256, 1, 1, args_n);

                CUdeviceptr d0 = L.mg_down[0], d1 = L.mg_down[1], d2 = L.mg_down[2];
                void* args_d[] = { &d_mg_xn, &d_mg_mn, &d0, &d1, &d2, &d_mg_g };
                launch_b(1, fn_msg_gate_down_par, 8, 3, 1, 256, 1, 1, args_d);

                CUdeviceptr f0 = L.mg_forget[0], f1 = L.mg_forget[1], f2 = L.mg_forget[2];
                CUdeviceptr g0 = L.mg_gain[0],   g1 = L.mg_gain[1],   g2 = L.mg_gain[2];
                void* args_u[] = { &attn_src, &d_msgs, &d_mg_g, &f0, &f1, &f2, &g0, &g1, &g2, &d_gated, &x3, &mb };
                launch_b(1, fn_msg_gate_apply_par, 9, 3, 1, 256, 1, 1, args_u);

                attn_src = d_gated;
                n_attn_streams = 3;
            }

            // ---- RMSNorm + r51 Rotation ----
            {
                CUdeviceptr nw0 = L.is_sliding ? L.in_norm : L.q_in_norm;
                CUdeviceptr nw1 = L.is_sliding ? L.in_norm : L.k_in_norm;
                CUdeviceptr nw2 = L.is_sliding ? L.in_norm : L.v_in_norm;
                CUdeviceptr sg = L.sg_attn_in, q9 = L.Q_attn_in;
                int xs = n_attn_streams * HIDDEN, os = n_attn_streams * HIDDEN;
                float feps = eps;
                void* args[] = { &attn_src, &nw0, &nw1, &nw2, &sg, &q9, &d_x_norm, &d_x_rot, &xs, &os, &feps };
                launch_b(2, fn_rmsnorm_r51_2304, (uint32_t)n_attn_streams, 1, 1, 256, 1, 1, args);
            }

            // ---- Q EoRA B ----
            if (L.has_eora) {
                CUdeviceptr bw = L.q_eora_B;
                int din = HIDDEN, xs = n_attn_streams * HIDDEN;
                void* args[] = { &bw, &d_x_norm, &d_eora_u, &din, &xs };
                launch_b(3, fn_eora_b, 32, 1, 1, 128, 1, 1, args);
            }

            // ---- Attention Q, OG, REL, K, V Projections ----
            {
                CUdeviceptr qp = L.q_pay, qs = L.q_sc;
                CUdeviceptr ogp = L.og_pay, ogs = L.og_sc;
                CUdeviceptr rp = L.rel_pay, rs = L.rel_sc;
                CUdeviceptr kp = L.k_pay, ks = L.k_sc;
                CUdeviceptr vp = L.v_pay, vs = L.v_sc;
                CUdeviceptr ea = L.has_eora ? L.q_eora_A : 0;
                CUdeviceptr eu = L.has_eora ? d_eora_u : 0;
                int shared_qkv = (n_attn_streams == 1) ? 1 : 0;
                int nf5 = L.kv_is_nf5 ? 1 : 0;
                int xs = n_attn_streams * HIDDEN;
                void* args[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &kp, &ks, &vp, &vs,
                                 &d_x_rot, &ea, &eu,
                                 &d_q_raw, &d_og_raw, &d_rel_raw, &d_k_raw, &d_v_raw,
                                 &shared_qkv, &nf5, &xs };
                launch_b(4, fn_attn_qkv_uber, 268, 1, 1, 192, 1, 1, args);
            }

            // ---- Q/REL/SINK Prep + K/V Short-Conv + KV Cache Store (reads device d_pos!) ----
            {
                int is_sl = L.is_sliding ? 1 : 0;
                int kvm = (int)kv_mode;
                CUdeviceptr qns = L.q_norm_scale, rns = L.rel_norm_scale, rpr = L.rel_proj, sw = L.sink_w;
                CUdeviceptr kcw = L.k_sconv_w, kdw = L.k_dyn_wp, vcw = L.v_sconv_w, vdw = L.v_dyn_wp;
                float fqc = qk_clip, frc = rel_clip, feps = eps;
                void* args[] = { &d_q_raw, &d_rel_raw, &d_k_raw, &d_v_raw, &d_x_norm,
                                 &qns, &rns, &rpr, &sw,
                                 &kcw, &kdw, &vcw, &vdw,
                                 &kv.k_sconv, &kv.v_sconv,
                                 &d_q_ready, &d_rel_bias, &d_sink,
                                 &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                                 &is_sl, &kvm, &d_pos, &fqc, &frc, &feps };
                launch_b(5, fn_kv_qkv_prep_1tok, 40, 1, 1, 128, 1, 1, args);
            }

            // ---- 3:1 GQA-Shared Split-K FlashDecoding Attention + Output Gate + O-Signs + FWHT-128 ----
            {
                int win = L.is_sliding ? SLIDING_WINDOW : 0;
                int cap = kv.cap;
                int kvm = (int)kv_mode;
                void* args1[] = { &d_q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                                  &d_rel_bias, &d_attn_part_out, &d_attn_part_m, &d_attn_part_l,
                                  &d_pos, &win, &cap, &kvm };
                launch_b(6, fn_gqa_splitk1, 8, 16, 1, 128, 1, 1, args1);

                CUdeviceptr osg = L.sg_o_in;
                CUdeviceptr oun = L.has_eora ? d_o_unrot : 0;
                void* args2[] = { &d_attn_part_out, &d_attn_part_m, &d_attn_part_l,
                                  &d_sink, &d_og_raw, &osg, &d_o_mid, &oun };
                launch_b(6, fn_gqa_splitk2, 24, 1, 1, 128, 1, 1, args2);
            }

            // ---- O-Proj H8 + Q3 Rotation ----
            {
                CUdeviceptr q3 = L.Q_o_in;
                void* args[] = { &d_o_mid, &q3, &d_o_rot };
                launch_b(7, fn_o_h8q3, 1, 1, 1, 128, 1, 1, args);
            }

            // ---- O EoRA B ----
            if (L.has_eora) {
                CUdeviceptr bw = L.o_eora_B;
                int din = 3072, xs = 3072;
                void* args[] = { &bw, &d_o_unrot, &d_eora_u, &din, &xs };
                launch_b(3, fn_eora_b, 32, 1, 1, 128, 1, 1, args);
            }

            // ---- O-Proj + EoRA A + Post-Attn Short-Conv + Residual ----
            {
                int rep = ((l % 6) == 0) ? 1 : 0;
                CUdeviceptr push_dst = rep ? (d_stack + (uint64_t)stack_len * HIDDEN * sizeof(float)) : 0;
                CUdeviceptr op = L.o_pay, os = L.o_sc;
                CUdeviceptr ea = L.has_eora ? L.o_eora_A : 0;
                CUdeviceptr eu = L.has_eora ? d_eora_u : 0;
                CUdeviceptr pac = L.post_attn_conv;
                void* args[] = { &op, &os, &d_o_rot, &ea, &eu,
                                 &pac, &kv.o_sconv,
                                 &d_hidden, &d_resid, &push_dst, &rep };
                launch_b(7, fn_oproj_sconv_resid, 72, 1, 1, 256, 1, 1, args);
                if (rep) stack_len++;
            }

            // ---- FFN Block-AttnRes Mix ----
            CUdeviceptr ffn_in = d_attn_mix;
            {
                int n_st = stack_len, sstride = stack_tok_stride, n_q = 1;
                float feps = eps;
                CUdeviceptr fq = L.ffn_res_q;
                void* args[] = { &d_stack, &d_resid, &fq, &d_attn_mix, &n_st, &sstride, &n_q, &feps };
                launch_b(1, fn_block_attn_res, 1, 1, 1, 256, 1, 1, args);
            }

            // ---- FFN Message Gate (loop passes 1 & 2, parallelized across 8 blocks!) ----
            if (has_msg) {
                int x3 = 0, mb = 3;
                float feps = eps;
                void* args_n[] = { &d_attn_mix, &d_msgs, &d_mg_xn, &d_mg_mn, &x3, &mb, &feps };
                launch_b(1, fn_msg_gate_norm, 1, 1, 1, 256, 1, 1, args_n);

                CUdeviceptr d0 = L.mg_down[3];
                void* args_d[] = { &d_mg_xn, &d_mg_mn, &d0, &d0, &d0, &d_mg_g };
                launch_b(1, fn_msg_gate_down_par, 8, 1, 1, 256, 1, 1, args_d);

                CUdeviceptr f0 = L.mg_forget[3], g0 = L.mg_gain[3];
                void* args_u[] = { &d_attn_mix, &d_msgs, &d_mg_g, &f0, &f0, &f0, &g0, &g0, &g0, &d_gated, &x3, &mb };
                launch_b(1, fn_msg_gate_apply_par, 9, 1, 1, 256, 1, 1, args_u);
                ffn_in = d_gated;
            }

            // ---- Post-Attn RMSNorm + r51_gu Rotation ----
            {
                CUdeviceptr nw = L.post_attn_norm, sg = L.sg_gu, q9 = L.Q_gu;
                int xs = HIDDEN, os = HIDDEN;
                float feps = eps;
                void* args[] = { &ffn_in, &nw, &nw, &nw, &sg, &q9, &d_x_norm, &d_x_rot, &xs, &os, &feps };
                launch_b(2, fn_rmsnorm_r51_2304, 1, 1, 1, 256, 1, 1, args);
            }

            // ---- Parallel MoE Router Top-8 (16 blocks x 8 warps = 128 experts across all SMs!) ----
            {
                CUdeviceptr rw = L.router_w, rb = L.router_bias;
                void* a_l[] = { &d_x_norm, &rw, &rb, &d_router_scores, &d_router_biased };
                launch_b(8, fn_router_logits, 16, 1, 1, 256, 1, 1, a_l);
                void* a_s[] = { &d_router_scores, &d_router_biased, &d_top8_ids, &d_top8_wts };
                launch_b(8, fn_router_select, 1, 1, 1, 128, 1, 1, a_s);
            }

            // ---- MoE Gate-Up Trellis (2 tiles/block -> Grid 36 x 8, 4 KB smem max occupancy!) ----
            {
                CUdeviceptr gup = L.moe_gu_pay, gua = L.moe_gu_al, meta = L.moe_meta;
                void* args[] = { &gup, &gua, &meta, &d_top8_ids, &d_x_rot, &W.exp_lut_i8, &d_moe_gu };
                launch_b(9, fn_moe_gu, 36, 8, 1, 128, 1, 1, args);
            }

            // ---- SwiGLU + r51_dn Rotation ----
            {
                CUdeviceptr dsg = L.sg_dn, dq9 = L.Q_dn;
                void* args[] = { &d_moe_gu, &dsg, &dq9, &d_moe_dn_rot };
                launch_b(10, fn_swiglu_r51_dn, 8, 1, 1, 128, 1, 1, args);
            }

            // ---- MoE Down Trellis (2 tiles in parallel per block -> Grid 36 x 8, 128 threads!) ----
            {
                CUdeviceptr dnp = L.moe_dn_pay, dna = L.moe_dn_al, meta = L.moe_meta;
                void* args[] = { &dnp, &dna, &meta, &d_top8_ids, &d_moe_dn_rot, &W.exp_lut_i8, &d_moe_dn };
                launch_b(11, fn_moe_dn, 36, 8, 1, 128, 1, 1, args);
            }

            // ---- MoE Reduce + Post-MLP Short-Conv + Residual ----
            {
                CUdeviceptr pmc = L.post_mlp_conv;
                void* args[] = { &d_moe_dn, &d_top8_wts, &pmc, &kv.mlp_sconv, &d_resid, &d_hidden };
                launch_b(11, fn_moe_reduce, 9, 1, 1, 256, 1, 1, args);
            }
        }

        if (!compute_head) {
            void* a_inc[] = { &d_pos };
            launch_b(0, fn_inc_pos, 1, 1, 1, 1, 1, 1, a_inc);
            return;
        }

        // ---- Final Block-AttnRes Mix ----
        {
            int n_st = stack_len, sstride = stack_tok_stride, n_q = 1;
            float feps = eps;
            void* args[] = { &d_stack, &d_hidden, &W.final_res_q, &d_attn_mix, &n_st, &sstride, &n_q, &feps };
            launch_b(1, fn_block_attn_res, 1, 1, 1, 256, 1, 1, args);
        }

        // ---- Final RMSNorm + r51_head Rotation ----
        {
            int xs = HIDDEN, os = HIDDEN;
            float feps = eps;
            void* args[] = { &d_attn_mix, &W.final_norm_w, &W.final_norm_w, &W.final_norm_w,
                             &W.head_sg, &W.head_Q, &d_x_norm, &d_x_rot, &xs, &os, &feps };
            launch_b(2, fn_rmsnorm_r51_2304, 1, 1, 1, 256, 1, 1, args);
        }

        // ---- 4-Tier LM Head ----
        {
            float sc = softcap;
            void* a1[] = { &W.head_t1_pay, &W.head_t1_sc, &d_x_rot, &W.head_inv_perm, &d_logits, &sc };
            launch_b(12, fn_lm_t1, 1024, 1, 1, 192, 1, 1, a1);

            void* a2[] = { &W.head_t2_pay, &W.head_t2_sc, &d_x_rot, &W.head_inv_perm, &d_logits, &sc };
            launch_b(12, fn_lm_t2, 2048, 1, 1, 192, 1, 1, a2);

            int n3 = 101696;
            void* a3[] = { &W.head_t3_pay, &W.head_t3_al, &d_x_rot, &W.vocab_lut_i8, &W.head_inv_perm, &d_logits, &n3, &sc };
            launch_b(12, fn_lm_t3, 795, 1, 1, 128, 1, 1, a3);

            int n0 = 58;
            void* a0[] = { &W.head_t0_w, &d_x_norm, &W.head_inv_perm, &d_logits, &n0, &sc };
            launch_b(12, fn_lm_t0, 58, 1, 1, 128, 1, 1, a0);
        }

        // ---- Argmax + atomic d_pos++ (always included so graph handles both greedy & sampled!) ----
        {
            int vsz = VOCAB, nblks = 256;
            void* ag1[] = { &d_logits, &d_arg_vals, &d_arg_ids, &vsz };
            launch_b(12, fn_argmax1, (uint32_t)nblks, 1, 1, 256, 1, 1, ag1);
            void* ag2[] = { &d_arg_vals, &d_arg_ids, &d_arg_out_id, &d_arg_out_val, &d_pos, &nblks };
            launch_b(12, fn_argmax2, 1, 1, 1, 256, 1, 1, ag2);
        }
    }

    CUgraphExec capture_1tok_graph(bool compute_head) {
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        cu.check(cu.cuStreamSynchronize(st), "pre-capture sync");
        CUresult rc = cu.cuStreamBeginCapture_v2(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (rc != CUDA_SUCCESS) return nullptr;
        emit_1tok_kernels(compute_head);
        CUgraph g = nullptr;
        rc = cu.cuStreamEndCapture(st, &g);
        if (rc != CUDA_SUCCESS || !g) return nullptr;
        CUgraphExec exec = nullptr;
        if (cu.cuGraphInstantiateWithFlags) {
            rc = cu.cuGraphInstantiateWithFlags(&exec, g, 0ULL);
        } else {
            rc = cu.cuGraphInstantiate_v2(&exec, g, nullptr, nullptr, 0);
        }
        cu.cuGraphDestroy(g);
        return (rc == CUDA_SUCCESS) ? exec : nullptr;
    }

    // Run 1 token through all 48 passes (uses CUDA Graph automatically when available!)
    uint32_t forward_1tok(uint32_t tok_id, bool compute_head, float* out_logits_cpu = nullptr) {
        if (pos >= max_seq) throw std::runtime_error("Context length exceeded max_seq.");
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const float eps = 1e-6f;

        // 1. CPU embedding lookup (~15 us) -> ring-buffered async DMA on stream `st`
        if (embed_ring_idx >= EMBED_RING) {
            cu.check(cu.cuStreamSynchronize(st), "embed ring sync");
            embed_ring_idx = 0;
        }
        float* h_slot = h_embed_ring + (size_t)(embed_ring_idx++) * HIDDEN;
        W.embed.lookup_normed(tok_id, h_slot, eps);
        cu.check(cu.cuMemcpyHtoDAsync_v2(d_hidden, h_slot, HIDDEN * sizeof(float), st), "embed HtoD");

        // 2. Execute 48 passes (+ optional LM head + argmax + d_pos++) via CUDA Graph or direct launch
        if (use_cuda_graphs && cu.has_graphs && !prof) {
            CUgraphExec& exec = compute_head ? graph_decode_exec : graph_body_exec;
            if (!exec) {
                exec = capture_1tok_graph(compute_head);
                if (!exec) use_cuda_graphs = false;
            }
            if (exec) {
                cu.check(cu.cuGraphLaunch(exec, st), "cuGraphLaunch");
            } else {
                emit_1tok_kernels(compute_head);
            }
        } else {
            emit_1tok_kernels(compute_head);
        }

        pos++;
        kv_tokens.push_back(tok_id);
        if (!compute_head) return 0;

        if (out_logits_cpu) {
            cu.check(cu.cuMemcpyDtoHAsync_v2(out_logits_cpu, d_logits, VOCAB * sizeof(float), st), "logits DtoH");
            cu.check(cu.cuStreamSynchronize(st), "logits sync");
            uint32_t best = 0;
            float bv = out_logits_cpu[0];
            for (int i = 1; i < VOCAB; ++i) {
                if (out_logits_cpu[i] > bv) { bv = out_logits_cpu[i]; best = (uint32_t)i; }
            }
            return best;
        } else {
            cu.check(cu.cuMemcpyDtoHAsync_v2(h_argmax_id, d_arg_out_id, sizeof(uint32_t), st), "argmax DtoH");
            cu.check(cu.cuStreamSynchronize(st), "argmax sync");
            if (prof) prof->steps++;
            return *h_argmax_id;
        }
    }

    uint32_t prefill(const std::vector<uint32_t>& tokens, float* out_logits_cpu = nullptr, bool reuse_prefix = false, size_t* out_reused = nullptr) {
        if (tokens.empty()) return 0;
        size_t start_idx = 0;
        if (reuse_prefix && !kv_tokens.empty() && tokens.size() > kv_tokens.size() &&
            memcmp(tokens.data(), kv_tokens.data(), kv_tokens.size() * sizeof(uint32_t)) == 0) {
            start_idx = kv_tokens.size();
        } else {
            reset_cache();
        }
        if (out_reused) *out_reused = start_idx;
        for (size_t i = start_idx; i + 1 < tokens.size(); ++i) {
            forward_1tok(tokens[i], false, nullptr);
        }
        return forward_1tok(tokens.back(), true, out_logits_cpu);
    }

    // Standard top-p / top-k / temperature sampler on CPU (runs only when temp > 0)
    static uint32_t sample_logits(std::vector<float>& logits, float temp, float top_p, int top_k,
                                  const std::vector<uint32_t>& recent, float rep_penalty, std::mt19937& rng) {
        if (rep_penalty > 1.0f && !recent.empty()) {
            for (uint32_t t : recent) {
                if (t < logits.size()) {
                    logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_penalty) : (logits[t] * rep_penalty);
                }
            }
        }
        if (temp <= 1e-4f) {
            return (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        // Partial sort top-k candidates
        int k = (top_k > 0 && top_k < (int)logits.size()) ? top_k : 64;
        std::vector<std::pair<float, uint32_t>> cand(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) cand[i] = { logits[i], (uint32_t)i };
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float mx = cand[0].first;
        float sum = 0.0f;
        for (auto& c : cand) {
            c.first = expf((c.first - mx) / temp);
            sum += c.first;
        }
        float cum = 0.0f;
        int keep = k;
        for (int i = 0; i < k; ++i) {
            cand[i].first /= sum;
            cum += cand[i].first;
            if (cum >= top_p) { keep = i + 1; break; }
        }
        float renorm = 0.0f;
        for (int i = 0; i < keep; ++i) renorm += cand[i].first;
        std::uniform_real_distribution<float> dist(0.0f, renorm);
        float r = dist(rng);
        float acc = 0.0f;
        for (int i = 0; i < keep; ++i) {
            acc += cand[i].first;
            if (r <= acc) return cand[i].second;
        }
        return cand[0].second;
    }
};
