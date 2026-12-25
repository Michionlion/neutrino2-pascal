#pragma once
#include "cuda_drv.h"
#include "fv51_weights.h"
#include "embedded_kernels.h"
#include <filesystem>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include "n2_draft.h"
#include "n2_kv_tail.h"
#include <random>
#include <chrono>
#include <functional>

enum KvMode : int {
    KV_FP16 = 0,
    KV_Q8   = 1,
    KV_Q4   = 2,
    KV_Q8Q4 = 3,   // Q8 in the 40 sliding-window passes (small), Q4 in the 8 global ones (they set the size)
};

// Format one pass actually stores. Kernels only ever see FP16, Q8 or Q4.
static inline KvMode pass_kv_mode(KvMode mode, bool is_sliding) {
    return mode == KV_Q8Q4 ? (is_sliding ? KV_Q8 : KV_Q4) : mode;
}
static inline const char* kv_mode_name(KvMode mode) {
    return mode == KV_FP16 ? "fp16" : mode == KV_Q8 ? "q8" : mode == KV_Q4 ? "q4" : "q8q4";
}
static inline bool parse_kv_mode(const std::string& s, KvMode& out) {
    for (KvMode m : { KV_FP16, KV_Q8, KV_Q4, KV_Q8Q4 }) if (s == kv_mode_name(m)) { out = m; return true; }
    return false;
}

struct PassKvState {
    KvMode mode = KV_Q8;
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

// What prefill() does between two chunks.
struct ReadHooks {
    std::function<bool()> keep_going;           // asked before every chunk; false makes prefill() return CANCELLED
    std::vector<size_t> marks;                  // positions to stop at on the way (0 = none), and what to do there
    std::function<void(size_t)> at_mark;
    std::function<void(size_t, double)> progress;   // position, seconds spent on this chunk (excluding the hooks)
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
    int kv_vram_rows = 0;    // global-attention positions kept in VRAM, the rest is streamed from RAM (0 = all in VRAM, -1 = as many as fit)
    KvTail tail;
    size_t extra_reserve = 0;               // VRAM init() leaves for what is loaded later (the drafter: draft_reserve())
    static constexpr size_t draft_reserve(int chunk) { return (182ULL << 20) + (size_t)chunk * (8 * HIDDEN + 2048) * sizeof(float); }
    static constexpr uint32_t CANCELLED = ~0u;      // prefill() was told to stop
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

    // Chunked prefill (see forward_chunk)
    CUfunction fn_kv_prep_chunk = nullptr;
    CUfunction fn_kv_commit_chunk = nullptr;
    CUfunction fn_sconv_state_commit = nullptr;
    CUfunction fn_sconv_resid_chunk = nullptr;
    CUfunction fn_moe_wsum_chunk = nullptr;
    CUfunction fn_gqa_chunk1 = nullptr;
    CUfunction fn_gqa_chunk2 = nullptr;
    CUfunction fn_attn_q_batch = nullptr;
    CUfunction fn_attn_kv_batch_nf4 = nullptr;
    CUfunction fn_attn_kv_batch_nf5 = nullptr;
    CUfunction fn_oproj_batch = nullptr;
    CUfunction fn_gqa_batch1 = nullptr;
    CUfunction fn_moe_group = nullptr;
    CUfunction fn_moe_gu_grouped = nullptr;
    CUfunction fn_moe_dn_grouped = nullptr;
    CUfunction fn_qkv_small_nf4 = nullptr, fn_qkv_small_nf5 = nullptr, fn_oproj_small = nullptr, fn_oproj_each = nullptr;
    CUfunction fn_moe_gu_small = nullptr, fn_moe_dn_small = nullptr, fn_gqa_batch1_g8 = nullptr, fn_gqa_batch1_g4 = nullptr, fn_gqa_batch1_g2 = nullptr, fn_gqa_splitk1_tail = nullptr, fn_copy_f32 = nullptr;
    static constexpr int DENSE_NT = 8;  // tokens per block in the batched dense projections (N2_DENSE_NT)
    static constexpr int SMALL_T = 8;   // chunks up to this size use the small-batch kernels
    static constexpr int MOE_NT = 16;   // tokens per expert segment in the grouped MoE kernels (N2_MOE_NT)
    // Tokens per prefill chunk; <= 1 means token-by-token. Set it before init(), which allocates the chunk
    // buffers (~0.86 MiB per token) and halves it while they would push MoE layers out of VRAM. Lowering it
    // after init() is fine.
    int prefill_chunk = 256;
    int chunk_cap = 0;       // chunk buffers allocated at init for this many tokens
    struct ChunkBufs {
        CUdeviceptr hidden = 0, resid = 0, stack = 0, prelude_h = 0, prelude_s0 = 0, bank0 = 0, bank1 = 0;
        CUdeviceptr msgs = 0, attn_mix = 0, gated = 0, mg_xn = 0, mg_mn = 0, mg_g = 0, x_norm = 0, x_rot = 0;
        CUdeviceptr eora_u = 0, q_raw = 0, og_raw = 0, rel_raw = 0, k_raw = 0, v_raw = 0, q_ready = 0;
        CUdeviceptr rel_bias = 0, sink = 0, part_out = 0, part_m = 0, part_l = 0, o_mid = 0, o_unrot = 0, o_rot = 0;
        CUdeviceptr o_out = 0, router_scores = 0, router_biased = 0, top8_ids = 0, top8_wts = 0;
        CUdeviceptr moe_gu = 0, moe_dn_rot = 0, moe_dn = 0, moe_sum = 0;
        CUdeviceptr k_stage = 0, v_stage = 0, k_stage_sc = 0, v_stage_sc = 0, taps = 0;
        CUdeviceptr n_segs = 0, seg_info = 0, seg_entries = 0;
    } C;
    static int moe_max_segments(int tm) { return 128 + (tm * 8 + MOE_NT - 1) / MOE_NT; }
    uint64_t chunk_bytes_total = 0;

    // Speculative decoding (see speculate)
    DraftHead draft;
    bool draft_on = false;
    struct {                                               // K/V staging and conv inputs of every pass, kept until the
        CUdeviceptr k_stage = 0, v_stage = 0, k_sc = 0, v_sc = 0, k_raw = 0, v_raw = 0, o_out = 0, moe_sum = 0;   // accepted length is known
    } spec_buf;
    std::function<uint32_t(int)> spec_pick;                // set while verifying: target's choice after chunk token t
    int spec_accepted = 0;
    uint32_t spec_next = 0;
    struct { uint64_t rounds = 0, drafted = 0, tokens = 0; double draft_ms = 0, verify_ms = 0; } spec_stats;

    int small_t = SMALL_T;                                 // 0 turns the small-batch kernels off (benchmarks)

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
    CUdeviceptr d_embed_ring = 0;    // the same memory as seen by kernels
    int embed_ring_idx = 0;
    CUevent pace[2] = {};           // see forward_chunk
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

    // Bytes of chunked-prefill scratch for chunks of up to tm tokens.
    static size_t chunk_scratch_bytes(int tm) {
        if (tm <= 1) return 0;
        size_t H = HIDDEN, f = 0;
        f += 8 * H;                 // hidden, resid, prelude_h, prelude_s0, bank0, bank1, o_out, moe_sum
        f += 6 * H + 4 * H;         // stack, msgs
        f += 6 * 3 * H + 3 * 64;    // attn_mix, gated, mg_xn, mg_mn, x_norm, x_rot; mg_g
        f += 32 + 6 * 3072 + 384 + 2 * 1024;  // eora_u, q_raw, og_raw, q_ready, o_mid, o_unrot, o_rot, rel_raw, k/v_raw
        f += 24 * 1024 + 24 + 24 * 16 * 128 + 2 * 24 * 16;  // rel_bias, sink, attention partials
        f += 2 * 128 + 2 * 8 + 8 * H + 8 * 1152 + 8 * H;    // router, top8, moe_gu, moe_dn_rot, moe_dn
        size_t bytes = f * sizeof(float) * (size_t)tm;
        bytes += (size_t)tm * 8 * 128 * 2 * 2 + (size_t)tm * 8 * 4 * 2;  // K/V staging
        bytes += 256 + (size_t)moe_max_segments(tm) * 16 + (size_t)tm * 8 * 4;            // MoE segments
        return bytes;
    }

    // vram_rows: positions of the global passes kept in VRAM (0 = all).
    static size_t estimate_kv_and_scratch_bytes(int max_seq_val, KvMode mode, int vram_rows = 0) {
        size_t total = 0;
        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = (p < 6) ? p : ((p < 42) ? (6 + ((p - 6) % 12)) : (18 + (p - 42)));
            bool sliding = !((l == 5) || (l == 11) || (l == 17) || (l == 23));
            int cap = sliding ? SLIDING_WINDOW : vram_rows ? vram_rows + (max_seq_val - vram_rows) / 4 : max_seq_val;    // two staging buffers for 8 passes
            const KvMode pm = pass_kv_mode(mode, sliding);
            total += (size_t)cap * 8 * (pm == KV_Q4 ? 64 : pm == KV_Q8 ? 128 : 256) * 2;
            if (pm != KV_FP16) total += (size_t)cap * 8 * 4 * 2;     // scales: one float (Q8) or four 8-bit codes (Q4)
            total += (1024 * 3 * 2 + 2304 * 3 * 2) * sizeof(float);
        }
        // Plus ~16 MiB scratch arena + alignment slack
        return total + (16ULL << 20);
    }

    void init(const std::string& weights_path, int ctx_len = 16384, KvMode mode = KV_Q8,
              uint64_t vram_cap_mib = 0, int dev_idx = 0, bool quiet = false) {
        max_seq = ctx_len;
        kv_mode = mode;
        if (kv_vram_rows >= max_seq) kv_vram_rows = 0;
        if (kv_vram_rows > 0 && (pass_kv_mode(mode, false) == KV_FP16 || prefill_chunk < 2))
            throw std::runtime_error("KV offload needs an 8-bit or 4-bit cache and a prefill chunk above 1");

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
        fn_kv_prep_chunk      = gpu.get_fn("n2_kv_qkv_prep_chunk");
        fn_kv_commit_chunk    = gpu.get_fn("n2_kv_commit_chunk");
        fn_sconv_state_commit = gpu.get_fn("n2_sconv_state_commit");
        fn_sconv_resid_chunk  = gpu.get_fn("n2_sconv_resid_chunk");
        fn_moe_wsum_chunk     = gpu.get_fn("n2_moe_wsum_chunk");
        fn_gqa_chunk1         = gpu.get_fn("n2_gqa_chunk_stage1");
        fn_gqa_chunk2         = gpu.get_fn("n2_gqa_chunk_reduce");
        fn_attn_q_batch       = gpu.get_fn("n2_attn_q_batch");
        fn_attn_kv_batch_nf4  = gpu.get_fn("n2_attn_kv_batch_nf4");
        fn_attn_kv_batch_nf5  = gpu.get_fn("n2_attn_kv_batch_nf5");
        fn_oproj_batch        = gpu.get_fn("n2_oproj_batch");
        fn_gqa_batch1         = gpu.get_fn("n2_gqa_batch_stage1");
        fn_moe_group          = gpu.get_fn("n2_moe_group");
        fn_moe_gu_grouped     = gpu.get_fn("n2_moe_gu_grouped");
        fn_moe_dn_grouped     = gpu.get_fn("n2_moe_dn_grouped");
        fn_qkv_small_nf4      = gpu.get_fn("n2_attn_qkv_small_nf4");
        fn_qkv_small_nf5      = gpu.get_fn("n2_attn_qkv_small_nf5");
        fn_oproj_small        = gpu.get_fn("n2_oproj_small");
        fn_oproj_each         = gpu.get_fn("n2_oproj_each");
        fn_moe_gu_small       = gpu.get_fn("n2_moe_gu_small");
        fn_moe_dn_small       = gpu.get_fn("n2_moe_dn_small");
        fn_gqa_batch1_g8      = gpu.get_fn("n2_gqa_batch_stage1_g8");
        fn_gqa_batch1_g4      = gpu.get_fn("n2_gqa_batch_stage1_g4");
        fn_gqa_batch1_g2      = gpu.get_fn("n2_gqa_batch_stage1_g2");
        fn_gqa_splitk1_tail   = gpu.get_fn("n2_gqa_splitk_stage1_tail");
        fn_copy_f32           = gpu.get_fn("n2_copy_f32");

        prefill_chunk = std::min(prefill_chunk, EMBED_RING);
        // Weights on the GPU = the file minus the ~121 MiB embedding table that stays in host RAM.
        std::error_code ec;
        const uint64_t file_bytes = std::filesystem::file_size(weights_path, ec);
        const uint64_t weight_bytes = ec ? 0 : file_bytes - std::min<uint64_t>(file_bytes, 120ULL << 20);
        if (kv_vram_rows < 0) {
            kv_vram_rows = 0;
            const KvMode gm = pass_kv_mode(kv_mode, false);
            const uint64_t need = weight_bytes + estimate_kv_and_scratch_bytes(max_seq, kv_mode) + extra_reserve + chunk_scratch_bytes(prefill_chunk);
            if (gpu.vram_cap_bytes > 0 && need > gpu.vram_cap_bytes && gm != KV_FP16 && prefill_chunk > 1) {
                // A position costs its rows in 8 passes; out of VRAM it still takes 2/8 of that in the staging buffers.
                const uint64_t freed = (uint64_t)KvTail::PASSES * 8 * 2 * ((gm == KV_Q8 ? 128 : 64) + 4) * 3 / 4;
                const int64_t out = (int64_t)((need - gpu.vram_cap_bytes + freed - 1) / freed);
                kv_vram_rows = (int)std::max<int64_t>(SLIDING_WINDOW, ((int64_t)max_seq - out) & ~255LL);
                if (kv_vram_rows >= max_seq) kv_vram_rows = 0;
                else if (!quiet) printf("[engine] Long-range K/V: first %d tokens in VRAM, later ones streamed from RAM (up to %.0f MiB)\n", kv_vram_rows,
                                        (double)(max_seq - kv_vram_rows) * freed * 4 / 3 / 1048576.0);
            }
        }
        if (gpu.vram_cap_bytes > 0 && prefill_chunk > 1) {
            const uint64_t fixed = weight_bytes + estimate_kv_and_scratch_bytes(max_seq, kv_mode, kv_vram_rows) + extra_reserve;
            const int asked = prefill_chunk;
            while (prefill_chunk > 16 && fixed + chunk_scratch_bytes(prefill_chunk) > gpu.vram_cap_bytes) prefill_chunk /= 2;
            if (prefill_chunk != asked && !quiet)
                printf("[engine] Prefill chunk %d -> %d tokens to keep the weights in VRAM\n", asked, prefill_chunk);
        }

        // Load weights while reserving exact room for KV + scratch inside the VRAM cap!
        size_t reserve = estimate_kv_and_scratch_bytes(max_seq, kv_mode, kv_vram_rows) + chunk_scratch_bytes(prefill_chunk) + extra_reserve;
        W.load(weights_path, gpu, reserve, quiet);

        // Allocate KV cache & short-conv states for all 48 passes
        uint64_t before_kv = gpu.vram_allocated;
        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = pass_layer[p];
            auto& st = passes[p];
            st.is_sliding = W.layers[l].is_sliding;
            st.cap = st.is_sliding ? SLIDING_WINDOW : kv_vram_rows ? kv_vram_rows : max_seq;
            st.mode = pass_kv_mode(kv_mode, st.is_sliding);
            size_t kv_sz = (st.mode == KV_FP16) ? ((size_t)st.cap * 8 * 128 * 2)
                         : (st.mode == KV_Q8)   ? ((size_t)st.cap * 8 * 128)
                                                : ((size_t)st.cap * 8 * 64);
            st.k_cache = gpu.alloc(kv_sz, "kv_k");
            st.v_cache = gpu.alloc(kv_sz, "kv_v");
            if (st.mode != KV_FP16) {
                size_t sc_sz = (size_t)st.cap * 8 * 4;
                st.k_sc = gpu.alloc(sc_sz, "kv_ksc");
                st.v_sc = gpu.alloc(sc_sz, "kv_vsc");
            }
            st.k_sconv   = gpu.alloc(1024 * 3 * sizeof(float), "k_sconv");
            st.v_sconv   = gpu.alloc(1024 * 3 * sizeof(float), "v_sconv");
            st.o_sconv   = gpu.alloc(2304 * 3 * sizeof(float), "o_sconv");
            st.mlp_sconv = gpu.alloc(2304 * 3 * sizeof(float), "mlp_sconv");
        }
        if (kv_vram_rows) {
            const KvMode m = pass_kv_mode(kv_mode, false);
            tail.init(gpu, max_seq, kv_vram_rows, m == KV_Q8 ? 1024 : 512, 32);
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

        chunk_cap = (prefill_chunk > 1) ? prefill_chunk : 0;
        if (chunk_cap > 1) {
            uint64_t before_chunk = gpu.vram_allocated;
            const size_t TM = (size_t)prefill_chunk, H = HIDDEN, F = sizeof(float);
            auto A = [&](size_t n_floats, const char* tag) { return gpu.alloc(n_floats * F * TM, tag); };
            C.hidden = A(H, "c_hidden");         C.resid = A(H, "c_resid");
            C.stack = A(6 * H, "c_stack");       C.prelude_h = A(H, "c_prelude_h");
            C.prelude_s0 = A(H, "c_prelude_s0"); C.bank0 = A(H, "c_bank0");       C.bank1 = A(H, "c_bank1");
            C.msgs = A(4 * H, "c_msgs");         C.attn_mix = A(3 * H, "c_attn_mix"); C.gated = A(3 * H, "c_gated");
            C.mg_xn = A(3 * H, "c_mg_xn");       C.mg_mn = A(3 * H, "c_mg_mn");   C.mg_g = A(3 * 64, "c_mg_g");
            C.x_norm = A(3 * H, "c_x_norm");     C.x_rot = A(3 * H, "c_x_rot");   C.eora_u = A(32, "c_eora_u");
            C.q_raw = A(3072, "c_q_raw");        C.og_raw = A(3072, "c_og_raw");  C.rel_raw = A(384, "c_rel_raw");
            C.k_raw = A(1024, "c_k_raw");        C.v_raw = A(1024, "c_v_raw");    C.q_ready = A(3072, "c_q_ready");
            C.rel_bias = A(24 * 1024, "c_rel_bias"); C.sink = A(24, "c_sink");
            C.part_out = A(24 * 16 * 128, "c_part_out"); C.part_m = A(24 * 16, "c_part_m"); C.part_l = A(24 * 16, "c_part_l");
            C.o_mid = A(3072, "c_o_mid");        C.o_unrot = A(3072, "c_o_unrot"); C.o_rot = A(3072, "c_o_rot");
            C.o_out = A(H, "c_o_out");           C.router_scores = A(128, "c_router_sc"); C.router_biased = A(128, "c_router_bi");
            C.top8_ids = A(8, "c_top8_ids");     C.top8_wts = A(8, "c_top8_wts");
            C.moe_gu = A(8 * H, "c_moe_gu");     C.moe_dn_rot = A(8 * 1152, "c_moe_dn_rot");
            C.moe_dn = A(8 * H, "c_moe_dn");     C.moe_sum = A(H, "c_moe_sum");
            C.k_stage = gpu.alloc(TM * 8 * 128 * 2, "c_k_stage");
            C.v_stage = gpu.alloc(TM * 8 * 128 * 2, "c_v_stage");
            C.k_stage_sc = gpu.alloc(TM * 8 * 4, "c_k_stage_sc");
            C.v_stage_sc = gpu.alloc(TM * 8 * 4, "c_v_stage_sc");
            C.n_segs = gpu.alloc(256, "c_n_segs");
            C.seg_info = gpu.alloc((size_t)moe_max_segments(prefill_chunk) * 16, "c_seg_info");
            C.seg_entries = gpu.alloc(TM * 8 * 4, "c_seg_entries");
            chunk_bytes_total = gpu.vram_allocated - before_chunk;
        }

        void* h_tmp = nullptr;
        d_embed_ring = gpu.alloc_mapped_host((size_t)EMBED_RING * HIDDEN * sizeof(float) + 256, &h_tmp, "pinned_io");
        h_embed_ring = reinterpret_cast<float*>(h_tmp);
        h_argmax_id  = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(h_tmp) + (size_t)EMBED_RING * HIDDEN * sizeof(float));
        h_argmax_val = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(h_tmp) + (size_t)EMBED_RING * HIDDEN * sizeof(float) + 64);

        reset_cache();
        if (!quiet) {
            const char* kvl = (kv_mode == KV_FP16) ? "FP16" : (kv_mode == KV_Q8 ? "Q8_0 (INT8 dp4a)" : kv_mode == KV_Q4 ? "Q4_0 (INT4 dp4a)" : "Q8 sliding + Q4 global");
            printf("[engine] Ready! VRAM allocated=%.1f MiB (weights=%.1f, KV[%s@%d]=%.1f, scratch=%.1f, prefill chunk %d=%.1f)\n",
                   gpu.vram_allocated / 1048576.0,
                   W.gpu_weight_bytes / 1048576.0, kvl, max_seq,
                   kv_bytes_total / 1048576.0, scratch_bytes_total / 1048576.0,
                   prefill_chunk, chunk_bytes_total / 1048576.0);
        }
    }

    void destroy_graphs() {
        if (graph_decode_exec) { gpu.cu.cuGraphExecDestroy(graph_decode_exec); graph_decode_exec = nullptr; }
        if (graph_body_exec)   { gpu.cu.cuGraphExecDestroy(graph_body_exec);   graph_body_exec = nullptr; }
    }

    ~Neutrino2Engine() {
        destroy_graphs();
        for (CUevent e : pace) if (e) gpu.cu.cuEventDestroy_v2(e);
    }

    void reset_cache() {
        tail.sync();            // a request that failed may have left copies running
        seek(0);
        for (int p = 0; p < NUM_PASSES; ++p) {
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].k_sconv, 0, 1024 * 3 * sizeof(float), gpu.stream), "zero k_sconv");
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].v_sconv, 0, 1024 * 3 * sizeof(float), gpu.stream), "zero v_sconv");
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].o_sconv, 0, 2304 * 3 * sizeof(float), gpu.stream), "zero o_sconv");
            gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].mlp_sconv, 0, 2304 * 3 * sizeof(float), gpu.stream), "zero mlp_sconv");
        }
        gpu.cu.check(gpu.cu.cuStreamSynchronize(gpu.stream), "reset sync");
    }

    // Make `p` the next position. The K/V before it is taken as it is.
    void seek(int p) {
        pos = p;
        tail.fetched = -1;
        kv_tokens.assign((size_t)p, 1000);
        gpu.cu.check(gpu.cu.cuMemsetD32Async(d_pos, (unsigned)p, 1, gpu.stream), "set d_pos");
    }

    // Go on after `tokens`, whose K/V and short-conv states are in place.
    void resume(std::vector<uint32_t> tokens) { seek((int)tokens.size()); kv_tokens = std::move(tokens); }

    // Load the drafting head. Call after init().
    void load_drafter(const std::string& path) {
        if (chunk_cap < SMALL_T) throw std::runtime_error("the drafter needs --prefill-chunk 8 or more");
        const uint64_t before = gpu.vram_allocated;
        draft.load(gpu, path, chunk_cap, VOCAB);
        C.taps = gpu.alloc((size_t)4 * chunk_cap * HIDDEN * sizeof(float), "c_taps");
        const size_t n = (size_t)NUM_PASSES * SMALL_T, F = sizeof(float);
        spec_buf.k_stage = gpu.alloc(n * 2048, "s_k"); spec_buf.v_stage = gpu.alloc(n * 2048, "s_v");
        spec_buf.k_sc = gpu.alloc(n * 32, "s_ksc"); spec_buf.v_sc = gpu.alloc(n * 32, "s_vsc");
        spec_buf.k_raw = gpu.alloc(n * 1024 * F, "s_kraw"); spec_buf.v_raw = gpu.alloc(n * 1024 * F, "s_vraw");
        spec_buf.o_out = gpu.alloc(n * HIDDEN * F, "s_o"); spec_buf.moe_sum = gpu.alloc(n * HIDDEN * F, "s_moe");
        draft_on = true;
        reset_cache();
        printf("[engine] Drafter ready: %.1f MiB, VRAM allocated=%.1f MiB\n", (gpu.vram_allocated - before) / 1048576.0, gpu.vram_allocated / 1048576.0);
    }

    // Run every kind of forward pass once, so that whatever the driver sets up on first use exists before the first request, then
    // refuse further allocations: memory use, VRAM and pinned RAM alike, is final from here on. Call after load_drafter().
    void warm_up() {
        reset_cache();
        for (auto& kv : passes) {       // the passes below run at positions no prompt has filled yet
            const size_t row = kv.mode == KV_FP16 ? 2048 : kv.mode == KV_Q8 ? 1024 : 512;
            for (CUdeviceptr d : { kv.k_cache, kv.v_cache }) gpu.cu.check(gpu.cu.cuMemsetD8Async(d, 0, (size_t)kv.cap * row, gpu.stream), "zero K/V");
            for (CUdeviceptr d : { kv.k_sc, kv.v_sc }) if (d) gpu.cu.check(gpu.cu.cuMemsetD8Async(d, 0, (size_t)kv.cap * 32, gpu.stream), "zero K/V scales");
        }
        const std::vector<uint32_t> toks((size_t)std::max(1, chunk_cap), 1000);
        if (!draft_on) for (bool head : { true, false }) forward_1tok(1000, head);       // captures the graphs
        seek(0);
        if (chunk_cap > 1) forward_chunk(toks.data(), std::min(chunk_cap, max_seq), true);
        for (int start : { 0, tail.on() ? std::max(0, tail.vram_rows - 4) : 0 }) {      // the second start crosses into RAM
            seek(start);
            for (int n : { 8, 9, 4, 2, 1 }) {
                if (n > chunk_cap) continue;
                if (pos + n > max_seq) seek(max_seq - n);
                forward_chunk(toks.data(), n, true);
            }
            if (draft_on && pos + SMALL_T <= max_seq) {
                std::vector<uint32_t> out;
                speculate(1000, SMALL_T - 1, 0.0f, [&](int) { read_head(nullptr); return *h_argmax_id; }, out);
            }
        }
        spec_stats = {};
        reset_cache();
        gpu.sealed = true;
    }

    // One round: draft up to max_k tokens after cur (stopping when their joint confidence drops below min_conf), check them
    // with the target in one pass, keep the prefix it agrees with. pick(t) returns the target's token after chunk token t
    // (argmax or a sample from its logits) and is called in order until it disagrees. Appends cur's successors to out.
    void speculate(uint32_t cur, int max_k, float min_conf, const std::function<uint32_t(int)>& pick, std::vector<uint32_t>& out,
                   uint32_t stop_tok = ~0u) {
        uint32_t toks[SMALL_T] = { cur }; int T = 1; float conf = 1.0f;
        const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const double t0 = now();
        max_k = std::min({ max_k, SMALL_T - 1, max_seq - pos - 1 });
        auto head = [&](CUdeviceptr x, CUdeviceptr nw, CUdeviceptr xn, CUdeviceptr xr, CUdeviceptr lg) {
            auto& cu = gpu.cu; int xs = HIDDEN, os = HIDDEN, n0 = 58; float eps = 1e-6f, sc = 30.0f;
            void* a[] = { &x, &nw, &nw, &nw, &W.head_sg, &W.head_Q, &xn, &xr, &xs, &os, &eps };
            cu.check(cu.cuLaunchKernel(fn_rmsnorm_r51_2304, 1, 1, 1, 256, 1, 1, 0, gpu.stream, a, nullptr), "draft head");
            void* a1[] = { &W.head_t1_pay, &W.head_t1_sc, &xr, &W.head_inv_perm, &lg, &sc };
            cu.check(cu.cuLaunchKernel(fn_lm_t1, 1024, 1, 1, 192, 1, 1, 0, gpu.stream, a1, nullptr), "draft head");
            void* a2[] = { &W.head_t0_w, &xn, &W.head_inv_perm, &lg, &n0, &sc };
            cu.check(cu.cuLaunchKernel(fn_lm_t0, 58, 1, 1, 128, 1, 1, 0, gpu.stream, a2, nullptr), "draft head");
        };
        for (int k = 0; k < max_k && pos > 0; ++k) {
            W.embed.lookup_normed(toks[k], draft.h_emb, 1e-6f);
            const DraftHead::Out o = draft.step(k, pos - 1, head);
            spec_stats.drafted++;
            conf *= o.p;
            if (conf < min_conf || (uint32_t)o.id == stop_tok) break;   // never commit an end token: the caller stops at it
            toks[T++] = (uint32_t)o.id;
        }
        const double t1 = now();
        {
            struct Pick { std::function<uint32_t(int)>& p; ~Pick() { p = nullptr; } } clear_pick{ spec_pick };
            spec_pick = pick;
            forward_chunk(toks, T, false);
        }
        for (int t = 1; t < spec_accepted; ++t) out.push_back(toks[t]);
        out.push_back(spec_next);
        spec_stats.rounds++; spec_stats.tokens += spec_accepted; spec_stats.draft_ms += t1 - t0; spec_stats.verify_ms += now() - t1;
    }

    // Fetch the last head's result: all logits, or just the argmax into h_argmax_id.
    void read_head(float* logits_cpu) {
        auto& cu = gpu.cu;
        if (logits_cpu) cu.check(cu.cuMemcpyDtoHAsync_v2(logits_cpu, d_logits, VOCAB * sizeof(float), gpu.stream), "logits DtoH");
        else cu.check(cu.cuMemcpyDtoHAsync_v2(h_argmax_id, d_arg_out_id, sizeof(uint32_t), gpu.stream), "argmax DtoH");
        gpu.wait(gpu.stream, "head sync");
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
                int kvm = (int)kv.mode;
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
                int kvm = (int)kv.mode;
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
        CUgraph g = nullptr;
        try {
            emit_1tok_kernels(compute_head);
        } catch (...) {
            cu.cuStreamEndCapture(st, &g);
            if (g) cu.cuGraphDestroy(g);
            throw;
        }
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
        if (tail.on() && pos >= tail.vram_rows) return forward_chunk(&tok_id, 1, compute_head, out_logits_cpu);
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
            gpu.wait(st, "logits sync");
            uint32_t best = 0;
            float bv = out_logits_cpu[0];
            for (int i = 1; i < VOCAB; ++i) {
                if (out_logits_cpu[i] > bv) { bv = out_logits_cpu[i]; best = (uint32_t)i; }
            }
            return best;
        } else {
            cu.check(cu.cuMemcpyDtoHAsync_v2(h_argmax_id, d_arg_out_id, sizeof(uint32_t), st), "argmax DtoH");
            gpu.wait(st, "argmax sync");
            if (prof) prof->steps++;
            return *h_argmax_id;
        }
    }

    // After a CANCELLED read (see ReadHooks), what has been read stays in the cache, so a repeated request goes on from there.
    uint32_t prefill(const std::vector<uint32_t>& tokens, float* out_logits_cpu = nullptr, bool reuse_prefix = false, size_t* out_reused = nullptr,
                     const ReadHooks& hooks = {}) {
        if (tokens.empty()) return 0;
        size_t start_idx = 0;
        if (reuse_prefix && !kv_tokens.empty() && tokens.size() > kv_tokens.size() &&
            memcmp(tokens.data(), kv_tokens.data(), kv_tokens.size() * sizeof(uint32_t)) == 0) {
            start_idx = kv_tokens.size();
        } else {
            reset_cache();
        }
        if (out_reused) *out_reused = start_idx;
        const size_t n = tokens.size(), step = chunk_cap > 1 ? (size_t)std::clamp(prefill_chunk, 1, chunk_cap) : 1;
        for (size_t i = start_idx;;) {
            if (hooks.keep_going && !hooks.keep_going()) return CANCELLED;
            size_t T = std::min(step, n - i);
            if (std::find(hooks.marks.begin(), hooks.marks.end(), i) != hooks.marks.end() && i > 0) hooks.at_mark(i);
            for (size_t m : hooks.marks) if (m > i) T = std::min(T, m - i);
            const bool last = i + T == n;
            float* out = last ? out_logits_cpu : nullptr;
            const auto t0 = hooks.progress ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint32_t r = step > 1 ? forward_chunk(tokens.data() + i, (int)T, last, out) : forward_1tok(tokens[i], last, out);
            if (hooks.progress) hooks.progress(i + T, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (last) return r;
            i += T;
        }
    }

    // Run T prompt tokens (positions pos .. pos+T-1) through all 48 passes together.
    // Each token gets exactly the arithmetic forward_1tok would give it, so the KV cache, short-conv
    // states and logits match a token-by-token prefill. With compute_head, the LM head runs for the
    // last token only and the result is returned like forward_1tok's.
    uint32_t forward_chunk(const uint32_t* toks, int T, bool compute_head, float* out_logits_cpu = nullptr) {
        if (T < 1 || T > chunk_cap) throw std::runtime_error("forward_chunk: bad chunk size");
        if (pos + T > max_seq) throw std::runtime_error("Context length exceeded max_seq.");
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const float eps = 1e-6f;
        const float qk_clip = 22.627416997969522f;
        const float rel_clip = 8.0f;
        const float softcap = 30.0f;
        const int H = HIDDEN;
        const size_t HB = (size_t)HIDDEN * sizeof(float);
        const int stack_stride = chunk_cap * HIDDEN;  // floats between stack slots
        const int pos_base = pos;
        const uint32_t uT = (uint32_t)T;
        const bool small = T <= small_t;
        const bool spec = (bool)spec_pick;
        if (spec && T > SMALL_T) throw std::runtime_error("forward_chunk: too many drafted tokens");
        const auto C0 = C;
        struct RestoreC { decltype(C)& c; const decltype(C)& saved; ~RestoreC() { c = saved; } } restore_c{ C, C0 };    // spec_ptrs() redirects some of C
        // Store the K/V of the chunk's first n tokens for one pass, and (commit_pass) the last three conv inputs.
        auto store_kv = [&](int p, int n) {
            PassKvState& kv = passes[p];
            int cap = kv.cap, kvm = (int)kv.mode, pb = pos_base, is_sl = kv.is_sliding ? 1 : 0;
            const int in_vram = is_sl ? n : std::min(n, std::max(0, cap - pos_base));
            void* ac[] = { &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc,
                           &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc, &is_sl, &cap, &kvm, &pb };
            if (in_vram) cu.check(cu.cuLaunchKernel(fn_kv_commit_chunk, 8, (uint32_t)in_vram, 1, 128, 1, 1, 0, st, ac, nullptr), "kv commit");
            if (in_vram < n) tail.store(p / 6, pos_base, n, { C.k_stage, C.v_stage, C.k_stage_sc, C.v_stage_sc });
        };
        auto commit_pass = [&](int p, int n) {
            PassKvState& kv = passes[p];
            store_kv(p, n);
            auto conv = [&](CUdeviceptr& x, CUdeviceptr& s, int c) {
                int stride = c; void* a[] = { &x, &stride, &s, &c, &n };
                cu.check(cu.cuLaunchKernel(fn_sconv_state_commit, (uint32_t)(c / 256), 1, 1, 256, 1, 1, 0, st, a, nullptr), "conv commit");
            };
            conv(C.k_raw, kv.k_sconv, 1024); conv(C.v_raw, kv.v_sconv, 1024);
            conv(C.o_out, kv.o_sconv, HIDDEN); conv(C.moe_sum, kv.mlp_sconv, HIDDEN);
        };
        auto spec_ptrs = [&](int p) {
            const uint64_t o = (uint64_t)p * SMALL_T, F = sizeof(float);
            C.k_stage = spec_buf.k_stage + o * 2048; C.v_stage = spec_buf.v_stage + o * 2048;
            C.k_stage_sc = spec_buf.k_sc + o * 32; C.v_stage_sc = spec_buf.v_sc + o * 32;
            C.k_raw = spec_buf.k_raw + o * 1024 * F; C.v_raw = spec_buf.v_raw + o * 1024 * F;
            C.o_out = spec_buf.o_out + o * HIDDEN * F; C.moe_sum = spec_buf.moe_sum + o * HIDDEN * F;
        };
        int stack_len = 0;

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
        auto d2d = [&](CUdeviceptr dst, CUdeviceptr src, size_t bytes, const char* what) {
            cu.check(cu.cuMemcpyDtoDAsync_v2(dst, src, bytes, st), what);
        };
        auto stack_slot = [&](int s) { return C.stack + (uint64_t)s * stack_stride * sizeof(float); };

        // 1. Embeddings for all T tokens -> one HtoD copy
        cu.check(cu.cuStreamSynchronize(st), "chunk embed sync");
        for (int t = 0; t < T; ++t) W.embed.lookup_normed(toks[t], h_embed_ring + (size_t)t * H, eps);
        embed_ring_idx = T;
        if (tail.on()) {    // a kernel reads them: a copy would queue behind the K/V prefetch
            int n = T * H; void* a[] = { &C.hidden, &d_embed_ring, &n };
            cu.check(cu.cuLaunchKernel(fn_copy_f32, (uint32_t)(n + 255) / 256, 1, 1, 256, 1, 1, 0, st, a, nullptr), "chunk embed");
            tail.prefetch(pos_base);
        } else {
            cu.check(cu.cuMemcpyHtoDAsync_v2(C.hidden, h_embed_ring, (size_t)T * HB, st), "chunk embed HtoD");
        }

        for (int p = 0; p < NUM_PASSES; ++p) {
            // Stay at most 16 passes ahead of the GPU. When its queue is full, the driver spins until there is room.
            if (!small && p % 8 == 0) {
                CUevent& e = pace[p / 8 % 2];
                if (!e) cu.check(cu.cuEventCreate(&e, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING), "pace event");
                cu.check(cu.cuEventSynchronize(e), "pace");
                cu.check(cu.cuEventRecord(e, st), "pace");
            }
            int l = pass_layer[p];
            int lp = pass_loop_idx[p];
            const auto& L = W.layers[l];
            auto& kv = passes[p];
            if (spec) spec_ptrs(p);

            if (p == 6) {
                d2d(C.prelude_h, C.hidden, T * HB, "save prelude_h");
                d2d(C.prelude_s0, stack_slot(0), T * HB, "save prelude_s0");
            } else if (p == 18 || p == 30) {
                d2d(C.bank0, stack_slot(2), T * HB, "save bank0");
                d2d(C.bank1, C.hidden, T * HB, "save bank1");
                d2d(C.hidden, C.prelude_h, T * HB, "restore prelude_h");
                d2d(stack_slot(0), C.prelude_s0, T * HB, "restore prelude_s0");
                stack_len = 1;
            }

            bool has_msg = (l >= 6 && l <= 17 && lp > 0);
            if (has_msg) {
                CUdeviceptr qptr = W.msg_input_query + (uint64_t)(l - 6) * 4ULL * HIDDEN * sizeof(float);
                int n_st = 1, n_q = 4, sstride = stack_stride;
                float feps = eps;
                void* args[] = { &C.bank0, &C.bank1, &qptr, &C.msgs, &n_st, &sstride, &n_q, &feps };
                launch_b(1, fn_block_attn_res, 1, uT, 1, 256, 1, 1, args);
            }

            CUdeviceptr attn_src = C.hidden;
            int n_attn_streams = 1;
            if (L.has_attn_res) {
                int n_q = L.is_sliding ? 1 : 3;
                int n_st = stack_len, sstride = stack_stride;
                float feps = eps;
                CUdeviceptr qptr = L.attn_res_q;
                void* args[] = { &C.stack, &C.hidden, &qptr, &C.attn_mix, &n_st, &sstride, &n_q, &feps };
                launch_b(1, fn_block_attn_res, 1, uT, 1, 256, 1, 1, args);
                attn_src = C.attn_mix;
                n_attn_streams = n_q;
            }

            if (has_msg) {
                int x3 = (n_attn_streams == 3) ? 1 : 0;
                int mb = 0;
                float feps = eps;
                void* args_n[] = { &attn_src, &C.msgs, &C.mg_xn, &C.mg_mn, &x3, &mb, &feps };
                launch_b(1, fn_msg_gate_norm, 3, uT, 1, 256, 1, 1, args_n);
                CUdeviceptr d0 = L.mg_down[0], d1 = L.mg_down[1], d2 = L.mg_down[2];
                void* args_d[] = { &C.mg_xn, &C.mg_mn, &d0, &d1, &d2, &C.mg_g };
                launch_b(1, fn_msg_gate_down_par, 8, 3, uT, 256, 1, 1, args_d);
                CUdeviceptr f0 = L.mg_forget[0], f1 = L.mg_forget[1], f2 = L.mg_forget[2];
                CUdeviceptr g0 = L.mg_gain[0],   g1 = L.mg_gain[1],   g2 = L.mg_gain[2];
                void* args_u[] = { &attn_src, &C.msgs, &C.mg_g, &f0, &f1, &f2, &g0, &g1, &g2, &C.gated, &x3, &mb };
                launch_b(1, fn_msg_gate_apply_par, 9, 3, uT, 256, 1, 1, args_u);
                attn_src = C.gated;
                n_attn_streams = 3;
            }

            const int xs_attn = n_attn_streams * HIDDEN;
            {
                CUdeviceptr nw0 = L.is_sliding ? L.in_norm : L.q_in_norm;
                CUdeviceptr nw1 = L.is_sliding ? L.in_norm : L.k_in_norm;
                CUdeviceptr nw2 = L.is_sliding ? L.in_norm : L.v_in_norm;
                CUdeviceptr sg = L.sg_attn_in, q9 = L.Q_attn_in;
                int xs = xs_attn, os = xs_attn;
                float feps = eps;
                void* args[] = { &attn_src, &nw0, &nw1, &nw2, &sg, &q9, &C.x_norm, &C.x_rot, &xs, &os, &feps };
                launch_b(2, fn_rmsnorm_r51_2304, (uint32_t)n_attn_streams, uT, 1, 256, 1, 1, args);
            }

            if (L.has_eora) {
                CUdeviceptr bw = L.q_eora_B;
                int din = HIDDEN, xs = xs_attn;
                void* args[] = { &bw, &C.x_norm, &C.eora_u, &din, &xs };
                launch_b(3, fn_eora_b, 32, uT, 1, 128, 1, 1, args);
            }

            {
                CUdeviceptr qp = L.q_pay, qs = L.q_sc, ogp = L.og_pay, ogs = L.og_sc;
                CUdeviceptr rp = L.rel_pay, rs = L.rel_sc, kp = L.k_pay, ks = L.k_sc, vp = L.v_pay, vs = L.v_sc;
                CUdeviceptr ea = L.has_eora ? L.q_eora_A : 0;
                CUdeviceptr eu = L.has_eora ? C.eora_u : 0;
                int shared_qkv = (n_attn_streams == 1) ? 1 : 0;
                int xs = xs_attn;
                int iT = T;
                const uint32_t gy = (uT + DENSE_NT - 1) / DENSE_NT;
                if (small && T == 1) {      // the decode kernel
                    int nf5 = L.kv_is_nf5 ? 1 : 0;
                    void* a_1[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &kp, &ks, &vp, &vs, &C.x_rot, &ea, &eu,
                                    &C.q_raw, &C.og_raw, &C.rel_raw, &C.k_raw, &C.v_raw, &shared_qkv, &nf5, &xs };
                    launch_b(4, fn_attn_qkv_uber, 268, 1, 1, 192, 1, 1, a_1);
                } else if (small) {
                    void* a_s[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &kp, &ks, &vp, &vs, &C.x_rot, &ea, &eu,
                                    &C.q_raw, &C.og_raw, &C.rel_raw, &C.k_raw, &C.v_raw, &shared_qkv, &xs, &iT };
                    launch_b(4, L.kv_is_nf5 ? fn_qkv_small_nf5 : fn_qkv_small_nf4, 34, (uT + 3) / 4, 1, 128, 1, 1, a_s);
                } else {
                    void* args_q[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &C.x_rot, &ea, &eu,
                                       &C.q_raw, &C.og_raw, &C.rel_raw, &xs, &iT };
                    launch_b(4, fn_attn_q_batch, 13, gy, 1, 128, 1, 1, args_q);
                    void* args_kv[] = { &kp, &ks, &vp, &vs, &C.x_rot, &C.k_raw, &C.v_raw, &shared_qkv, &xs, &iT };
                    launch_b(4, L.kv_is_nf5 ? fn_attn_kv_batch_nf5 : fn_attn_kv_batch_nf4, 4, gy, 1, 128, 1, 1, args_kv);
                }
            }

            {
                int is_sl = L.is_sliding ? 1 : 0;
                int kvm = (int)kv.mode;
                int pb = pos_base, xs = xs_attn;
                CUdeviceptr qns = L.q_norm_scale, rns = L.rel_norm_scale, rpr = L.rel_proj, sw = L.sink_w;
                CUdeviceptr kcw = L.k_sconv_w, kdw = L.k_dyn_wp, vcw = L.v_sconv_w, vdw = L.v_dyn_wp;
                float fqc = qk_clip, frc = rel_clip, feps = eps;
                void* args[] = { &C.q_raw, &C.rel_raw, &C.k_raw, &C.v_raw, &C.x_norm,
                                 &qns, &rns, &rpr, &sw, &kcw, &kdw, &vcw, &vdw,
                                 &kv.k_sconv, &kv.v_sconv,
                                 &C.q_ready, &C.rel_bias, &C.sink,
                                 &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc,
                                 &is_sl, &kvm, &pb, &xs, &fqc, &frc, &feps };
                launch_b(5, fn_kv_prep_chunk, 40, uT, 1, 128, 1, 1, args);
                int c1024 = 1024, iT = T, stride = 1024;
                void* a_k[] = { &C.k_raw, &stride, &kv.k_sconv, &c1024, &iT };
                if (!spec) launch_b(5, fn_sconv_state_commit, 4, 1, 1, 256, 1, 1, a_k);
                void* a_v[] = { &C.v_raw, &stride, &kv.v_sconv, &c1024, &iT };
                if (!spec) launch_b(5, fn_sconv_state_commit, 4, 1, 1, 256, 1, 1, a_v);
            }

            {
                int win = L.is_sliding ? SLIDING_WINDOW : 0;
                int cap = kv.cap;
                int kvm = (int)kv.mode;
                int pb = pos_base;
                void* a1[] = { &C.q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                               &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc,
                               &C.rel_bias, &C.part_out, &C.part_m, &C.part_l, &pb, &win, &cap, &kvm };
                if (kv.mode != KV_FP16) {
                    int vram_rows = INT_MAX, p_first = 0, q_end = 0;
                    CUdeviceptr tl[4] = { 0, 0, 0, 0 };
                    // (one-token chunks also find the token's own K/V there, hence >= for them)
                    const bool streamed = !L.is_sliding && tail.on() && pos_base + (small && T == 1 ? 1 : 0) > tail.vram_rows;
                    if (streamed) {
                        vram_rows = tail.vram_rows;
                        for (int i = 0; i < 4; ++i) tl[i] = tail.staged(p / 6, i);
                        tail.before_attention(p / 6, pos_base);
                    }
                    void* ab[] = { &C.q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                                   &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc,
                                   &C.rel_bias, &C.part_out, &C.part_m, &C.part_l, &pb, &win, &cap, &kvm, &p_first, &q_end,
                                   &tl[0], &tl[1], &tl[2], &tl[3], &vram_rows };
                    if (small && T == 1) {      // the decode kernels; they expect the token's own K/V in place already
                        store_kv(p, 1);
                        void* a_1[] = { &C.q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc, &C.rel_bias, &C.part_out, &C.part_m, &C.part_l,
                                        &d_pos, &win, &cap, &kvm, &tl[0], &tl[1], &tl[2], &tl[3], &vram_rows };
                        if (streamed) {
                            void* ac[] = { &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc, &tl[0], &tl[1], &tl[2], &tl[3], &win, &cap, &kvm, &pb };
                            launch_b(5, fn_kv_commit_chunk, 8, 1, 1, 128, 1, 1, ac);
                        }
                        launch_b(6, streamed ? fn_gqa_splitk1_tail : fn_gqa_splitk1, 8, 16, 1, 128, 1, 1, a_1);
                    } else if (!small) {
                        p_first = pos_base & ~15; q_end = pos_base + T;
                        launch_b(6, fn_gqa_batch1, 8, 16, (uint32_t)((q_end - p_first + 15) / 16), 96, 1, 1, ab);
                    } else {
                        // One group per run of positions between multiples of 16: the whole cache is read once per group.
                        for (p_first = pos_base; p_first < pos_base + T; p_first = q_end) {
                            q_end = std::min(pos_base + T, (p_first | 15) + 1);
                            const int n = q_end - p_first;
                            launch_b(6, n > 4 ? fn_gqa_batch1_g8 : n > 2 ? fn_gqa_batch1_g4 : fn_gqa_batch1_g2, 8, 16, 1, 96, 1, 1, ab);
                        }
                    }
                    if (streamed) tail.after_attention(p / 6, pos_base);
                } else {
                    launch_b(6, fn_gqa_chunk1, 8, 16, uT, 128, 1, 1, a1);
                }
                CUdeviceptr osg = L.sg_o_in;
                CUdeviceptr oun = L.has_eora ? C.o_unrot : 0;
                void* a2[] = { &C.part_out, &C.part_m, &C.part_l, &C.sink, &C.og_raw, &osg, &C.o_mid, &oun };
                launch_b(6, fn_gqa_chunk2, 24, uT, 1, 128, 1, 1, a2);
                if (!spec && !(small && T == 1 && kv.mode != KV_FP16)) store_kv(p, T);
            }

            {
                CUdeviceptr q3 = L.Q_o_in;
                void* args[] = { &C.o_mid, &q3, &C.o_rot };
                launch_b(7, fn_o_h8q3, 1, uT, 1, 128, 1, 1, args);
            }
            if (L.has_eora) {
                CUdeviceptr bw = L.o_eora_B;
                int din = 3072, xs = 3072;
                void* args[] = { &bw, &C.o_unrot, &C.eora_u, &din, &xs };
                launch_b(3, fn_eora_b, 32, uT, 1, 128, 1, 1, args);
            }
            {
                CUdeviceptr op = L.o_pay, os = L.o_sc;
                CUdeviceptr ea = L.has_eora ? L.o_eora_A : 0;
                CUdeviceptr eu = L.has_eora ? C.eora_u : 0;
                int iT = T;
                void* args[] = { &op, &os, &C.o_rot, &ea, &eu, &C.o_out, &iT };
                if (small && T <= 2) launch_b(7, fn_oproj_each, 72, uT, 1, 256, 1, 1, args);
                else if (small) launch_b(7, fn_oproj_small, 36, (uT + 3) / 4, 1, 64, 1, 1, args);
                else launch_b(7, fn_oproj_batch, 5, (uT + DENSE_NT - 1) / DENSE_NT, 1, 128, 1, 1, args);

                int rep = ((l % 6) == 0) ? 1 : 0;
                CUdeviceptr push_dst = rep ? stack_slot(stack_len) : 0;
                CUdeviceptr pac = L.post_attn_conv;
                int fused0 = 0;
                void* a_c[] = { &C.o_out, &pac, &kv.o_sconv, &C.hidden, &C.resid, &push_dst, &rep, &fused0 };
                launch_b(7, fn_sconv_resid_chunk, 9, uT, 1, 256, 1, 1, a_c);
                int c2304 = 2304, stride = 2304;
                void* a_s[] = { &C.o_out, &stride, &kv.o_sconv, &c2304, &iT };
                if (!spec) launch_b(7, fn_sconv_state_commit, 9, 1, 1, 256, 1, 1, a_s);
                if (rep) stack_len++;
            }

            CUdeviceptr ffn_in = C.attn_mix;
            {
                int n_st = stack_len, sstride = stack_stride, n_q = 1;
                float feps = eps;
                CUdeviceptr fq = L.ffn_res_q;
                void* args[] = { &C.stack, &C.resid, &fq, &C.attn_mix, &n_st, &sstride, &n_q, &feps };
                launch_b(1, fn_block_attn_res, 1, uT, 1, 256, 1, 1, args);
            }
            if (has_msg) {
                int x3 = 0, mb = 3;
                float feps = eps;
                void* args_n[] = { &C.attn_mix, &C.msgs, &C.mg_xn, &C.mg_mn, &x3, &mb, &feps };
                launch_b(1, fn_msg_gate_norm, 1, uT, 1, 256, 1, 1, args_n);
                CUdeviceptr d0 = L.mg_down[3];
                void* args_d[] = { &C.mg_xn, &C.mg_mn, &d0, &d0, &d0, &C.mg_g };
                launch_b(1, fn_msg_gate_down_par, 8, 1, uT, 256, 1, 1, args_d);
                CUdeviceptr f0 = L.mg_forget[3], g0 = L.mg_gain[3];
                void* args_u[] = { &C.attn_mix, &C.msgs, &C.mg_g, &f0, &f0, &f0, &g0, &g0, &g0, &C.gated, &x3, &mb };
                launch_b(1, fn_msg_gate_apply_par, 9, 1, uT, 256, 1, 1, args_u);
                ffn_in = C.gated;
            }
            {
                CUdeviceptr nw = L.post_attn_norm, sg = L.sg_gu, q9 = L.Q_gu;
                int xs = HIDDEN, os = HIDDEN;
                float feps = eps;
                void* args[] = { &ffn_in, &nw, &nw, &nw, &sg, &q9, &C.x_norm, &C.x_rot, &xs, &os, &feps };
                launch_b(2, fn_rmsnorm_r51_2304, 1, uT, 1, 256, 1, 1, args);
            }
            {
                CUdeviceptr rw = L.router_w, rb = L.router_bias;
                void* a_l[] = { &C.x_norm, &rw, &rb, &C.router_scores, &C.router_biased };
                launch_b(8, fn_router_logits, 16, uT, 1, 256, 1, 1, a_l);
                void* a_s[] = { &C.router_scores, &C.router_biased, &C.top8_ids, &C.top8_wts };
                launch_b(8, fn_router_select, 1, uT, 1, 128, 1, 1, a_s);
            }
            {
                CUdeviceptr gup = L.moe_gu_pay, gua = L.moe_gu_al, meta = L.moe_meta;
                int iT = T, ntm = small ? SMALL_T : MOE_NT;
                void* a_g[] = { &C.top8_ids, &iT, &ntm, &C.n_segs, &C.seg_info, &C.seg_entries };
                launch_b(8, fn_moe_group, 1, 1, 1, 256, 1, 1, a_g);
                void* args[] = { &gup, &gua, &meta, &C.n_segs, &C.seg_info, &C.seg_entries,
                                 &C.x_rot, &W.exp_lut_i8, &C.moe_gu };
                if (small && T == 1) {
                    void* a_1[] = { &gup, &gua, &meta, &C.top8_ids, &C.x_rot, &W.exp_lut_i8, &C.moe_gu };
                    launch_b(9, fn_moe_gu, 36, 8, 1, 128, 1, 1, a_1);
                } else if (small) launch_b(9, fn_moe_gu_small, 18, uT * 8, 1, 128, 1, 1, args);   // T <= 8: one segment per expert
                else launch_b(9, fn_moe_gu_grouped, 9, (uint32_t)moe_max_segments(T), 1, 256, 1, 1, args);
            }
            {
                CUdeviceptr dsg = L.sg_dn, dq9 = L.Q_dn;
                void* args[] = { &C.moe_gu, &dsg, &dq9, &C.moe_dn_rot };
                launch_b(10, fn_swiglu_r51_dn, 8, uT, 1, 128, 1, 1, args);
            }
            {
                CUdeviceptr dnp = L.moe_dn_pay, dna = L.moe_dn_al, meta = L.moe_meta;
                void* args[] = { &dnp, &dna, &meta, &C.n_segs, &C.seg_info, &C.seg_entries,
                                 &C.moe_dn_rot, &W.exp_lut_i8, &C.moe_dn };
                if (small && T == 1) {
                    void* a_1[] = { &dnp, &dna, &meta, &C.top8_ids, &C.moe_dn_rot, &W.exp_lut_i8, &C.moe_dn };
                    launch_b(11, fn_moe_dn, 36, 8, 1, 128, 1, 1, a_1);
                } else if (small) launch_b(11, fn_moe_dn_small, 18, uT * 8, 1, 128, 1, 1, args);
                else launch_b(11, fn_moe_dn_grouped, 9, (uint32_t)moe_max_segments(T), 1, 256, 1, 1, args);
            }
            {
                void* a_w[] = { &C.moe_dn, &C.top8_wts, &C.moe_sum };
                launch_b(11, fn_moe_wsum_chunk, 9, uT, 1, 256, 1, 1, a_w);
                CUdeviceptr pmc = L.post_mlp_conv;
                CUdeviceptr no_push = 0;
                int rep0 = 0;
                int fused1 = 1;
                void* a_c[] = { &C.moe_sum, &pmc, &kv.mlp_sconv, &C.resid, &C.hidden, &no_push, &rep0, &fused1 };
                launch_b(11, fn_sconv_resid_chunk, 9, uT, 1, 256, 1, 1, a_c);
                int c2304 = 2304, iT = T, stride = 2304;
                void* a_s[] = { &C.moe_sum, &stride, &kv.mlp_sconv, &c2304, &iT };
                if (!spec) launch_b(11, fn_sconv_state_commit, 9, 1, 1, 256, 1, 1, a_s);
            }
            if (draft_on && (p == 17 || p == 29 || p == 41))
                d2d(C.taps + (uint64_t)((p - 17) / 12) * chunk_cap * HB, C.hidden, T * HB, "draft tap");
        }

        if (draft_on) {     // fourth tap: the final norm of every token (also what the head reads below)
            int n_st = stack_len, sstride = stack_stride, n_q = 1, xs = HIDDEN, os = HIDDEN;
            float feps = eps;
            void* a1[] = { &C.stack, &C.hidden, &W.final_res_q, &C.attn_mix, &n_st, &sstride, &n_q, &feps };
            launch_b(1, fn_block_attn_res, 1, uT, 1, 256, 1, 1, a1);
            void* a2[] = { &C.attn_mix, &W.final_norm_w, &W.final_norm_w, &W.final_norm_w, &W.head_sg, &W.head_Q, &C.x_norm, &C.x_rot, &xs, &os, &feps };
            launch_b(2, fn_rmsnorm_r51_2304, 1, uT, 1, 256, 1, 1, a2);
            d2d(C.taps + (uint64_t)3 * chunk_cap * HB, C.x_norm, T * HB, "draft tap");
        }
        auto finish = [&](int n) {      // the first n tokens are final
            if (draft_on) draft.commit(C.taps, chunk_cap, n, pos_base);
            pos += n;
            kv_tokens.insert(kv_tokens.end(), toks, toks + n);
            cu.check(cu.cuMemsetD32Async(d_pos, (unsigned int)pos, 1, st), "chunk set d_pos");
            tail.prefetch(pos);
        };
        if (!spec) finish(T);
        if (!spec && !compute_head) return 0;

        // ---- Head for one token of the chunk (into the single-token scratch buffers) ----
        auto head = [&](int ht) {
        {
            CUdeviceptr last_stack = C.stack + (uint64_t)ht * HB;
            CUdeviceptr last_hidden = C.hidden + (uint64_t)ht * HB;
            int n_st = stack_len, sstride = stack_stride, n_q = 1;
            float feps = eps;
            void* args[] = { &last_stack, &last_hidden, &W.final_res_q, &d_attn_mix, &n_st, &sstride, &n_q, &feps };
            launch_b(1, fn_block_attn_res, 1, 1, 1, 256, 1, 1, args);
        }
        {
            int xs = HIDDEN, os = HIDDEN;
            float feps = eps;
            void* args[] = { &d_attn_mix, &W.final_norm_w, &W.final_norm_w, &W.final_norm_w,
                             &W.head_sg, &W.head_Q, &d_x_norm, &d_x_rot, &xs, &os, &feps };
            launch_b(2, fn_rmsnorm_r51_2304, 1, 1, 1, 256, 1, 1, args);
        }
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
        {
            int vsz = VOCAB, nblks = 256;
            CUdeviceptr no_pos = 0;
            void* ag1[] = { &d_logits, &d_arg_vals, &d_arg_ids, &vsz };
            launch_b(12, fn_argmax1, (uint32_t)nblks, 1, 1, 256, 1, 1, ag1);
            void* ag2[] = { &d_arg_vals, &d_arg_ids, &d_arg_out_id, &d_arg_out_val, &no_pos, &nblks };
            launch_b(12, fn_argmax2, 1, 1, 1, 256, 1, 1, ag2);
        }
        };
        if (spec) {
            int n = 0;
            do {
                head(n);
                spec_next = spec_pick(n);
                ++n;
            } while (n < T && toks[n] == spec_next);
            for (int p = 0; p < NUM_PASSES; ++p) { spec_ptrs(p); commit_pass(p, n); }
            C = C0;
            spec_accepted = n;
            finish(n);
            return spec_next;
        }
        head(T - 1);
        if (out_logits_cpu) {
            cu.check(cu.cuMemcpyDtoHAsync_v2(out_logits_cpu, d_logits, VOCAB * sizeof(float), st), "logits DtoH");
            gpu.wait(st, "logits sync");
            uint32_t best = 0;
            float bv = out_logits_cpu[0];
            for (int i = 1; i < VOCAB; ++i) if (out_logits_cpu[i] > bv) { bv = out_logits_cpu[i]; best = (uint32_t)i; }
            return best;
        }
        cu.check(cu.cuMemcpyDtoHAsync_v2(h_argmax_id, d_arg_out_id, sizeof(uint32_t), st), "argmax DtoH");
        gpu.wait(st, "argmax sync");
        return *h_argmax_id;
    }

    // Standard top-p / top-k / temperature sampler on CPU (runs only when temp > 0). top_k <= 0 means no top-k limit.
    static uint32_t sample_logits(std::vector<float>& logits, float temp, float top_p, int top_k,
                                  std::vector<uint32_t> recent, float rep_penalty, std::mt19937& rng,
                                  const std::function<bool(uint32_t)>& allowed = {}) {
        if (rep_penalty > 1.0f && !recent.empty()) {
            std::sort(recent.begin(), recent.end());        // once per distinct token, however often it occurs
            recent.erase(std::unique(recent.begin(), recent.end()), recent.end());
            for (uint32_t t : recent) {
                if (t < logits.size()) {
                    logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_penalty) : (logits[t] * rep_penalty);
                }
            }
        }
        const bool greedy = temp <= 1e-4f;
        if (greedy && !allowed) {
            return (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        // Partial sort top-k candidates
        int k = (top_k > 0 && top_k < (int)logits.size()) ? top_k : (int)logits.size();
        if (allowed) k = greedy ? 64 : std::min(k, 1000);
        std::vector<std::pair<float, uint32_t>> cand(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) cand[i] = { logits[i], (uint32_t)i };
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        const auto better = [](const auto& a, const auto& b) { return a.first > b.first; };
        if (allowed) {
            std::sort(cand.begin(), cand.begin() + k, better);
            const auto end = std::remove_if(cand.begin(), cand.begin() + k, [&](const auto& c) { return !allowed(c.second); });
            if (end == cand.begin()) {      // nothing the model had in mind: the best of the rest
                std::sort(cand.begin() + k, cand.end(), better);
                const auto it = std::find_if(cand.begin() + k, cand.end(), [&](const auto& c) { return allowed(c.second); });
                if (it == cand.end()) throw std::runtime_error("no token can continue the reply");
                return it->second;
            }
            if (greedy) return cand[0].second;
            k = (int)(end - cand.begin());
        }
        cand.resize(k);
        std::sort(cand.begin(), cand.end(), better);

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

// Produces the reply one token at a time, by plain decoding or, with a drafter loaded, by speculation. Both give the same
// tokens: every emitted token is the target's own argmax, or one draw of `rng` from the target's logits.
struct TokenDecoder {
    Neutrino2Engine& eng;
    float temp, top_p;
    int top_k;
    std::mt19937& rng;
    uint32_t stop_tok;
    std::vector<float> logits;
    std::vector<uint32_t> recent, ahead;    // last 64 tokens (repetition penalty); accepted tokens not handed out yet
    size_t ahead_i = 0;
    size_t replay = 0;
    uint32_t saved_next = 0;
    float rep_penalty = 1.05f;              // for tokens in `recent`; used when sampling, 1 = none
    int max_draft = 7;
    float min_conf = 0.6f;
    std::function<bool(uint32_t)> allowed;      // rules for the reply (unset = none): may this token come next?
    std::function<void(uint32_t)> chosen;       // told about every token, in order, before `allowed` is asked about the next one

    TokenDecoder(Neutrino2Engine& e, float t, float p, int k, std::mt19937& r, uint32_t stop)
        : eng(e), temp(t), top_p(p), top_k(k), rng(r), stop_tok(stop), logits(Neutrino2Engine::VOCAB) {}

    bool sampling() const { return temp > 1e-4f; }
    // Reads the prompt and returns the first token (or CANCELLED, see prefill()).
    uint32_t start(const std::vector<uint32_t>& prompt, bool reuse_prefix, size_t* reused, const ReadHooks& hooks = {}) {
        const uint32_t t = eng.prefill(prompt, sampling() ? logits.data() : nullptr, reuse_prefix, reused, hooks);
        if (t == Neutrino2Engine::CANCELLED) return t;
        return pick(t);
    }
    // The saved reply is in the K/V except for its last token, which has been sampled already.
    uint32_t resume(size_t prompt, uint32_t next) {
        replay = eng.kv_tokens.size() - prompt + 1;
        saved_next = next;
        return replay_next();
    }
    size_t pending() const { return replay + ahead.size() - ahead_i; }
    // The token after `cur` (the last one returned). budget = tokens the caller can still use, including this one.
    uint32_t next(uint32_t cur, int budget) {
        if (replay) return replay_next();
        if (ahead_i < ahead.size()) return ahead[ahead_i++];
        remember(cur);
        if (!eng.draft_on) {
            return pick(eng.forward_1tok(cur, true, sampling() ? logits.data() : nullptr));
        }
        uint32_t last = cur;
        ahead.clear(); ahead_i = 0;
        eng.speculate(cur, std::min(max_draft, budget - 1), min_conf, [&](int t) {
            if (t > 0) remember(last);
            eng.read_head(sampling() ? logits.data() : nullptr);
            return last = pick(*eng.h_argmax_id);
        }, ahead, stop_tok);
        return ahead[ahead_i++];
    }

private:
    uint32_t replay_next() {
        --replay;
        const uint32_t t = replay ? eng.kv_tokens[eng.kv_tokens.size() - replay] : saved_next;
        if (replay) remember(t);
        if (chosen) chosen(t);
        return t;
    }
    void remember(uint32_t t) { recent.push_back(t); if (recent.size() > 64) recent.erase(recent.begin()); }
    // The next token, from `logits` when sampling, else `best`, the model's favourite.
    uint32_t pick(uint32_t best) {
        if (sampling()) best = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, recent, rep_penalty, rng, allowed);
        else if (allowed && !allowed(best)) {
            eng.read_head(logits.data());
            best = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, {}, 1.0f, rng, allowed);
        }
        if (chosen) chosen(best);
        return best;
    }
};
