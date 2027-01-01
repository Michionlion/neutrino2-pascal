#pragma once
#include "cuda_drv.h"
#include "n2_launch.h"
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
#include <charconv>
#include "n2_draft.h"
#include "copy_draft.h"
#include "n2_kv_tail.h"
#include "n2_vision.h"
#include "sampler.h"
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

// Save a system prefix inside the first prompt chunk, before any ring can wrap.
struct PromptSnapshot {
    CUdeviceptr device = 0;
    int rows = 0;
};

// Tests only: the final norm of every token of one chunk, see forward_chunk() and read_row().
struct ChunkRows {
    CUdeviceptr x_norm = 0, x_rot = 0;
    int n = 0;
};

// What prefill() does between two chunks.
struct ReadHooks {
    std::function<bool()> keep_going;           // asked before every chunk; false makes prefill() return CANCELLED
    std::vector<size_t> marks;                  // positions to stop at on the way (0 = none), and what to do there
    std::function<void(size_t)> at_mark;
    std::function<void(size_t, double)> progress;   // position, seconds spent on this chunk (excluding the hooks)
    size_t pictures_checked = 0;                // prefix whose picture digests were matched by PrefixCache
    PromptSnapshot initial;                     // publish with at_mark after the chunk succeeds
};

struct Neutrino2Engine {
    static constexpr int HIDDEN = 2304;
    static constexpr int VOCAB = 200058;
    static constexpr int NUM_PASSES = 48;
    static constexpr int SLIDING_WINDOW = 1024;
    // Tokens per block in the batched projections (N2_DENSE_NT, N2_KV_BATCH, N2_O_NT).
    static constexpr int DENSE_NT = n2_launch::QTokens, KV4_NT = n2_launch::KV4Tokens, KV5_NT = n2_launch::KV5Tokens, O_NT = n2_launch::OTokens;
    static constexpr int F16_NT = 4;    // the same in the message gates and the router (N2_F16_NT)
    static constexpr int SMALL_T = 8;   // chunks up to this size use the small-batch kernels
    static constexpr int OPROJ_T = POLARIS ? 7 : SMALL_T;
    static constexpr int I8_OPROJ_T = 4;    // INT8 has its own set of small output projections
    static constexpr bool FUSE_PROJECTIONS = POLARIS || BLACKWELL;
    static constexpr bool INT8_PROJECTIONS = !BLACKWELL;
    static constexpr int STACK_SLOTS = 4;   // earlier states kept for the residual mix
    static constexpr int MAX_CHUNK = 1024;
    static constexpr int DN_ROT = 8 * 2 * 4 * 37;   // words per token in moe_dn_rot: 8 experts x 2 sub-blocks x N2_XQ int4
    static constexpr int Q_PACK = 24 * 32 + 24;     // words per token in the packed queries (N2_Q_PACK)
    static constexpr int MOE_NT = n2_launch::MoETokens, MOE_MID = n2_launch::MoEMid;
    static int large_segments(int tokens) {
        // Each expert has at most one incomplete segment. A large segment has at least MOE_MID + 1 entries.
        const int n = tokens * 8;
        return std::min(n / (MOE_MID + 1), (n + 128 * (MOE_NT - MOE_MID - 1)) / MOE_NT);
    }

    GpuContext gpu;
    Neutrino2Weights W;
    KvMode kv_mode = KV_Q8;
    // Attention passes at the end that multiply their projections in INT8, 0 = none. Approximate: answers can change.
    // Set it before init() or attach_session(). Later changes have no effect, see int8_count().
    int int8_passes = 0;
    int max_seq = 16384;
    int kv_vram_rows = 0;    // global-attention positions kept in VRAM, the rest is streamed from RAM (0 = all in VRAM, -1 = as many as fit)
    KvTail tail;
    size_t extra_reserve = 0;               // VRAM init() leaves for what is loaded later (the drafter: draft_reserve())
    static size_t draft_reserve(int chunk) {
        // Callers can request more than MAX_CHUNK before init() limits the actual layout.
        chunk = std::clamp(chunk, 1, MAX_CHUNK);
        ChunkBufs b;
        const size_t n = b.layout(0, chunk, attn_tokens(chunk));
        return (172ULL << 20) + (n - b.small_end < spec_bytes() ? spec_bytes() : 0);
    }
    static constexpr uint32_t CANCELLED = ~0u;      // prefill() was told to stop
    int pos = 0;
    int last_start = 0;                             // first position of the last forward pass

    // Compiled CUDA functions
    CUfunction fn_block_attn_res[4] = {};       // for 2..5 states
    CUfunction fn_res_rmsnorm[4] = {}, fn_res_rmsnorm_i8[4] = {};     // fused block_attn_res + rmsnorm_r51
    CUfunction fn_msg_gate_down = nullptr;
    CUfunction fn_msg_gate_down_batch = nullptr, fn_msg_gate_apply_batch = nullptr, fn_router_logits_batch = nullptr;     // for T > SMALL_T
    CUfunction fn_msg_gate_apply[3] = {};       // 1, 4, 8 tokens per block
    CUfunction fn_msg_gate_apply_rmsnorm[2] = {}; // fused 1-tok msg_gate_apply + rmsnorm_r51(_i8)
    CUfunction fn_msg_gate_prep[4] = {};        // fused 1-tok block_attn_res + msg_gate_down (2..5 states)
    CUfunction fn_rmsnorm_r51_2304 = nullptr, fn_rmsnorm_r51_2304_i8 = nullptr;     // _i8: quantized output for the experts
    CUfunction fn_eora_b[2] = {};               // 1, 4 tokens per block
    CUfunction fn_qkv[2][SMALL_T + 1] = {};     // [K and V in NF5][tokens], up to SMALL_T tokens
    CUfunction fn_kv_qkv_prep_1tok = nullptr;
    CUfunction fn_gqa_direct = nullptr;
    CUfunction fn_gqa_splitk1 = nullptr;
    CUfunction fn_gqa_reduce = nullptr;
    CUfunction fn_gqa_reduce_h8q3 = nullptr;
    CUfunction fn_gqa_reduce_h8q3_prompt = nullptr;
#ifdef N2_USE_PASCAL_REDUCER256
    CUfunction fn_gqa_reduce_h8q3_256 = nullptr;
#endif
    CUfunction fn_o_h8q3 = nullptr;
    CUfunction fn_eora_b_rotate = nullptr;
    CUfunction fn_oproj_sconv_resid = nullptr;
    CUfunction fn_oproj[OPROJ_T + 1] = {};
    struct {                                    // the projections in INT8, bound if any pass uses them
        CUfunction quant = nullptr, qkv[2][SMALL_T + 1] = {}, oproj[I8_OPROJ_T + 1] = {}, oproj_resid = nullptr;
        CUfunction q_batch = nullptr, kv_batch[2] = {}, o_batch = nullptr;
    } fn_i8;
    CUfunction fn_router_logits[2] = {};        // 1, 4 tokens per block
    CUfunction fn_router_fused_t1 = nullptr;
    CUfunction fn_norm_router[5] = {}, fn_norm_eora[5] = {};   // Polaris, 1 token: mix of 1..5 states + norm + rotation + router or Q EoRA B
    CUfunction fn_router_select = nullptr;
    CUfunction fn_moe_gu = nullptr;
    CUfunction fn_moe_gu_swiglu = nullptr;
    CUfunction fn_swiglu_r51_dn = nullptr;
    CUfunction fn_moe_dn = nullptr;
    CUfunction fn_moe_dn_reduce_1tok = nullptr;
    CUfunction fn_moe_reduce = nullptr;
    CUfunction fn_lm_t1[4] = {}, fn_lm_t2[4] = {}, fn_lm_t3[4] = {}, fn_lm_t0[4] = {};     // 1, 2, 4, 8 tokens
    CUfunction fn_argmax1 = nullptr;
    CUfunction fn_argmax2 = nullptr;
    CUfunction fn_inc_pos = nullptr;
    CUfunction fn_sample_rep_init = nullptr, fn_sample_find_max = nullptr, fn_sample_compact = nullptr, fn_sample_select = nullptr;

    // Chunked prefill (see forward_chunk)
    CUfunction fn_kv_prep_chunk = nullptr, fn_kv_prep_prompt = nullptr;
    CUfunction fn_kv_commit_chunk = nullptr;
    CUfunction fn_spec_commit_kv = nullptr;
    CUfunction fn_spec_commit_sconv = nullptr;
    CUfunction fn_sconv_state_commit = nullptr;
    CUfunction fn_sconv_resid_chunk = nullptr;
    CUfunction fn_moe_wsum_chunk = nullptr;
    CUfunction fn_gqa_chunk1 = nullptr;
    CUfunction fn_eora_b_batch = nullptr;
    CUfunction fn_attn_q_batch = nullptr, fn_attn_q_batch_wide = nullptr;
    CUfunction fn_attn_kv_batch_nf4 = nullptr;
    CUfunction fn_attn_kv_batch_nf5 = nullptr;
    CUfunction fn_expand_kv_nf5 = nullptr, fn_attn_kv_expanded = nullptr, fn_attn_kv_expanded_wide = nullptr;
    CUfunction fn_attn_kv_batch_wide[2] = {};
    CUfunction fn_oproj_batch = nullptr, fn_oproj_batch_wide = nullptr;
    CUfunction fn_gqa_batch1 = nullptr, fn_gqa_batch1_q4 = nullptr, fn_gqa_batch1_window = nullptr;
    CUfunction fn_gqa_verify_q8 = nullptr;
    CUfunction fn_moe_group = nullptr, fn_moe_pack = nullptr;
    CUfunction fn_moe_gu_large = nullptr, fn_moe_dn_large = nullptr;
    CUfunction fn_moe_gu_grouped = nullptr;
    CUfunction fn_moe_dn_grouped = nullptr;
    CUfunction fn_moe_gu_short = nullptr, fn_moe_dn_short = nullptr;
    CUfunction fn_moe_gu_small = nullptr, fn_moe_dn_small = nullptr, fn_gqa_batch1_g8 = nullptr, fn_gqa_batch1_g4 = nullptr, fn_gqa_batch1_g2 = nullptr, fn_gqa_splitk1_tail = nullptr, fn_copy_f32 = nullptr;
    // Tokens per prefill chunk; <= 1 means token-by-token. Set it before init(), which allocates the chunk
    // buffers and shrinks the chunk if the scratch space would push MoE layers
    // out of VRAM. Lowering it after init() is fine.
    int prefill_chunk = 512;
    int min_chunk = 1;       // vision can require a larger chunk for its scratch
    int chunk_cap = 0;       // chunk buffers allocated at init for this many tokens
    struct ChunkBufs {
        CUdeviceptr taps = 0, prelude_h = 0, bank0 = 0, hidden = 0, stack = 0, msgs = 0, mg_g = 0, eora_u = 0, n_segs = 0, seg_info = 0;
        CUdeviceptr x_norm = 0, x_rot = 0, gated = 0, q_raw = 0, og_raw = 0, rel_raw = 0, k_raw = 0, v_raw = 0;
        CUdeviceptr k_stage = 0, v_stage = 0, k_stage_sc = 0, v_stage_sc = 0, q_ready = 0, rel_bias = 0, sink = 0, part_out = 0, part_m = 0, part_l = 0;
        CUdeviceptr o_mid = 0, o_unrot = 0, o_rot = 0, o_out = 0, ffn_mix = 0, ffn_gated = 0, ffn_norm = 0, ffn_rot = 0;
        CUdeviceptr router_scores = 0, router_biased = 0, top8_ids = 0, top8_wts = 0, seg_entries = 0, moe_packed = 0, moe_gu = 0, moe_dn_rot = 0, moe_dn = 0, moe_sum = 0;
        CUdeviceptr start = 0;
        CUdeviceptr shared = 0;     // from here on it is free again when a chunk is done
        size_t small_end = 0;       // chunks of up to SMALL_T tokens touch nothing beyond this offset
        int cap = 0;                // tokens there is room for

        // Place everything from `base` on, for chunks of up to tm tokens whose attention takes up to ta at a time. Returns the bytes needed.
        // What a pass only needs in different steps shares memory: (1) inputs of the attention: mix, norm, projections, (2) attention, for ta
        // tokens at a time because its partial sums take 300 KiB per token, (3) output projection, (4) experts.
        size_t layout(CUdeviceptr base, int tm, int ta) {
            size_t end = 0; small_end = 0; cap = tm; start = base;
            auto size = [](size_t words, int rows) { return (words * 4 * rows + 255) & ~(size_t)255; };
            auto place = [&](size_t& at, CUdeviceptr& p, size_t words, int rows) {
                p = base + at; small_end = std::max(small_end, at + words * 4 * (size_t)std::min(rows, SMALL_T)); at += size(words, rows);
            };
            auto put = [&](size_t& at, CUdeviceptr& p, size_t words) { place(at, p, words, tm); };
            const size_t H = HIDDEN;
            // For the whole chunk. The drafter's taps: hidden after passes 17, 29 and 41 and the final norm. The first two are also what the second
            // and the third loop take over from the loop before, and the others are free while the loops run.
            put(end, taps, 4 * H); prelude_h = taps + (uint64_t)2 * tm * H * 4; bank0 = taps + (uint64_t)3 * tm * H * 4;
            put(end, hidden, H); put(end, stack, 3 * H);
            place(end, msgs, 4 * H, tm);            // the fourth slot of the stack is filled after its last use
            put(end, mg_g, 3 * 64); put(end, eora_u, 32);
            shared = base + end;

            size_t at = end;
            put(at, x_norm, 3 * H); put(at, x_rot, 3 * H);                      // (1), x_norm is read until (2)
            const size_t hole = at - size(3 * H, tm), hole_end = at;            // x_rot is free in (2)
            { size_t t = at; put(t, gated, 3 * H); }                            // free when the projections are written
            put(at, q_raw, 3072); put(at, og_raw, 3072); put(at, rel_raw, 384); put(at, k_raw, 1024); put(at, v_raw, 1024);
            put(at, k_stage, 8 * 128 / 2); put(at, v_stage, 8 * 128 / 2); put(at, k_stage_sc, 8); put(at, v_stage_sc, 8);
            o_rot = q_raw; o_out = x_norm;                                      // (2) and (3) write them after the last read of the other
            size_t in = hole;
            auto fit = [&](CUdeviceptr& p, size_t words) { place(in + size(words, ta) <= hole_end ? in : at, p, words, ta); };      // (2)
            const bool first = size(24 * 16 * 128, ta) <= hole_end - hole;
            if (first) fit(part_out, 24 * 16 * 128);
            fit(rel_bias, 24 * 1024); for (CUdeviceptr* p : { &q_ready, &o_mid, &o_unrot }) fit(*p, 3072);
            fit(part_m, 24 * 16); fit(part_l, 24 * 16); fit(sink, 24);
            if (!first) fit(part_out, 24 * 16 * 128);                           // the largest one goes last: see small_end
            size_t ex = end;
            put(ex, ffn_mix, H); put(ex, ffn_rot, 4 * 4 * 37); put(ex, router_scores, 128); put(ex, router_biased, 128);        // (4)
            // Both score buffers are free after routing. The first has room for 32 descriptors per token. Up to 8 tokens need 8 per token, more
            // need two lists of 128 and at most floor(8 * tm / (MOE_MID + 1)) others.
            seg_info = router_scores; n_segs = router_biased; seg_entries = n_segs + 256;
            put(ex, top8_ids, 8); put(ex, top8_wts, 8); put(ex, moe_dn_rot, DN_ROT);
            { size_t t = ex; put(t, ffn_gated, H); put(t, ffn_norm, H); }       // read before the expert projections
            if constexpr (POLARIS) {
                // Medium and large projections run in sequence, sharing the buffer for packed activations.
                // With small-batch kernels disabled, even short chunks use the medium projection.
                constexpr int words = 4 * n2_launch::MoEPack;
                const int slots = std::max(MOE_MID * std::min(128, tm * 8), MOE_NT * large_segments(tm));
                moe_packed = base + ex;
                ex += size(words, slots);
            }
            // Keep the largest row buffer last. Its placement includes all the packed inputs in small_end.
            put(ex, moe_gu, 8 * H);
            moe_dn = moe_gu; moe_sum = ffn_mix;                                 // written after the last read of the other
            return std::max(at, ex);
        }
    } C, wide;
    // While the whole text is in VRAM, the staging buffers for K/V in RAM are idle. They lie behind the chunk buffers, and chunks of up to wide.cap
    // tokens (0 = none, at most max_chunk) take both.
    int max_chunk = MAX_CHUNK;
    // Tokens whose attention runs together. Fewer than the whole chunk, because its partial sums are the largest buffers of all.
    static inline int attn_batch = 128;
    static int attn_tokens(int tm) { return std::min(tm, attn_batch); }
    uint64_t chunk_bytes_total = 0;

    static constexpr size_t spec_bytes() {      // for load_drafter(), with room for alignment
        const size_t n = (size_t)NUM_PASSES * SMALL_T, F = sizeof(float);
        return n * (2 * 2048 + 2 * 32 + 2 * 1024 * F + 2 * HIDDEN * F) + SMALL_T * (VOCAB + 512 + 2) * F + 16 * 256;
    }

    // Pictures (see n2_vision.h). Token IDs from image::FIRST_ID on stand for pieces of the album's pictures.
    std::unique_ptr<VisionEncoder> vision;
    int picture_tokens = 0;                                // most tokens a picture may have, 0 = no encoder
    image::Album* album = nullptr;                         // of the running request

    // What the head writes for T tokens: logits [T, VOCAB], argmax ids and values [T], scratch [T, 256].
    struct HeadOut { CUdeviceptr logits = 0, blk_vals = 0, blk_ids = 0, id = 0, val = 0; };

    // Speculative decoding (see speculate)
    DraftHead draft;
    CopyDraft copy_draft;
    bool draft_on = false;
    struct SpecCommitDesc {
        CUdeviceptr k_stage, v_stage, k_stage_sc, v_stage_sc;
        CUdeviceptr k_cache, v_cache, k_cache_sc, v_cache_sc;
        CUdeviceptr k_raw, v_raw, o_out, moe_sum;
        CUdeviceptr k_sconv, v_sconv, o_sconv, mlp_sconv;
        int is_sliding, kv_cap, kv_mode, pad;
    };
    struct {                                               // K/V staging and conv inputs of every pass, kept until the
        CUdeviceptr k_stage = 0, v_stage = 0, k_sc = 0, v_sc = 0, k_raw = 0, v_raw = 0, o_out = 0, moe_sum = 0;   // accepted length is known
        CUdeviceptr descs = 0;                             // [NUM_PASSES] SpecCommitDesc for 2-launch commit!
        HeadOut head;                                      // for SMALL_T tokens
        int row = -1;                                      // the token being verified (-1: none, see read_head)
        bool on_host = false;                              // the argmax ids have arrived in h_argmax_id
    } spec_buf;
    std::function<uint32_t(int)> spec_pick;                // set while verifying: target's choice after chunk token t
    int spec_accepted = 0;
    uint32_t spec_next = 0;
    struct { uint64_t rounds = 0, drafted = 0, copied = 0, tokens = 0; double draft_ms = 0, verify_ms = 0; } spec_stats;

    int small_t = SMALL_T;                                 // 0 turns the small-batch kernels off (benchmarks)

    GpuContext::Graph graph_decode, graph_direct, graph_body, graph_spec[SMALL_T + 1];

    bool direct_q8() const {
        return POLARIS && (kv_mode == KV_Q8 || kv_mode == KV_Q8Q4) && pos < n2_launch::GqaDirectKeys;
    }
    size_t decode_graph_launches() const { return graph_decode.launches + graph_direct.launches; }

    bool use_cuda_graphs = true;

    // Per-pass KV & short-conv states (48 passes)
    PassKvState passes[NUM_PASSES];
    CUdeviceptr checkpoint_state = 0;  // short convolutions and sliding rings, in snapshot order
    size_t checkpoint_size = 0;
    int pass_layer[NUM_PASSES] = {};
    int pass_loop_idx[NUM_PASSES] = {};

    // Static scratch arena (zero runtime allocs!)
    CUdeviceptr d_hidden = 0;        // [2304]
    CUdeviceptr d_resid = 0;         // [2304]
    CUdeviceptr d_stack = 0;         // [STACK_SLOTS, 2304] (block attention residual stack)
    CUdeviceptr d_prelude_h = 0;     // [2304]
    CUdeviceptr d_prelude_s0 = 0;    // [2304]
    CUdeviceptr d_bank = 0;          // [2, 2304] previous states, or [12, 4, 2304] mixed messages on Polaris
    CUdeviceptr d_msgs = 0;          // [4, 2304] when mixing separately for each layer
    CUdeviceptr d_attn_mix = 0;      // [3, 2304]
    CUdeviceptr d_gated = 0;         // [3, 2304]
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
    CUdeviceptr d_moe_dn_rot = 0;    // [8, 2, n2_launch::DecodeXQ] int4
    CUdeviceptr d_moe_dn = 0;        // [8, 2304]
    HeadOut head_out;                // for 1 token
    CUdeviceptr d_pos = 0;           // [1] int32 device-side token position (for CUDA Graphs!)
    CUdeviceptr d_sync_cnt = 0;      // [max(256, chunk_cap)] self-resetting CTA arrival counters for fused glue kernels
    size_t sync_cnt_bytes = 0;
    // On-GPU sampler scratch (<36 KiB VRAM!)
    CUdeviceptr d_sample_cand_val = 0, d_sample_cand_id = 0, d_sample_blk_max = 0;
    CUdeviceptr d_sample_meta = 0;   // [0]=cand_cnt(u32), [1]=max(f32), [2]=need_max(i32), [3..4]=out(u32[2])
    CUdeviceptr d_sample_recent = 0; // mapped-host [64] uint32_t deduplicated recent IDs
    uint32_t* h_sample_recent = nullptr;
    uint32_t* h_sample_out = nullptr;

    // Pinned host staging ring (256 slots -> zero CPU/GPU overwrite race during long prefills!)
    int embed_slots = 256;           // or more, for a larger chunk
    float* h_embed_ring = nullptr;
    CUdeviceptr d_embed_ring = 0;    // the same memory as seen by kernels
    int embed_ring_idx = 0;
    CUevent embed_read = nullptr;    // the GPU has fetched what was in the ring
    void wait_embed() { gpu.cu.check(gpu.cu.cuEventSynchronize(embed_read), "embed ring sync"); }
    CUevent pace[2] = {};           // see forward_chunk
    uint32_t* h_argmax_id = nullptr;
    float* h_argmax_val = nullptr;
    std::vector<uint32_t> kv_tokens; // Exact tokens currently loaded in KV+sconv cache (enables prefix reuse!)

    uint64_t kv_bytes_total = 0;
    uint64_t scratch_bytes_total = 0;

    // The number in a command line option: digits only, 0-48, and above 0 only in a build with the INT8 kernels.
    static int parse_int8_passes(const std::string& s) {
        unsigned n = 0;
        const char* const end = s.data() + s.size();
        const auto r = std::from_chars(s.data(), end, n);
        if (r.ec != std::errc{} || r.ptr != end || n > (unsigned)NUM_PASSES) throw std::runtime_error("--int8-passes must be 0-48, not '" + s + "'");
        if (n && !INT8_PROJECTIONS) throw std::runtime_error("--int8-passes needs the Pascal or Polaris build");
        return (int)n;
    }
    // Passes this session really runs in INT8. Captured graphs and saved states depend on it, so it is final once the kernels are bound.
    int int8_count() const { return NUM_PASSES - int8_from; }
    bool int8_pass(int p) const { return INT8_PROJECTIONS && p >= int8_from; }

    // Optional per-stage GPU profiler
    struct StageProfile {
        static constexpr int N = 13;
        static constexpr const char* NAMES[N] = {
            "embed+d2d", "res+msggate", "rmsnorm+r51", "eora_b",
            "attn_qkv", "kv_prep", "gqa_attn", "o_proj+rot",
            "router", "moe_gu", "swiglu+r51", "moe_dn+red", "lm_head+arg"
        };
        double ms[N] = {};
        int launches[N] = {};
        CUevent ev_a = nullptr, ev_b = nullptr;
    };
    StageProfile* prof = nullptr;

    // Bytes of the chunk buffers for chunks of up to tm tokens.
    static size_t chunk_scratch_bytes(int tm) { return tm > 1 ? ChunkBufs{}.layout(0, tm, attn_tokens(tm)) : 0; }

    // vram_rows: positions of the global passes kept in VRAM (0 = all).
    static size_t kv_bytes(int max_seq_val, KvMode mode, int vram_rows = 0) {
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
        return total;
    }
    static size_t estimate_kv_and_scratch_bytes(int max_seq_val, KvMode mode, int vram_rows = 0) {
        return kv_bytes(max_seq_val, mode, vram_rows) + (16ULL << 20);   // scratch and alignment slack
    }

    static constexpr uint64_t SLOT_HEADROOM = 2048ULL << 20;
    uint64_t session_budget() const {
        return estimate_kv_and_scratch_bytes(max_seq, kv_mode, std::max(0, kv_vram_rows)) +
               chunk_scratch_bytes(std::min(prefill_chunk, MAX_CHUNK)) + extra_reserve;
    }
    // The first session loads the drafter's weights, the others only read them.
    uint64_t shared_budget() const { return extra_reserve ? DraftWeights::vram_bytes() : 0; }
    uint64_t attached_budget() const { return session_budget() - shared_budget(); }

    static int vision_floor(int limit) { return POLARIS ? std::min(64, limit) : 64; }

    static int min_vision_chunk(int limit) {
        if constexpr (POLARIS) {
            for (int t = 16; t < 64; ++t)
                if (VisionEncoder::max_tokens(chunk_scratch_bytes(t)) >= vision_floor(limit)) return t;
        }
        return 64;
    }

    void fit_prefill_chunk(uint64_t budget, bool quiet, int floor = 16) {
        floor = std::max(floor, min_chunk);
        const int asked = prefill_chunk;
        // Small chunks may no longer have space to reuse for verification.
        const size_t requested = extra_reserve;
        for (;;) {
            if (requested) extra_reserve = std::max(requested, draft_reserve(prefill_chunk));
            if (prefill_chunk <= floor || session_budget() <= budget) break;
            // Larger chunks can fit again once verification reuses scratch.
            // Scan down on Polaris to preserve as much picture space as possible.
            prefill_chunk = POLARIS ? prefill_chunk - 1 : std::max(floor, prefill_chunk / 2);
        }
        if (prefill_chunk != asked && !quiet)
            printf("[engine] Prefill chunk %d -> %d tokens to keep the weights in VRAM\n", asked, prefill_chunk);
    }

    // The embedding table stays in host RAM. Round its ~121 MiB down.
    static constexpr uint64_t resident_weights(uint64_t file_bytes) {
        return file_bytes - std::min<uint64_t>(file_bytes, 120ULL << 20);
    }

    void reserve_slots(uint64_t file_bytes, int slots, bool quiet) {
        const uint64_t shared = shared_budget();
        const uint64_t model = (POLARIS ? resident_weights(file_bytes) : file_bytes) + shared;
        // On gfx803 warmed HIP modules and graphs take ~275-320 MiB outside our
        // allocation cap. Each session budget already includes 16 MiB of slack.
        constexpr uint64_t leave = SLOT_HEADROOM + (POLARIS ? 288ULL << 20 : 0);
        const uint64_t free = gpu.info.free_vram;
        const uint64_t cap = std::min(gpu.vram_cap_bytes, free > leave ? free - leave : uint64_t(0));
        const uint64_t share = cap > model ? (cap - model) / slots : 0;
        kv_vram_rows = 0;
        // Multiple sessions require resident weights, so try every usable
        // width before rejecting them. Verification needs all SMALL_T rows.
        if constexpr (POLARIS) fit_prefill_chunk(share + shared, quiet, extra_reserve ? SMALL_T : 1);
        const uint64_t per = attached_budget();
        if (per > share)
            throw std::runtime_error("insufficient VRAM: " + std::to_string(slots) + " slots share " +
                std::to_string((model + 1048575) >> 20) + " MiB of weights" +
                (shared ? " (" + std::to_string(shared >> 20) + " MiB for the drafter)" : "") + " and need " +
                std::to_string((per + 1048575) >> 20) + " MiB each at prefill chunk " + std::to_string(prefill_chunk) +
                ", with " + std::to_string(cap >> 20) + " MiB in total after headroom. Reduce --ctx or --slots.");
        gpu.vram_cap_bytes = cap - (slots - 1) * per;
    }

    void init(const std::string& weights_path, int ctx_len = 16384, KvMode mode = KV_Q8,
              uint64_t vram_cap_mib = 0, int dev_idx = 0, bool quiet = false, int slots = 1) {
        prefill_chunk = std::min(prefill_chunk, MAX_CHUNK);
        max_seq = ctx_len;
        kv_mode = mode;
        if (kv_vram_rows >= max_seq) kv_vram_rows = 0;
        if (kv_vram_rows > 0 && (pass_kv_mode(mode, false) == KV_FP16 || prefill_chunk < 2))
            throw std::runtime_error("KV offload needs an 8-bit or 4-bit cache and a prefill chunk above 1");

        gpu.init(dev_idx, vram_cap_mib);
        if (slots > 1) reserve_slots(std::filesystem::file_size(weights_path), slots, quiet);
        if (!quiet) {
            printf("[gpu] %s (%s, %d %s, %.0f MiB total, %.0f MiB free, ~%.0f GB/s, cap=%.0f MiB)\n",
                   gpu.info.name.c_str(), gpu.info.arch().c_str(), gpu.info.sm_count, POLARIS ? "CUs" : "SMs",
                   gpu.info.total_vram / 1048576.0, gpu.info.free_vram / 1048576.0,
                   gpu.info.est_bw_gbs, gpu.vram_cap_bytes / 1048576.0);
        }

        gpu.load_module(g_n2_native, g_n2_native_len, g_n2_ptx, g_n2_ptx_len);
        bind_session_kernels();
        load_weights(weights_path, quiet);
        if (slots > 1 && W.offloaded_moe_layers)
            throw std::runtime_error("multiple slots require resident weights");
        allocate_session(quiet);
    }

    void bind_session_kernels() {
        // Build 48-pass schedule
        int idx = 0;
        for (int l = 0; l < 6; ++l) { pass_layer[idx] = l; pass_loop_idx[idx] = 0; idx++; }
        for (int lp = 0; lp < 3; ++lp) {
            for (int l = 6; l < 18; ++l) { pass_layer[idx] = l; pass_loop_idx[idx] = lp; idx++; }
        }
        for (int l = 18; l < 24; ++l) { pass_layer[idx] = l; pass_loop_idx[idx] = 0; idx++; }

        bind_int8_kernels();
        for (int i = 0; i < 4; ++i) {
            fn_block_attn_res[i] = gpu.get_fn(("n2_block_attn_res_s" + std::to_string(i + 2)).c_str());
            fn_res_rmsnorm[i]    = gpu.get_fn(("n2_res_rmsnorm_r51_s" + std::to_string(i + 2)).c_str());
            fn_res_rmsnorm_i8[i] = gpu.get_fn(("n2_res_rmsnorm_r51_i8_s" + std::to_string(i + 2)).c_str());
        }
        fn_msg_gate_down      = gpu.get_fn("n2_msg_gate_down");
        fn_msg_gate_apply[0]  = gpu.get_fn("n2_msg_gate_apply_t1");
        fn_msg_gate_apply[1]  = gpu.get_fn("n2_msg_gate_apply_t4");
        fn_msg_gate_apply[2]  = gpu.get_fn("n2_msg_gate_apply_t8");
        fn_msg_gate_down_batch  = gpu.get_fn("n2_msg_gate_down_batch");
        fn_msg_gate_apply_batch = gpu.get_fn("n2_msg_gate_apply_batch");
        fn_router_logits_batch  = gpu.get_fn("n2_router_logits_batch");
        fn_msg_gate_apply_rmsnorm[0] = gpu.get_fn("n2_msg_gate_apply_rmsnorm_t1");
        fn_msg_gate_apply_rmsnorm[1] = gpu.get_fn("n2_msg_gate_apply_rmsnorm_t1_i8");
        for (int i = 0; i < 4; ++i) fn_msg_gate_prep[i] = gpu.get_fn(("n2_msg_gate_prep_down_s" + std::to_string(i + 2)).c_str());
        fn_rmsnorm_r51_2304   = gpu.get_fn("n2_rmsnorm_r51_2304");
        fn_rmsnorm_r51_2304_i8 = gpu.get_fn("n2_rmsnorm_r51_2304_i8");
        for (int i = 0; i < 2; ++i) {
            fn_eora_b[i]        = gpu.get_fn(i ? "n2_eora_b_t4" : "n2_eora_b_t1");
            fn_router_logits[i] = gpu.get_fn(i ? "n2_router_logits_t4" : "n2_router_logits_t1");
            for (int t = 1; t <= SMALL_T; ++t)      // Pascal shares the 8-token kernel at 7
                fn_qkv[i][t] = gpu.get_fn(((i ? "n2_attn_qkv_nf5_t" : "n2_attn_qkv_nf4_t") + std::to_string(t > n2_launch::QSplitMax ? SMALL_T : t)).c_str());
        }
        for (int t = 1; t <= OPROJ_T; ++t) fn_oproj[t] = gpu.get_fn(("n2_oproj_t" + std::to_string(t)).c_str());
        fn_kv_qkv_prep_1tok   = gpu.get_fn("n2_kv_qkv_prep_1tok");
        if constexpr (POLARIS) fn_gqa_direct = gpu.get_fn("n2_gqa_q8_direct");
        // The single-token specialization requires Q8 for every pass.
        // Mixed sessions also launch Q4, so keep both generic entry points.
        const bool q8_only = !POLARIS && !BLACKWELL && kv_mode == KV_Q8;
        const bool q4_only = BLACKWELL && kv_mode == KV_Q4;
        fn_gqa_splitk1        = gpu.get_fn(q8_only ? "n2_gqa_splitk_q8" : q4_only ? "n2_gqa_splitk_q4" : "n2_gqa_splitk_stage1");
        fn_gqa_reduce         = gpu.get_fn("n2_gqa_reduce");
        fn_gqa_reduce_h8q3    = gpu.get_fn("n2_gqa_reduce_h8q3");
        if constexpr (BLACKWELL) fn_gqa_reduce_h8q3_prompt = gpu.get_fn("n2_gqa_reduce_h8q3_prompt");
#ifdef N2_USE_PASCAL_REDUCER256
        fn_gqa_reduce_h8q3_256 = gpu.info.cc_major == 6 && gpu.info.cc_minor == 1
            ? gpu.get_fn("n2_gqa_reduce_h8q3_256") : nullptr;
#endif
        fn_o_h8q3             = gpu.get_fn("n2_o_h8q3");
        if constexpr (FUSE_PROJECTIONS) fn_eora_b_rotate = gpu.get_fn("n2_eora_b_rotate");
        fn_oproj_sconv_resid  = gpu.get_fn("n2_oproj_sconv_resid_1tok");
        fn_router_fused_t1    = gpu.get_fn("n2_router_fused_t1");
        fn_router_select      = gpu.get_fn("n2_router_select_top8");
        for (int i = 0; FUSE_PROJECTIONS && i < 5; ++i) {
            fn_norm_router[i] = gpu.get_fn(("n2_norm_router_s" + std::to_string(i + 1)).c_str());
            fn_norm_eora[i]   = gpu.get_fn(("n2_norm_eora_s" + std::to_string(i + 1)).c_str());
        }
        fn_moe_gu             = gpu.get_fn("n2_moe_gu_trellis");
        fn_moe_gu_swiglu      = gpu.get_fn("n2_moe_gu_swiglu_1tok");
        fn_swiglu_r51_dn      = gpu.get_fn("n2_swiglu_r51_dn");
        fn_moe_dn             = gpu.get_fn("n2_moe_dn_trellis");
        fn_moe_dn_reduce_1tok = gpu.get_fn("n2_moe_dn_reduce_1tok");
        fn_moe_reduce         = gpu.get_fn("n2_moe_reduce_sconv_resid_1tok");
        for (int i = 0; (1 << i) <= n2_launch::HeadTokens; ++i) {
            const std::string nt = "_t" + std::to_string(1 << i);
            fn_lm_t1[i]       = gpu.get_fn(("n2_lmhead_t1_nf4" + nt).c_str());
            fn_lm_t2[i]       = gpu.get_fn(("n2_lmhead_t2_nf3" + nt).c_str());
            fn_lm_t3[i]       = gpu.get_fn(("n2_lmhead_t3_trellis" + nt).c_str());
            fn_lm_t0[i]       = gpu.get_fn(("n2_lmhead_t0_ctrl" + nt).c_str());
        }
        fn_argmax1            = gpu.get_fn("n2_argmax_stage1");
        fn_argmax2            = gpu.get_fn("n2_argmax_stage2");
        fn_inc_pos            = gpu.get_fn("n2_inc_pos");
        fn_sample_rep_init    = gpu.get_fn("n2_sample_rep_init");
        fn_sample_find_max    = gpu.get_fn("n2_sample_find_max");
        fn_sample_compact     = gpu.get_fn("n2_sample_compact");
        fn_sample_select      = gpu.get_fn("n2_sample_select");
        fn_kv_prep_chunk      = gpu.get_fn("n2_kv_qkv_prep_chunk");
        fn_kv_prep_prompt     = gpu.get_fn("n2_kv_qkv_prep_prompt");
        fn_kv_commit_chunk    = gpu.get_fn("n2_kv_commit_chunk");
        fn_spec_commit_kv     = gpu.get_fn("n2_spec_commit_kv_all48");
        fn_spec_commit_sconv  = gpu.get_fn("n2_spec_commit_sconv_all48");
        fn_sconv_state_commit = gpu.get_fn("n2_sconv_state_commit");
        fn_sconv_resid_chunk  = gpu.get_fn("n2_sconv_resid_chunk_inplace");
        fn_moe_wsum_chunk     = gpu.get_fn("n2_moe_wsum_chunk");
        fn_gqa_chunk1         = gpu.get_fn("n2_gqa_chunk_stage1");
        fn_eora_b_batch       = gpu.get_fn("n2_eora_b_batch");
        fn_attn_q_batch       = gpu.get_fn("n2_attn_q_batch");
        if constexpr (POLARIS || BLACKWELL) {
            fn_attn_q_batch_wide = gpu.get_fn("n2_attn_q_batch_wide");
            fn_attn_kv_batch_wide[0] = gpu.get_fn("n2_attn_kv_batch_nf4_wide");
            if constexpr (POLARIS) fn_attn_kv_batch_wide[1] = gpu.get_fn("n2_attn_kv_batch_nf5_wide");
        }
        fn_attn_kv_batch_nf4  = gpu.get_fn("n2_attn_kv_batch_nf4");
        fn_attn_kv_batch_nf5  = gpu.get_fn("n2_attn_kv_batch_nf5");
        if constexpr (BLACKWELL) {
            fn_expand_kv_nf5 = gpu.get_fn("n2_expand_kv_nf5");
            fn_attn_kv_expanded = gpu.get_fn("n2_attn_kv_batch_nf5_expanded");
            fn_attn_kv_expanded_wide = gpu.get_fn("n2_attn_kv_batch_nf5_expanded_wide");
        }
        fn_oproj_batch        = gpu.get_fn("n2_oproj_batch");
        if constexpr (POLARIS || BLACKWELL) fn_oproj_batch_wide = gpu.get_fn("n2_oproj_batch_wide");
        fn_gqa_batch1         = gpu.get_fn("n2_gqa_batch_stage1");
        fn_gqa_batch1_q4      = gpu.get_fn("n2_gqa_batch_stage1_q4");
        fn_gqa_batch1_window  = gpu.get_fn("n2_gqa_batch_stage1_window");
        if constexpr (BLACKWELL) fn_gqa_verify_q8 = gpu.get_fn("n2_gqa_verify_q8");
        fn_moe_group          = gpu.get_fn("n2_moe_group");
        if constexpr (POLARIS) fn_moe_pack = gpu.get_fn("n2_moe_pack");
        fn_moe_gu_large       = gpu.get_fn("n2_moe_gu_large");
        fn_moe_dn_large       = gpu.get_fn("n2_moe_dn_large");
        fn_moe_gu_grouped     = gpu.get_fn("n2_moe_gu_grouped");
        fn_moe_dn_grouped     = gpu.get_fn("n2_moe_dn_grouped");
        if constexpr (BLACKWELL) {
            fn_moe_gu_short = gpu.get_fn("n2_moe_gu_short");
            fn_moe_dn_short = gpu.get_fn("n2_moe_dn_short");
        }
        fn_moe_gu_small       = gpu.get_fn("n2_moe_gu_small");
        fn_moe_dn_small       = gpu.get_fn("n2_moe_dn_small");
        fn_gqa_batch1_g8      = gpu.get_fn("n2_gqa_batch_stage1_g8");
        fn_gqa_batch1_g4      = gpu.get_fn("n2_gqa_batch_stage1_g4");
        fn_gqa_batch1_g2      = gpu.get_fn("n2_gqa_batch_stage1_g2");
        fn_gqa_splitk1_tail   = gpu.get_fn(q8_only ? "n2_gqa_splitk_q8_tail" : q4_only ? "n2_gqa_splitk_q4_tail" : "n2_gqa_splitk_stage1_tail");
        fn_copy_f32           = gpu.get_fn("n2_copy_f32");
    }

    // Refuse what the INT8 kernels were not made for. Running FP32 instead would answer a comparison wrongly.
    void bind_int8_kernels() {
        if (int8_bound && int8_count() != int8_passes)
            throw std::logic_error("cannot change INT8 passes after binding session kernels");
        if (int8_passes < 0 || int8_passes > NUM_PASSES) throw std::runtime_error("INT8 attention passes must be 0-48");
        if (int8_passes && !INT8_PROJECTIONS) throw std::runtime_error("INT8 attention projections need the Pascal or Polaris build");
        if (int8_passes && !POLARIS && (gpu.info.cc_major != 6 || gpu.info.cc_minor != 1))
            throw std::runtime_error("INT8 attention projections need an sm_61 GPU, this one is " + gpu.info.arch());
        if constexpr (INT8_PROJECTIONS) if (int8_passes) {
            for (int nf5 = 0; nf5 < 2; ++nf5) {
                const std::string nf = nf5 ? "nf5" : "nf4";
                for (int t = 1; t <= SMALL_T; ++t)      // Pascal pads seven tokens to eight
                    fn_i8.qkv[nf5][t] = gpu.get_fn(("n2_i8_attn_qkv_" + nf + "_t" + std::to_string(!POLARIS && t == 7 ? 8 : t)).c_str());
                fn_i8.kv_batch[nf5] = gpu.get_fn(("n2_i8_attn_kv_batch_" + nf).c_str());
            }
            for (int t = 1; t <= I8_OPROJ_T; ++t) fn_i8.oproj[t] = gpu.get_fn(("n2_i8_oproj_t" + std::to_string(t)).c_str());
            fn_i8.oproj_resid = gpu.get_fn("n2_i8_oproj_sconv_resid_1tok");
            fn_i8.q_batch     = gpu.get_fn("n2_i8_attn_q_batch");
            fn_i8.o_batch     = gpu.get_fn("n2_i8_oproj_batch");
            fn_i8.quant       = gpu.get_fn("n2_dense_quant");
        }
        int8_from = NUM_PASSES - int8_passes;
        int8_bound = true;
    }

    void fit_session(uint64_t weight_bytes, bool quiet) {
        const uint64_t room = gpu.vram_cap_bytes > weight_bytes ? gpu.vram_cap_bytes - weight_bytes : 0;
        if (kv_vram_rows < 0) {
            kv_vram_rows = 0;
            // Give up the extra prompt width before streaming any long-range K/V.
            if (POLARIS && gpu.vram_cap_bytes && prefill_chunk > 512)
                fit_prefill_chunk(room, quiet, 512);
            const KvMode gm = pass_kv_mode(kv_mode, false);
            const uint64_t need = weight_bytes + session_budget();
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
        if (gpu.vram_cap_bytes && prefill_chunk > 1) fit_prefill_chunk(room, quiet);
    }

    void load_weights(const std::string& weights_path, bool quiet) {
        std::error_code ec;
        const uint64_t file_bytes = std::filesystem::file_size(weights_path, ec);
        fit_session(ec ? 0 : resident_weights(file_bytes), quiet);
        W.load(weights_path, gpu, session_budget(), quiet);
    }

    void allocate_session(bool quiet) {
        // Allocate KV cache & short-conv states for all 48 passes
        uint64_t before_kv = gpu.vram_allocated;
        // Match PrefixCache::state order, including the global passes' convs.
        // With separate allocations, hundreds of copies to pageable RAM can
        // each wait behind another stream's decode graph.
        if (BLACKWELL || POLARIS) {
            checkpoint_size = kv_bytes(0, kv_mode);    // no global rows
            checkpoint_state = gpu.alloc(checkpoint_size, "convolutions and sliding rings");
        }
        size_t used = 0;
        auto state = [&](size_t bytes, const char* name) {
            if (!checkpoint_state) return gpu.alloc(bytes, name);
            if (used + bytes > checkpoint_size) throw std::logic_error("checkpoint arena overflow");
            const CUdeviceptr result = checkpoint_state + used;
            used += bytes;
            return result;
        };
        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = pass_layer[p];
            auto& st = passes[p];
            st.is_sliding = W.layers[l].is_sliding;
            st.cap = st.is_sliding ? SLIDING_WINDOW : kv_vram_rows ? kv_vram_rows : max_seq;
            st.mode = pass_kv_mode(kv_mode, st.is_sliding);
            size_t kv_sz = (st.mode == KV_FP16) ? ((size_t)st.cap * 8 * 128 * 2)
                         : (st.mode == KV_Q8)   ? ((size_t)st.cap * 8 * 128)
                                                : ((size_t)st.cap * 8 * 64);
            st.k_sconv   = state(1024 * 3 * sizeof(float), "k_sconv");
            st.v_sconv   = state(1024 * 3 * sizeof(float), "v_sconv");
            st.o_sconv   = state(2304 * 3 * sizeof(float), "o_sconv");
            st.mlp_sconv = state(2304 * 3 * sizeof(float), "mlp_sconv");
            auto kv_alloc = [&](size_t bytes, const char* name) {
                return st.is_sliding ? state(bytes, name) : gpu.alloc(bytes, name);
            };
            st.k_cache = kv_alloc(kv_sz, "kv_k");
            st.v_cache = kv_alloc(kv_sz, "kv_v");
            if (st.mode != KV_FP16) {
                size_t sc_sz = (size_t)st.cap * 8 * 4;
                st.k_sc = kv_alloc(sc_sz, "kv_ksc");
                st.v_sc = kv_alloc(sc_sz, "kv_vsc");
            }
        }
        if (used != checkpoint_size) throw std::logic_error("unexpected checkpoint size");
        CUdeviceptr chunk_base = 0;
        size_t staging = 0;
        if (kv_vram_rows) {
            const KvMode m = pass_kv_mode(kv_mode, false);
            staging = KvTail::staging_bytes(max_seq, kv_vram_rows, m == KV_Q8 ? 1024 : 512, 32);
            chunk_bytes_total = chunk_scratch_bytes(prefill_chunk);
            chunk_base = gpu.alloc(chunk_bytes_total + staging, "chunk and kv_tail");
            tail.init(gpu, max_seq, kv_vram_rows, m == KV_Q8 ? 1024 : 512, 32, chunk_base + chunk_bytes_total);
        }
        kv_bytes_total = gpu.vram_allocated - before_kv - chunk_bytes_total;

        // Allocate static scratch buffers (~3 MiB total!)
        uint64_t before_scr = gpu.vram_allocated;
        d_hidden      = gpu.alloc(HIDDEN * sizeof(float), "hidden");
        d_resid       = gpu.alloc(HIDDEN * sizeof(float), "resid");
        d_stack       = gpu.alloc(STACK_SLOTS * HIDDEN * sizeof(float), "stack");
        d_prelude_h   = gpu.alloc(HIDDEN * sizeof(float), "prelude_h");
        d_prelude_s0  = gpu.alloc(HIDDEN * sizeof(float), "prelude_s0");
        d_bank        = gpu.alloc((POLARIS ? 48 : 2) * HIDDEN * sizeof(float), "bank");
        if constexpr (!POLARIS) d_msgs = gpu.alloc(4 * HIDDEN * sizeof(float), "msgs");
        d_attn_mix    = gpu.alloc(3 * HIDDEN * sizeof(float), "attn_mix");
        d_gated       = gpu.alloc(3 * HIDDEN * sizeof(float), "gated");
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
        d_rel_bias    = gpu.alloc(24 * 16 * sizeof(float), "rel_states");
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
        // The two packed inputs occupy disjoint slices of the three-stream rotation scratch.
        constexpr int decode_words = 4 * n2_launch::DecodeXQ;
        static_assert((4 + 8 * 2) * decode_words <= 3 * HIDDEN);
        d_moe_dn_rot = POLARIS ? d_x_rot + 4 * decode_words * sizeof(float) : gpu.alloc(DN_ROT * sizeof(float), "moe_dn_rot");
        d_moe_dn      = gpu.alloc(8 * 2304 * sizeof(float), "moe_dn");
        head_out      = alloc_head_out(1);
        d_pos         = gpu.alloc(sizeof(int32_t), "pos");
        sync_cnt_bytes = (size_t)std::max(256, prefill_chunk) * sizeof(uint32_t);
        d_sync_cnt    = gpu.alloc(sync_cnt_bytes, "sync_cnt");
        d_sample_cand_val = gpu.alloc(4096 * sizeof(float), "samp_cval");
        d_sample_cand_id  = gpu.alloc(4096 * sizeof(uint32_t), "samp_cid");
        d_sample_blk_max  = gpu.alloc(128 * sizeof(float), "samp_bmax");
        d_sample_meta     = gpu.alloc(64, "samp_meta");
        scratch_bytes_total = gpu.vram_allocated - before_scr;

        chunk_cap = (prefill_chunk > 1) ? prefill_chunk : 0;
        if (chunk_cap > 1) {
            if (!chunk_base) chunk_base = gpu.alloc(chunk_bytes_total = chunk_scratch_bytes(prefill_chunk), "chunk");
            C.layout(chunk_base, prefill_chunk, attn_tokens(prefill_chunk));
            // The drafter reads the taps of a wide chunk while it works in the memory from C.shared on.
            for (int t = std::min({ max_chunk, MAX_CHUNK, kv_vram_rows }) & ~15; staging && t > chunk_cap; t -= 16)
                if (chunk_scratch_bytes(t) <= chunk_bytes_total + staging && (uint64_t)4 * t * HIDDEN * sizeof(float) <= C.shared - chunk_base) {
                    wide.layout(chunk_base, t, attn_tokens(t));
                    break;
                }
        }

        void* h_tmp = nullptr;
        embed_slots = std::max({ embed_slots, chunk_cap, wide.cap });
        d_embed_ring = gpu.alloc_mapped_host((size_t)embed_slots * HIDDEN * sizeof(float) + 576, &h_tmp, "pinned_io");
        gpu.cu.check(gpu.cu.cuEventCreate(&embed_read, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING), "embed event");
        h_embed_ring = reinterpret_cast<float*>(h_tmp);
        uint8_t* h_tail = reinterpret_cast<uint8_t*>(h_tmp) + (size_t)embed_slots * HIDDEN * sizeof(float);
        h_argmax_id  = reinterpret_cast<uint32_t*>(h_tail);
        h_argmax_val = reinterpret_cast<float*>(h_tail + 64);
        h_sample_out = reinterpret_cast<uint32_t*>(h_tail + 128);
        h_sample_recent = reinterpret_cast<uint32_t*>(h_tail + 256);
        d_sample_recent = d_embed_ring + (uint64_t)embed_slots * HIDDEN * sizeof(float) + 256;

        reset_cache();
        if (!quiet) {
            const char* kvl = kv_mode == KV_FP16 ? "FP16" : kv_mode == KV_Q8 ? "Q8_0" : kv_mode == KV_Q4 ? "Q4_0" : "Q8 sliding + Q4 global";
            printf("[engine] Ready! VRAM allocated=%.1f MiB (weights=%.1f, KV[%s@%d]=%.1f, scratch=%.1f, prefill chunk %d=%.1f)\n",
                   gpu.vram_allocated / 1048576.0,
                   W.gpu_weight_bytes / 1048576.0, kvl, max_seq,
                   kv_bytes_total / 1048576.0, scratch_bytes_total / 1048576.0,
                   prefill_chunk, chunk_bytes_total / 1048576.0);
            if (wide.cap) printf("[engine] Prefill chunks of %d tokens while the text is in VRAM\n", wide.cap);
        }
    }

    // The owner stays alive until every attached session has drained. Model
    // metadata is copied, the immutable embedding table and GPU weights are shared.
    void attach_session(const GpuContext& owner, const Neutrino2Weights& model, int ctx, KvMode mode,
                        int chunk, uint64_t budget) {
        if (model.offloaded_moe_layers) throw std::runtime_error("multiple slots need resident weights");
        gpu.attach(owner, budget);
        W = model;
        max_seq = ctx;
        kv_mode = mode;
        prefill_chunk = max_chunk = chunk;
        kv_vram_rows = 0;
        bind_session_kernels();
        allocate_session(true);
    }

    ~Neutrino2Engine() {
        // This also covers a partially initialized session or an interrupted forward.
        if (gpu.stream) gpu.cu.cuStreamSynchronize(gpu.stream);
        for (CUevent e : { pace[0], pace[1], embed_read }) if (e) gpu.cu.cuEventDestroy_v2(e);
    }

    void reset_cache() {
        tail.sync();            // a request that failed may have left copies running
        seek(0);
        if (d_sync_cnt) gpu.cu.check(gpu.cu.cuMemsetD8Async(d_sync_cnt, 0, sync_cnt_bytes, gpu.stream), "zero sync_cnt");
        for (int p = 0; p < NUM_PASSES; ++p) {
            if (checkpoint_state) {
                // Packed consecutively at the start of each pass. Leave K/V
                // alone, including rows deliberately poisoned by the tests.
                constexpr size_t bytes = (2 * 1024 + 2 * 2304) * 3 * sizeof(float);
                gpu.cu.check(gpu.cu.cuMemsetD8Async(passes[p].k_sconv, 0, bytes, gpu.stream), "zero pass convolutions");
                continue;
            }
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
        add_drafter([&] { draft.load(gpu, path, chunk_cap, C.shared); });
    }
    // Call after attach_session() to use the drafter of the session that owns the context.
    void attach_drafter(const DraftWeights& owner) {
        add_drafter([&] { draft.attach(gpu, owner, chunk_cap, C.shared); });
    }

    template <class Load> void add_drafter(Load load) {
        if (chunk_cap < SMALL_T) throw std::runtime_error("the drafter needs --prefill-chunk 8 or more");
        const uint64_t before = gpu.vram_allocated;
        load();
        // Checking drafts takes 17 MiB: usually the end of the chunk buffers, which small chunks leave alone.
        const bool fits = chunk_bytes_total - C.small_end >= spec_bytes();
        CUdeviceptr at = fits ? C.start + ((C.small_end + 255) & ~(size_t)255) : gpu.alloc(spec_bytes(), "spec");
        const CUdeviceptr end = fits ? C.start + chunk_bytes_total : at + spec_bytes();
        const size_t n = (size_t)NUM_PASSES * SMALL_T, F = sizeof(float), T = SMALL_T;
        auto put = [&](CUdeviceptr& p, size_t bytes) { p = at; at += (bytes + 255) & ~(size_t)255; };
        put(spec_buf.k_stage, n * 2048); put(spec_buf.v_stage, n * 2048); put(spec_buf.k_sc, n * 32); put(spec_buf.v_sc, n * 32);
        put(spec_buf.k_raw, n * 1024 * F); put(spec_buf.v_raw, n * 1024 * F); put(spec_buf.o_out, n * HIDDEN * F); put(spec_buf.moe_sum, n * HIDDEN * F);
        HeadOut& h = spec_buf.head;
        put(h.logits, T * VOCAB * F); put(h.blk_vals, T * 256 * F); put(h.blk_ids, T * 256 * F); put(h.id, T * F); put(h.val, T * F);
        if (at > end) throw std::logic_error("the buffers for checking drafts do not fit");
        std::vector<SpecCommitDesc> hd(NUM_PASSES);
        for (int p = 0; p < NUM_PASSES; ++p) {
            const uint64_t o = (uint64_t)p * SMALL_T;
            const auto& kv = passes[p];
            hd[p] = {
                spec_buf.k_stage + o * 2048, spec_buf.v_stage + o * 2048,
                spec_buf.k_sc + o * 32, spec_buf.v_sc + o * 32,
                kv.k_cache, kv.v_cache, kv.k_sc, kv.v_sc,
                spec_buf.k_raw + o * 1024 * F, spec_buf.v_raw + o * 1024 * F,
                spec_buf.o_out + o * HIDDEN * F, spec_buf.moe_sum + o * HIDDEN * F,
                kv.k_sconv, kv.v_sconv, kv.o_sconv, kv.mlp_sconv,
                kv.is_sliding ? 1 : 0, kv.cap, (int)kv.mode, 0
            };
        }
        spec_buf.descs = gpu.alloc(NUM_PASSES * sizeof(SpecCommitDesc), "s_descs");
        gpu.cu.check(gpu.cu.cuMemcpyHtoD_v2(spec_buf.descs, hd.data(), NUM_PASSES * sizeof(SpecCommitDesc)), "spec descs HtoD");
        gpu.cu.check(gpu.cu.cuStreamSynchronize(nullptr), "spec descs");      // like the weights: this session's stream does not wait for the copy
        draft_on = true;
        reset_cache();
        printf("[engine] Drafter ready: %.1f MiB, VRAM allocated=%.1f MiB\n", (gpu.vram_allocated - before) / 1048576.0, gpu.vram_allocated / 1048576.0);
    }

    // Load the picture encoder. Call after init(). It needs no VRAM of its own.
    void load_vision(const std::string& path, int max_tokens) {
        const int fit = chunk_cap ? VisionEncoder::max_tokens(chunk_bytes_total) : 0;
        if (fit < vision_floor(max_tokens))
            throw std::runtime_error("pictures need --prefill-chunk " + std::to_string(min_vision_chunk(max_tokens)) + " or more");
        vision = std::make_unique<VisionEncoder>(gpu, path);
        picture_tokens = std::min(max_tokens, fit);
        printf("[engine] Picture encoder ready: up to %d tokens per picture\n", picture_tokens);
    }

    // Works in the chunk buffers, so the chunk before has to be done, not only to have read its embeddings.
    void encode_picture(image::Picture& p, int layers = VisionEncoder::LAYERS) {
        gpu.cu.check(gpu.cu.cuStreamSynchronize(gpu.stream), "picture sync");
        vision->encode(p, C.start, chunk_bytes_total, h_embed_ring, (size_t)embed_slots * HIDDEN * sizeof(float), layers);
    }

    // Encode the pictures these tokens belong to, and drop the embeddings of all others.
    void load_pictures(const uint32_t* toks, int T) {
        if (std::none_of(toks, toks + T, [](uint32_t t) { return t >= image::FIRST_ID; })) return;
        if (!vision || !album) throw std::logic_error("a picture's token without pictures");
        for (image::Picture& p : album->pictures) {
            if (std::none_of(toks, toks + T, [&](uint32_t t) { return p.has(t); })) std::vector<float>().swap(p.embeddings);
            else if (p.embeddings.empty()) encode_picture(p);
        }
    }

    // Initialize device rows for warm-up, or poison them between parity runs.
    void fill_kv(unsigned char value) {
        for (auto& kv : passes) {
            const size_t row = kv.mode == KV_FP16 ? 2048 : kv.mode == KV_Q8 ? 1024 : 512;
            for (CUdeviceptr d : { kv.k_cache, kv.v_cache }) gpu.cu.check(gpu.cu.cuMemsetD8Async(d, value, (size_t)kv.cap * row, gpu.stream), "fill K/V");
            for (CUdeviceptr d : { kv.k_sc, kv.v_sc }) if (d) gpu.cu.check(gpu.cu.cuMemsetD8Async(d, value, (size_t)kv.cap * 32, gpu.stream), "fill K/V scales");
        }
    }

    // Run every kind of forward pass once, so that whatever the driver sets up on first use exists before the first request, then
    // refuse further allocations: memory use, VRAM and pinned RAM alike, is final from here on. Call after load_drafter().
    void warm_up(bool plain_decode = false) {
        reset_cache();
        fill_kv(0);       // the passes below run at positions no prompt has filled yet
        int prompt = std::min(chunk_cap, max_seq);
        if constexpr (POLARIS) {
            // Warm both projection sizes when available. The 9-token pass below covers the smaller tile.
            constexpr int first = n2_launch::WideStart;
            prompt = std::max(prompt, std::min({ wide.cap, max_seq, first }));
            if (prompt > first && !wide_polaris(prompt)) prompt = first;
        }
        const std::vector<uint32_t> toks((size_t)std::max(prompt, SMALL_T), 1000);
        if (vision) {
            image::Picture p;
            p.width = p.height = 1; p.rgb.assign(3, 0);
            encode_picture(p, 1);
        }
        if (!draft_on || plain_decode) {
            // Capture both resident decode shapes before the allocator is sealed.
            if (use_cuda_graphs && gpu.cu.has_graphs && direct_q8() &&
                n2_launch::GqaDirectKeys < (tail.on() ? tail.vram_rows : max_seq)) {
                seek(n2_launch::GqaDirectKeys);
                forward_1tok(1000, true);
                seek(0);
            }
            for (bool head : { true, false }) forward_1tok(1000, head);
        }
        seek(0);
        if (prompt > 1) forward_chunk(toks.data(), prompt, true);
        for (int pass = 0; pass < (tail.on() ? 2 : 1); ++pass) {
            seek(pass ? std::max(0, tail.vram_rows - 4) : 0);   // the second start crosses into RAM
            for (int n : { 8, 9, 4, 2, 1 }) {
                if (n > chunk_cap || n > max_seq) continue;
                if (pos + n > max_seq) seek(max_seq - n);
                forward_chunk(toks.data(), n, true);
            }
            if (draft_on && pos + SMALL_T <= max_seq) {
                std::vector<uint32_t> out;
                // 2000 is not in the text yet: nothing to copy, so the drafter runs.
                speculate(2000, SMALL_T - 1, 0.0f, [&](int) { return read_head(nullptr); }, out);
            }
        }
        // Verify every number of drafted tokens once. A graph needs all K/V rows in VRAM, so start each width from
        // row zero, even if the preceding pass ran beyond the resident rows. Multi-token FP16 verification,
        // --no-graph and widths that do not fit into those rows launch the same kernels directly.
        if (draft_on) for (int n = use_single_token(0) ? 1 : 2; n <= std::min(SMALL_T, max_seq); ++n) {
            seek(0);
            verify(toks.data(), n, [&](int) { return read_head(nullptr); });
        }
        spec_stats = {};
        {
            std::mt19937 wrng(1);
            std::vector<float> wlg(VOCAB);
            sample_head_gpu(0.6f, 0.95f, 64, {}, 1.0f, wrng, wlg);
        }
        reset_cache();
        gpu.sealed = true;
    }

    // On Pascal and Polaris, the one-token body handles a RAM tail until the
    // next row actually belongs in RAM. The boundary itself needs staging.
    bool use_single_token(int at) const {
        return BLACKWELL ? !tail.on() : at < tail.vram_rows;
    }

    void verify(const uint32_t* tokens, int n, const std::function<uint32_t(int)>& pick) {
        // With no proposal, the current token always commits. Keep the
        // drafter's four taps but skip speculative staging and rollback.
        if (n == 1 && use_single_token(pos) && tokens[0] < image::FIRST_ID) {
            forward_1tok(tokens[0], true, nullptr, false, true);
            spec_accepted = 1;
            spec_next = pick(0);
            return;
        }
        struct Reset {
            Neutrino2Engine& e;
            ~Reset() { e.spec_pick = nullptr; e.spec_buf.row = -1; }
        } reset{ *this };
        spec_pick = pick;
        forward_chunk(tokens, n, false);
    }

    // One round: draft up to max_k tokens after cur (copied, if the conversation had the last few tokens before; else by the drafter,
    // which stops when their joint confidence drops below min_conf), check them with the target in one pass, keep the prefix it agrees
    // with. pick(t) returns the target's token after chunk token t (argmax or a sample from its logits) and is called in order until
    // it disagrees. Appends cur's successors to out.
    void speculate(uint32_t cur, int max_k, float min_conf, const std::function<uint32_t(int)>& pick, std::vector<uint32_t>& out,
                   uint32_t stop_tok = ~0u) {
        uint32_t toks[SMALL_T] = { cur }; int T = 1; float conf = 1.0f;
        const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const double t0 = now();
        max_k = std::min({ max_k, SMALL_T - 1, max_seq - pos - 1 });
        auto head = [&](CUdeviceptr xn, CUdeviceptr xr, CUdeviceptr lg) {
            lm_head(xn, xr, 1, { lg }, 0, true);
        };
        for (uint32_t t : copy_draft.suggest(kv_tokens, cur, max_k)) {
            if (t == stop_tok || t >= image::FIRST_ID) break;       // the model does not write pictures
            toks[T++] = t; spec_stats.copied++;
        }
        for (int k = 0; k < max_k && pos > 0 && T == k + 1; ++k) {
            W.embeddings->lookup_normed(toks[k], draft.h_emb, 1e-6f);
            const DraftHead::Out o = draft.step(k, pos - 1, W.head_sg, W.head_Q, W.head_inv_perm, head, use_cuda_graphs && !prof);
            spec_stats.drafted++;
            conf *= o.p;
            if (conf < min_conf || (uint32_t)o.id == stop_tok) break;   // never commit an end token: the caller stops at it
            toks[T++] = (uint32_t)o.id;
        }
        const double t1 = now();
        verify(toks, T, pick);
        for (int t = 1; t < spec_accepted; ++t) out.push_back(toks[t]);
        out.push_back(spec_next);
        spec_stats.rounds++; spec_stats.tokens += spec_accepted; spec_stats.draft_ms += t1 - t0; spec_stats.verify_ms += now() - t1;
    }

    // The last head's result, or while verifying drafts that of the token in question: all its logits, or just return the argmax.
    uint32_t read_head(float* logits_cpu) {
        auto& cu = gpu.cu;
        const bool spec = spec_buf.row >= 0;
        if (logits_cpu) {
            const CUdeviceptr src = spec ? spec_buf.head.logits + (uint64_t)spec_buf.row * VOCAB * sizeof(float) : head_out.logits;
            cu.check(cu.cuMemcpyDtoHAsync_v2(logits_cpu, src, VOCAB * sizeof(float), gpu.stream), "logits DtoH");
        }
        // Also return the current argmax to callers that requested logits.
        if (!spec) {
            cu.check(cu.cuMemcpyDtoHAsync_v2(h_argmax_id, head_out.id, sizeof(uint32_t), gpu.stream), "argmax DtoH");
        }
        if (logits_cpu || !spec || !spec_buf.on_host) gpu.wait(gpu.stream, "head sync");
        spec_buf.on_host = spec;
        return h_argmax_id[spec ? spec_buf.row : 0];
    }

    uint32_t read_logits(float* out) {      // and their argmax
        read_head(out);
        return (uint32_t)(std::max_element(out, out + VOCAB) - out);
    }

    // All logits after token t of the last chunk, by the one-token head that ends every prefill. Needs no memory of its own:
    // it replaces the last head's result, and `rows` is gone when anything else uses the chunk buffers.
    void read_row(const ChunkRows& rows, int t, float* logits_cpu) {
        if (t < 0 || t >= rows.n || pos != last_start + rows.n) throw std::logic_error("read_row: not a token of the last chunk");
        const uint64_t at = (uint64_t)t * HIDDEN * sizeof(float);
        lm_head(rows.x_norm + at, rows.x_rot + at, 1, head_out);
        read_head(logits_cpu);
    }

    // On-GPU top-k/top-p/temperature/rep-penalty sampler for an unconstrained draw.
    // Avoids 800 KB/tok (and up to 6.4 MB/spec-round) PCIe DtoH copies + CPU 200K scans!
    uint32_t sample_head_gpu(float temp, float top_p, int top_k, const std::vector<uint32_t>& recent, float rep_penalty,
                             std::mt19937& rng, std::vector<float>& fallback_logits) {
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const bool spec = spec_buf.row >= 0;
        const uint64_t row = spec ? (uint64_t)spec_buf.row : 0ULL;
        CUdeviceptr d_lg  = (spec ? spec_buf.head.logits : head_out.logits) + row * VOCAB * sizeof(float);
        CUdeviceptr d_aid = (spec ? spec_buf.head.id     : head_out.id)     + row * sizeof(uint32_t);
        CUdeviceptr d_avl = (spec ? spec_buf.head.val    : head_out.val)    + row * sizeof(float);

        int n_rec = 0;
        if (rep_penalty > 1.0f) {
            for (size_t i = 0; i < recent.size() && n_rec < 64; ++i) {
                const uint32_t t = recent[i];
                if (t < (uint32_t)VOCAB && std::find(recent.begin(), recent.begin() + i, t) == recent.begin() + i)
                    h_sample_recent[n_rec++] = t;
            }
        }
        const std::mt19937 before = rng;
        float u = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        int vocab = VOCAB;
        CUdeviceptr d_cnt = d_sample_meta, d_max = d_sample_meta + 4, d_need = d_sample_meta + 8, d_out = d_sample_meta + 16;

        void* a1[] = { &d_lg, &d_sample_recent, &n_rec, &rep_penalty, &vocab, &d_aid, &d_avl, &d_cnt, &d_max, &d_need };
        cu.check(cu.cuLaunchKernel(fn_sample_rep_init, 1, 1, 1, 64, 1, 1, 0, st, a1, nullptr), "sample rep");
        void* a2[] = { &d_lg, &vocab, &d_need, &d_sample_blk_max };
        cu.check(cu.cuLaunchKernel(fn_sample_find_max, 128, 1, 1, 256, 1, 1, 0, st, a2, nullptr), "sample max");
        void* a3[] = { &d_lg, &vocab, &temp, &d_need, &d_max, &d_sample_blk_max, &d_cnt, &d_sample_cand_val, &d_sample_cand_id };
        cu.check(cu.cuLaunchKernel(fn_sample_compact, 128, 1, 1, 256, 1, 1, 0, st, a3, nullptr), "sample compact");
        void* a4[] = { &d_cnt, &d_sample_cand_val, &d_sample_cand_id, &temp, &top_p, &top_k, &u, &d_out };
        cu.check(cu.cuLaunchKernel(fn_sample_select, 1, 1, 1, 256, 1, 1, 0, st, a4, nullptr), "sample select");
        cu.check(cu.cuMemcpyDtoHAsync_v2(h_sample_out, d_out, 8, st), "sample DtoH");
        gpu.wait(st, "sample wait");
        if (h_sample_out[1] == 0u) return h_sample_out[0];
        // No candidate or >4096 above max - 17.5*temp. The CPU draws the same random number, or none for a row without a finite score.
        // rep_penalty was already applied in d_lg!
        rng = before;
        read_head(fallback_logits.data());
        return sampler::sample(fallback_logits, temp, top_p, top_k, {}, 1.0f, rng);
    }

    // Start a kernel: grid g, block b. bucket: where a StageProfile counts its time.
    void launch_b(int bucket, CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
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
    }

    // ---- Stages used by the one-token pass and by chunks ----

    void eora_b(CUdeviceptr weights, CUdeviceptr x, CUdeviceptr u, int dim, int stride, uint32_t T) {
        int iT = (int)T;
        void* args[] = { &weights, &x, &u, &dim, &stride, &iT };
        if (T > SMALL_T) launch_b(3, fn_eora_b_batch, 4, (T + 3) / 4, 1, 128, 1, 1, args);
        else             launch_b(3, fn_eora_b[T > 1], 32, (T + 3) / 4, 1, 128, 1, 1, args);
    }
    void router(const LayerWeights& L, CUdeviceptr x_norm, CUdeviceptr scores, CUdeviceptr biased, CUdeviceptr ids, CUdeviceptr wts, uint32_t T) {
        CUdeviceptr rw = L.router_w, rb = L.router_bias;
        if (T == 1) {
            void* a[] = { &x_norm, &rw, &rb, &scores, &biased, &ids, &wts, &d_sync_cnt };
            launch_b(8, fn_router_fused_t1, 32, 1, 1, 128, 1, 1, a);
            return;
        }
        int iT = (int)T;
        void* a_l[] = { &x_norm, &rw, &rb, &scores, &biased, &iT };
        if (T > SMALL_T) launch_b(8, fn_router_logits_batch, 2, (T + F16_NT - 1) / F16_NT, 1, 256, 1, 1, a_l);
        else {
            constexpr int nt = BLACKWELL ? 1 : 4;
            constexpr int warps = n2_launch::router_warps(nt);
            launch_b(8, fn_router_logits[nt == 4], 128 / warps, (T + nt - 1) / nt, 1, warps * 32, 1, 1, a_l);
        }
        void* a_s[] = { &scores, &biased, &ids, &wts };
        launch_b(8, fn_router_select, 1, T, 1, 32, 1, 1, a_s);
    }

    static bool wide_polaris(int tokens) {
        // Up to four 64-token tiles, keep the smaller shape when the last tile would be half empty.
        constexpr int tile = n2_launch::WideQKV;
        return POLARIS && tokens >= n2_launch::WideStart && (tokens > 4 * tile || (tokens - 1) % tile >= tile / 2);
    }

    // At 512 tokens the wide projection tiles keep the 5070 Ti busy.
    // Shorter chunks and the first partially filled wave above 512 favor smaller tiles.
    // K/V has fewer output rows, so it needs more tokens to fill the next wave.
    static bool wide_blackwell(int tokens, bool kv) {
        return BLACKWELL && (tokens == 512 || tokens >= (kv ? 896 : 576));
    }

    void project_dense(bool output, int tokens, void** args) {
        const int wide_nt = output ? n2_launch::WideO : n2_launch::WideQKV;
        const bool wide = wide_polaris(tokens) || wide_blackwell(tokens, false);
        const int nt = wide ? wide_nt : output ? O_NT : DENSE_NT;
        const int tiles = wide ? n2_launch::WideRows : n2_launch::DenseGroups * n2_launch::DenseRows;
        const auto fn = output ? (wide ? fn_oproj_batch_wide : fn_oproj_batch)
                               : (wide ? fn_attn_q_batch_wide : fn_attn_q_batch);
        // On Polaris walk all rows of a pair of token tiles before starting the next pair.
        const int blocks = (tokens + nt - 1) / nt;
        const bool pair = POLARIS && wide && blocks % 2 == 0;
        launch_b(output ? 7 : 4, fn, pair ? 2 : blocks, ((output ? 72 : 204) + tiles - 1) / tiles, pair ? blocks / 2 : 1,
                 n2_launch::DenseThreads, 1, 1, args);
    }

    // Quantize the rotated inputs of an INT8 projection in place, groups of 128 values. Nothing else reads them afterwards.
    void quantize(CUdeviceptr x, int groups, int bucket) {
        void* args[] = { &x, &groups };
        launch_b(bucket, fn_i8.quant, (uint32_t)(groups + 3) / 4, 1, 1, 128, 1, 1, args);
    }
    // Polaris uses the same split and row layout for both projection types.
    void project_small_qkv(bool nf5, int tokens, bool i8, void** args) {
        const CUfunction fn = (i8 ? fn_i8.qkv : fn_qkv)[nf5][tokens];
        const bool split = i8 && !POLARIS ? tokens == 1 : tokens <= n2_launch::QSplitMax;
        const int warps = i8 ? n2_launch::I8DecodeWarps : n2_launch::q_warps(tokens);
        launch_b(4, fn, split ? 272 / n2_launch::q_rows(tokens) : 34, 1, 1, split ? 32 * warps : 128, 1, 1, args);
    }

    void project_dense_i8(bool output, int tokens, void** args) {
        constexpr int nt = n2_launch::I8Tokens;
        const int tiles = POLARIS ? n2_launch::I8WideRows : 4 * (output ? n2_launch::I8Rows : n2_launch::I8QRows);
        launch_b(output ? 7 : 4, output ? fn_i8.o_batch : fn_i8.q_batch, (uint32_t)(tokens + nt - 1) / nt,
                 ((output ? 72 : 204) + tiles - 1) / tiles, 1, n2_launch::DenseThreads, 1, 1, args);
    }

    // Blackwell splits short batches into groups of up to four DP4A inputs
    // per expert. Larger batches keep MMA even for their partial groups.
    int segment_width(int tokens) const {
        if (!small_t || tokens > SMALL_T) return MOE_NT;
        return BLACKWELL ? 4 : n2_launch::SmallMoE;
    }

    // No readback of the list lengths. For a full-size run, at most one tail per expert goes to list 0 or 1.
    // A token picks eight different experts, so no segment can be longer than T.
    void experts(const LayerWeights& L, int T, bool down) {
        CUdeviceptr pay = down ? L.moe_dn_pay : L.moe_gu_pay, al = down ? L.moe_dn_al : L.moe_gu_al, meta = L.moe_meta;
        CUdeviceptr x = down ? C.moe_dn_rot : C.ffn_rot, out = down ? C.moe_dn : C.moe_gu;
        const int stage = down ? 11 : 9;
        if (T == 1 && small_t) {
            void* args[] = { &pay, &al, &meta, &C.top8_ids, &x, &W.exp_lut_i8, &out };
            launch_b(stage, down ? fn_moe_dn : fn_moe_gu, 36, 8, 1, 128, 1, 1, args);
            return;
        }
        auto project = [&](int list, int max_segments, CUfunction fn) {
            CUdeviceptr n = C.n_segs + list * sizeof(int), info = C.seg_info + list * 128 * 16;
            CUdeviceptr input = x;
            int nsub = down ? 2 : 4;
            const bool pairs = POLARIS && list == 0 && small_t;
            if (POLARIS && !pairs) {
                const int nt = list == 2 ? MOE_NT : MOE_MID;
                input = C.moe_packed;
                void* pack[] = { &nsub, &n, &info, &C.seg_entries, &x, &input, &W.moe_max_x_norm2 };
                launch_b(stage, fn_moe_pack, nsub * 9, max_segments, 1, nt * 16, 1, 1, pack);
            }
            void* args[] = { &pay, &al, &meta, &n, &info, &C.seg_entries, &input, &W.exp_lut_i8, &out };
            // Eight warps cover two gate/up tiles or four down tiles.
            if (BLACKWELL && segment_width(T) == 4) {
                launch_b(stage, down ? fn_moe_dn_short : fn_moe_gu_short, down ? 18 : 36, max_segments, 1, 256, 1, 1, args);
                return;
            }
            // Polaris computes all sub-blocks of a row in parallel.
            launch_b(stage, fn, POLARIS ? 9 * nsub : 9, (uint32_t)max_segments, 1, 256, 1, 1, args);
        };
        CUfunction mid = down ? fn_moe_dn_grouped : fn_moe_gu_grouped;
        CUfunction tail = down ? fn_moe_dn_small : fn_moe_gu_small;
        constexpr int cap = n2_launch::SmallMoE;
        project(0, std::min(128, T * 8), small_t ? tail : mid);
        if (T > SMALL_T) project(1, std::min(128, T * 8 / (cap + 1)), mid);
        if (T > MOE_MID) project(2, large_segments(T), down ? fn_moe_dn_large : fn_moe_gu_large);
    }

    // Mix n_stack earlier states and `cur` for each of n_q queries: out [T, n_q, HIDDEN].
    void block_attn_res(CUdeviceptr stack, int stride, int n_stack, CUdeviceptr cur, CUdeviceptr queries, int n_q, CUdeviceptr out, uint32_t T) {
        float eps = 1e-6f;
        void* args[] = { &stack, &cur, &queries, &out, &stride, &n_q, &eps };
        if (n_stack < 1 || n_stack > 4) throw std::runtime_error("block_attn_res: bad stack");
        launch_b(1, fn_block_attn_res[n_stack - 1], (uint32_t)n_q, T, 1, 256, 1, 1, args);
    }

    // Fused block_attn_res + rmsnorm_r51_2304(_i8): avoids writing/reading attn_mix in global memory and saves 1 launch.
    void res_rmsnorm(CUdeviceptr stack, int stride, int n_stack, CUdeviceptr cur, CUdeviceptr queries,
                     CUdeviceptr nw0, CUdeviceptr nw1, CUdeviceptr nw2, CUdeviceptr sg, CUdeviceptr q9,
                     CUdeviceptr x_norm, CUdeviceptr x_rot, int n_q, int out_stride, uint32_t T, bool is_i8) {
        float eps = 1e-6f;
        if (n_stack < 1 || n_stack > 4) throw std::runtime_error("res_rmsnorm: bad stack");
        void* args[] = { &stack, &cur, &queries, &nw0, &nw1, &nw2, &sg, &q9, &x_norm, &x_rot, &stride, &out_stride, &eps };
        // Split the nine rotation rows only while all blocks fit the 32 Polaris CUs.
        const uint32_t groups = is_i8 ? 4 : 3;
        const uint32_t z = POLARIS && n_q * T <= 32 / groups ? groups : 1;
        launch_b(2, (is_i8 ? fn_res_rmsnorm_i8 : fn_res_rmsnorm)[n_stack - 1], (uint32_t)n_q, T, z, 256, 1, 1, args);
    }

    // Each block repeats the small mix and norm, then rotates part of one
    // stream or computes projection rows. With no stack, x is already mixed.
    void norm_router(const LayerWeights& L, int n_stack, CUdeviceptr x) {
        float eps = 1e-6f;
        CUdeviceptr q = L.ffn_res_q, nw = L.post_attn_norm, sg = L.sg_gu, q9 = L.Q_gu, rw = L.router_w, rb = L.router_bias;
        void* a[] = { &d_stack, &x, &q, &nw, &sg, &q9, &rw, &rb, &d_x_rot, &d_router_scores, &d_router_biased, &d_top8_ids, &d_top8_wts,
                      &d_sync_cnt, &eps };
        launch_b(8, fn_norm_router[n_stack], 4 + n2_launch::NormProjectBlocks, 1, 1, 256, 1, 1, a);
    }
    void norm_eora(const LayerWeights& L, int n_stack, CUdeviceptr x, CUdeviceptr nw0, CUdeviceptr nw1, CUdeviceptr nw2, int streams) {
        float eps = 1e-6f;
        CUdeviceptr q = L.attn_res_q, sg = L.sg_attn_in, q9 = L.Q_attn_in, B = L.q_eora_B;
        void* a[] = { &d_stack, &x, &q, &nw0, &nw1, &nw2, &sg, &q9, &B, &d_x_norm, &d_x_rot, &d_eora_u, &streams, &eps };
        launch_b(2, fn_norm_eora[n_stack], 3 * streams + n2_launch::NormProjectBlocks, 1, 1, 256, 1, 1, a);
    }

    void msg_gate_apply_rows(uint32_t ng, uint32_t tokens, void** args) {
        constexpr int threads = n2_launch::MsgApplyThreads;
        launch_b(1, fn_msg_gate_apply[0], HIDDEN / threads, ng, tokens, threads, 1, 1, args);
    }

    // Fused 1-token block_attn_res (x + message) + msg_gate_down + msg_gate_apply + rmsnorm_r51(_i8).
    // Saves 72 launches/tok vs separate block_attn_res + msg_gate_down + apply.
    void msg_gate_prep_rmsnorm_1tok(const LayerWeights& L, int first, int n,
                                    CUdeviceptr x_stack, int stack_len, CUdeviceptr x_cur, CUdeviceptr x_queries,
                                    int x_is_3stream, CUdeviceptr bank, CUdeviceptr msg_queries,
                                    CUdeviceptr g, CUdeviceptr gated_out, CUdeviceptr nw0, CUdeviceptr nw1, CUdeviceptr nw2,
                                    CUdeviceptr sg, CUdeviceptr q9, CUdeviceptr x_norm, CUdeviceptr x_rot, bool is_i8) {
        CUdeviceptr d[3], f[3], w[3];
        for (int i = 0; i < 3; ++i) { const int m = first + std::min(i, n - 1); d[i] = L.mg_down[m]; f[i] = L.mg_forget[m]; w[i] = L.mg_gain[m]; }
        float eps = 1e-6f; const uint32_t ng = (uint32_t)n; int os = n * HIDDEN;
        int i3 = x_is_3stream;
        if (stack_len < 1 || stack_len > 4) throw std::runtime_error("msg_gate_prep: bad stack");
        void* a[] = { &x_stack, &x_cur, &x_queries, &bank, &msg_queries, &d[0], &d[1], &d[2],
                      &g, &d_attn_mix, &d_msgs, &i3, &first, &eps };
        launch_b(1, fn_msg_gate_prep[stack_len - 1], 8 / n2_launch::MSG_GATE_ROWS, ng, 1, 256, 1, 1, a);
        CUdeviceptr msgs = POLARIS ? bank : d_msgs;
        if constexpr (FUSE_PROJECTIONS) {
            int one = 1;
            void* b[] = { &d_attn_mix, &msgs, &g, &f[0], &f[1], &f[2], &w[0], &w[1], &w[2], &gated_out, &i3, &first, &one };
            msg_gate_apply_rows(ng, 1, b);
            if (is_i8) norm_router(L, 0, gated_out);
            else norm_eora(L, 0, gated_out, nw0, nw1, nw2, n);
            return;
        }
        void* b[] = { &d_attn_mix, &msgs, &g, &f[0], &f[1], &f[2], &w[0], &w[1], &w[2], &gated_out, &i3, &first,
                      &nw0, &nw1, &nw2, &sg, &q9, &x_norm, &x_rot, &os, &eps, &d_sync_cnt };
        launch_b(1, fn_msg_gate_apply_rmsnorm[is_i8 ? 1 : 0], 9, ng, 1, 256, 1, 1, b);
    }

    // Blend the loop messages into x: gates first .. first + n - 1 (0..2 = Q, K, V; 3 = FFN). x has one stream, or one per gate.
    void msg_gate(const LayerWeights& L, int first, int n, CUdeviceptr x, int x_per_gate, CUdeviceptr msgs, CUdeviceptr g, CUdeviceptr out, uint32_t T) {
        CUdeviceptr d[3], f[3], w[3];
        for (int i = 0; i < 3; ++i) { const int m = first + std::min(i, n - 1); d[i] = L.mg_down[m]; f[i] = L.mg_forget[m]; w[i] = L.mg_gain[m]; }
        float eps = 1e-6f; int iT = (int)T; const uint32_t ng = (uint32_t)n;
        void* a[] = { &x, &msgs, &d[0], &d[1], &d[2], &g, &x_per_gate, &first, &eps, &iT };     // iT: only for _batch
        if (T > SMALL_T) launch_b(1, fn_msg_gate_down_batch, 1, (T + F16_NT - 1) / F16_NT, ng, 256, 1, 1, a);
        else             launch_b(1, fn_msg_gate_down, 8 / n2_launch::MsgDownRows, ng, T, 256, 1, 1, a);
        void* b[] = { &x, &msgs, &g, &f[0], &f[1], &f[2], &w[0], &w[1], &w[2], &out, &x_per_gate, &first, &iT };
        // The one-token kernel exposes more blocks for small batches on Blackwell.
        if (T == 1 || (BLACKWELL && T <= SMALL_T)) msg_gate_apply_rows(ng, T, b);
        else if (T <= 4)       launch_b(1, fn_msg_gate_apply[1], 9, ng, 1, 256, 1, 1, b);
        else if (T <= SMALL_T) launch_b(1, fn_msg_gate_apply[2], 18, ng, 1, 128, 1, 1, b);
        else                   launch_b(1, fn_msg_gate_apply_batch, 18, (T + 7) / 8, ng, 128, 1, 1, b);
    }

    // Final mix, norm and rotation of T tokens: what the head reads.
    void head_input(CUdeviceptr stack, int stride, int n_stack, CUdeviceptr hidden, CUdeviceptr /*mix*/, CUdeviceptr x_norm, CUdeviceptr x_rot, uint32_t T) {
        res_rmsnorm(stack, stride, n_stack, hidden, W.final_res_q,
                    W.final_norm_w, W.final_norm_w, W.final_norm_w, W.head_sg, W.head_Q,
                    x_norm, x_rot, 1, HIDDEN, T, false);
    }

    HeadOut alloc_head_out(size_t T) {
        const size_t F = sizeof(float);
        return { gpu.alloc(T * VOCAB * F, "logits"), gpu.alloc(T * 256 * F, "arg_vals"), gpu.alloc(T * 256 * F, "arg_ids"),
                 gpu.alloc(T * F, "arg_out_id"), gpu.alloc(T * F, "arg_out_val") };
    }

    void project_logits(CUdeviceptr x_norm, CUdeviceptr x_rot, uint32_t T, CUdeviceptr logits, int vocab) {
        const bool compact_draft = vocab == DraftHead::DRAFT_VOCAB;
        const int v = T == 1 ? 0 : T == 2 ? 1 : T <= 4 ? 2 : 3;
        int n3 = 101696;
        float sc = 30.0f;
        CUdeviceptr perm = compact_draft ? 0 : W.head_inv_perm;
        void* a1[] = { &W.head_t1_pay, &W.head_t1_sc, &x_rot, &perm, &logits, &vocab, &sc };
        launch_b(12, fn_lm_t1[v], 1024, 1, 1, 192, 1, 1, a1);
        void* a0[] = { &W.head_t0_w, &x_norm, &perm, &logits, &vocab, &sc };
        launch_b(12, fn_lm_t0[v], 58, 1, 1, 128, 1, 1, a0);
        if (compact_draft) return;
        void* a2[] = { &W.head_t2_pay, &W.head_t2_sc, &x_rot, &W.head_inv_perm, &logits, &vocab, &sc };
        launch_b(12, fn_lm_t2[v], 2048, 1, 1, 192, 1, 1, a2);
        void* a3[] = { &W.head_t3_pay, &W.head_t3_al, &x_rot, &W.vocab_lut_i8, &W.head_inv_perm, &logits, &n3, &vocab, &sc };
        const int tiles = v == 3 ? n2_launch::HeadTiles8 : n2_launch::HeadTiles;
        launch_b(12, fn_lm_t3[v], (3178 + tiles - 1) / tiles, 1, 1, 128, 1, 1, a3);
    }

    // Four tiers and argmax for the target. Drafts put tiers 1 and 0 in a
    // compact buffer and choose their own top token. Both pad to the next
    // supported width (1, 2, 4 or 8 rows) and advance by HIDDEN floats per row.
    void lm_head(CUdeviceptr x_norm, CUdeviceptr x_rot, uint32_t T, HeadOut o, CUdeviceptr pos_inc = 0, bool compact_draft = false) {
        // Four rows fit in registers on Polaris. Pick the smallest variant
        // for a final partial tile, then reduce all real rows together.
        int vocab = compact_draft ? DraftHead::DRAFT_VOCAB : VOCAB, nblks = 256;
        for (uint32_t i = 0; i < T; i += n2_launch::HeadTokens) {
            const auto offset = i * HIDDEN * sizeof(float);
            project_logits(x_norm + offset, x_rot + offset, std::min<uint32_t>(T - i, n2_launch::HeadTokens),
                           o.logits + i * vocab * sizeof(float), vocab);
        }
        if (compact_draft) return;
        void* ag1[] = { &o.logits, &o.blk_vals, &o.blk_ids, &vocab };
        launch_b(12, fn_argmax1, (uint32_t)nblks, T, 1, 256, 1, 1, ag1);
        void* ag2[] = { &o.blk_vals, &o.blk_ids, &o.id, &o.val, &pos_inc, &nblks };
        launch_b(12, fn_argmax2, 1, T, 1, 256, 1, 1, ag2);
    }

    // Emit the 100% static GPU kernel graph for 1 token (all 48 passes + optional LM head + argmax + d_pos++)
    void emit_1tok_kernels(bool compute_head, bool taps, bool direct) {
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const float eps = 1e-6f;
        const float qk_clip = 22.627416997969522f;
        const float rel_clip = 8.0f;
        int stack_len = 0;

        for (int p = 0; p < NUM_PASSES; ++p) {
            int l = pass_layer[p];
            int lp = pass_loop_idx[p];
            const auto& L = W.layers[l];
            auto& kv = passes[p];

            if (taps && (p == 18 || p == 30 || p == 42)) {
                const CUdeviceptr tap = C.taps + (uint64_t)((p - 18) / 12) * HIDDEN * sizeof(float);
                cu.check(cu.cuMemcpyDtoDAsync_v2(tap, d_hidden, HIDDEN * sizeof(float), st), "draft token tap");
            }
            if (p == 6) {
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_prelude_h, d_hidden, HIDDEN * sizeof(float), st), "save prelude_h");
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_prelude_s0, d_stack, HIDDEN * sizeof(float), st), "save prelude_s0");
            } else if (p == 18 || p == 30) {
                // The bank is unchanged for twelve layers. Mix their four messages together.
                if constexpr (POLARIS) {
                    block_attn_res(d_stack + 2ULL * HIDDEN * sizeof(float), HIDDEN, 1, d_hidden, W.msg_input_query, 48, d_bank, 1);
                } else {
                    cu.check(cu.cuMemcpyDtoDAsync_v2(d_bank, d_stack + 2ULL * HIDDEN * sizeof(float), HIDDEN * sizeof(float), st), "save bank0");
                    cu.check(cu.cuMemcpyDtoDAsync_v2(d_bank + (uint64_t)HIDDEN * sizeof(float), d_hidden, HIDDEN * sizeof(float), st), "save bank1");
                }
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_hidden, d_prelude_h, HIDDEN * sizeof(float), st), "restore prelude_h");
                cu.check(cu.cuMemcpyDtoDAsync_v2(d_stack, d_prelude_s0, HIDDEN * sizeof(float), st), "restore prelude_s0");
                stack_len = 1;
            }

            bool has_msg = (l >= 6 && l <= 17 && lp > 0);
            const size_t msg_offset = has_msg ? (size_t)(l - 6) * 4 * HIDDEN * sizeof(float) : 0;
            const CUdeviceptr msg_queries = W.msg_input_query + msg_offset;
            const CUdeviceptr bank = d_bank + (POLARIS ? msg_offset : 0);

            // ---- Attention Block-AttnRes Mix + Message Gates + RMSNorm/r51 ----
            int n_attn_streams = L.is_sliding || !L.has_attn_res ? 1 : 3;
            const bool fused_eora = FUSE_PROJECTIONS && L.has_eora && L.has_attn_res;
            {
                CUdeviceptr nw0 = L.is_sliding ? L.in_norm : L.q_in_norm;
                CUdeviceptr nw1 = L.is_sliding ? L.in_norm : L.k_in_norm;
                CUdeviceptr nw2 = L.is_sliding ? L.in_norm : L.v_in_norm;
                CUdeviceptr sg = L.sg_attn_in, q9 = L.Q_attn_in;
                if (fused_eora && !has_msg) {
                    norm_eora(L, stack_len, d_hidden, nw0, nw1, nw2, n_attn_streams);
                } else if (L.has_attn_res && !has_msg) {
                    res_rmsnorm(d_stack, HIDDEN, stack_len, d_hidden, L.attn_res_q,
                                nw0, nw1, nw2, sg, q9, d_x_norm, d_x_rot,
                                n_attn_streams, n_attn_streams * HIDDEN, 1, false);
                } else if (has_msg) {
                    msg_gate_prep_rmsnorm_1tok(L, 0, 3, d_stack, stack_len, d_hidden, L.attn_res_q,
                                               n_attn_streams == 3, bank, msg_queries,
                                               d_mg_g, d_gated, nw0, nw1, nw2, sg, q9, d_x_norm, d_x_rot, false);
                    n_attn_streams = 3;
                } else {
                    int xs = HIDDEN, os = HIDDEN;
                    float feps = eps;
                    void* args[] = { &d_hidden, &nw0, &nw1, &nw2, &sg, &q9, &d_x_norm, &d_x_rot, &xs, &os, &feps };
                    launch_b(2, fn_rmsnorm_r51_2304, 1, 1, 1, 256, 1, 1, args);
                }
            }

            // ---- Q EoRA B ----
            if (L.has_eora && !fused_eora) {
                eora_b(L.q_eora_B, d_x_norm, d_eora_u, HIDDEN, n_attn_streams * HIDDEN, 1);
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
                int xs = n_attn_streams * HIDDEN, one = 1;
                void* args[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &kp, &ks, &vp, &vs,
                                 &d_x_rot, &ea, &eu,
                                 &d_q_raw, &d_og_raw, &d_rel_raw, &d_k_raw, &d_v_raw,
                                 &shared_qkv, &xs, &one };
                const bool i8 = int8_pass(p);
                if (i8) quantize(d_x_rot, n_attn_streams * (HIDDEN / 128), 4);
                project_small_qkv(L.kv_is_nf5, 1, i8, args);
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

            // ---- 3:1 GQA-Shared Split-K FlashDecoding Attention + Fused Reduce/OGate/FWHT128/H8Q3 ----
            {
                int win = L.is_sliding ? SLIDING_WINDOW : 0;
                int cap = kv.cap;
                int kvm = (int)kv.mode;
                CUdeviceptr rpr = L.rel_proj;
                CUdeviceptr osg = L.sg_o_in, q3 = L.Q_o_in;
                CUdeviceptr oun = L.has_eora ? d_o_unrot : 0;
                CUdeviceptr rot = FUSE_PROJECTIONS && L.has_eora ? 0 : d_o_rot;
                if (POLARIS && direct && kv.mode == KV_Q8) {
                    void* a[] = { &d_q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc, &d_rel_bias, &rpr, &d_pos,
                                  &d_sink, &d_og_raw, &osg, &q3, &d_o_mid, &oun, &rot, &d_sync_cnt };
                    launch_b(6, fn_gqa_direct, 24, 1, 1, 2 * n2_launch::GqaDirectKeys, 1, 1, a);
                } else {
                    void* args1[] = { &d_q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                                      &d_rel_bias, &rpr, &d_attn_part_out, &d_attn_part_m, &d_attn_part_l,
                                      &d_pos, &win, &cap, &kvm };
                    launch_b(6, fn_gqa_splitk1, 8, 16, 1, 128, 1, 1, args1);
                    void* args2[] = { &d_attn_part_out, &d_attn_part_m, &d_attn_part_l,
                                      &d_sink, &d_og_raw, &osg, &q3, &d_o_mid, &oun, &rot, &d_sync_cnt };
                    launch_b(6, fn_gqa_reduce_h8q3, 24, 1, 1, 128, 1, 1, args2);
                }
            }

            // ---- O EoRA B ----
            if (L.has_eora) {
                if constexpr (FUSE_PROJECTIONS) {
                    CUdeviceptr B = L.o_eora_B, q3 = L.Q_o_in;
                    void* args[] = { &B, &d_o_unrot, &d_eora_u, &d_o_mid, &q3, &d_o_rot };
                    launch_b(3, fn_eora_b_rotate, 35, 1, 1, 128, 1, 1, args);
                } else eora_b(L.o_eora_B, d_o_unrot, d_eora_u, 3072, 3072, 1);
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
                const bool i8 = int8_pass(p);
                if (i8) quantize(d_o_rot, 3072 / 128, 7);
                launch_b(7, i8 ? fn_i8.oproj_resid : fn_oproj_sconv_resid, 72 / n2_launch::ORows, 1, 1,
                         32 * n2_launch::o_warps(1), 1, 1, args);
                if (rep) stack_len++;
            }

            // ---- FFN Block-AttnRes Mix + Optional Message Gate + Post-Attn RMSNorm + r51_gu_i8 ----
            if (FUSE_PROJECTIONS && !has_msg) {
                norm_router(L, stack_len, d_resid);
            } else if (!has_msg) {
                res_rmsnorm(d_stack, HIDDEN, stack_len, d_resid, L.ffn_res_q,
                            L.post_attn_norm, L.post_attn_norm, L.post_attn_norm, L.sg_gu, L.Q_gu,
                            d_x_norm, d_x_rot, 1, HIDDEN, 1, true);
            } else {
                msg_gate_prep_rmsnorm_1tok(L, 3, 1, d_stack, stack_len, d_resid, L.ffn_res_q,
                                           0, bank, msg_queries,
                                           d_mg_g, d_gated, L.post_attn_norm, L.post_attn_norm, L.post_attn_norm,
                                           L.sg_gu, L.Q_gu, d_x_norm, d_x_rot, true);
            }

            if constexpr (!FUSE_PROJECTIONS)
                router(L, d_x_norm, d_router_scores, d_router_biased, d_top8_ids, d_top8_wts, 1);

            // ---- MoE Gate-Up Trellis + Last-CTA SwiGLU + r51_dn Rotation (fused) ----
            {
                CUdeviceptr gup = L.moe_gu_pay, gua = L.moe_gu_al, meta = L.moe_meta;
                CUdeviceptr dsg = L.sg_dn, dq9 = L.Q_dn;
                void* args[] = { &gup, &gua, &meta, &d_top8_ids, &d_x_rot, &W.exp_lut_i8,
                                 &d_moe_gu, &dsg, &dq9, &d_moe_dn_rot, &d_sync_cnt };
                constexpr int run = n2_launch::GateUpRun;
                launch_b(9, fn_moe_gu_swiglu, run, 8, n2_launch::GateUpBlocks / run, n2_launch::GateUpThreads, 1, 1, args);
            }

            // ---- Fused MoE Down Trellis + Reduce + Post-MLP Short-Conv + Residual ----
            {
                CUdeviceptr dnp = L.moe_dn_pay, dna = L.moe_dn_al, meta = L.moe_meta, pmc = L.post_mlp_conv;
                void* args[] = { &dnp, &dna, &meta, &d_top8_ids, &d_top8_wts, &d_moe_dn_rot, &W.exp_lut_i8,
                                 &d_moe_dn, &pmc, &kv.mlp_sconv, &d_resid, &d_hidden, &d_sync_cnt };
                launch_b(11, fn_moe_dn_reduce_1tok, 36, 8, 1, 128, 1, 1, args);
            }
        }

        if (!compute_head) {
            void* a_inc[] = { &d_pos };
            launch_b(0, fn_inc_pos, 1, 1, 1, 1, 1, 1, a_inc);
            return;
        }

        // The argmax is always included, so that one graph serves both greedy & sampled decoding.
        head_input(d_stack, HIDDEN, stack_len, d_hidden, d_attn_mix, d_x_norm, d_x_rot, 1);
        if (taps) cu.check(cu.cuMemcpyDtoDAsync_v2(C.taps + 3ULL * HIDDEN * sizeof(float), d_x_norm,
                                                    HIDDEN * sizeof(float), st), "draft final tap");
        lm_head(d_x_norm, d_x_rot, 1, head_out, d_pos);
    }

    // Run 1 token through all 48 passes (uses CUDA Graph automatically when available!)
    uint32_t forward_1tok(uint32_t tok_id, bool compute_head, float* out_logits_cpu = nullptr,
                          bool sync_head = true, bool advance_draft = false) {
        if (pos >= max_seq) throw std::runtime_error("Context length exceeded max_seq.");
        if (advance_draft && (!draft_on || !compute_head)) throw std::logic_error("draft taps require both heads");
        // Tokenwise prefill can also encounter an image. Only the chunk path loads its embedding.
        if (tok_id >= image::FIRST_ID || (tail.on() && pos >= tail.vram_rows))
            return forward_chunk(&tok_id, 1, compute_head, out_logits_cpu);
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const float eps = 1e-6f;

        // 1. CPU embedding lookup (~15 us) -> ring-buffered async DMA on stream `st`
        if (embed_ring_idx >= embed_slots) {
            wait_embed();
            embed_ring_idx = 0;
        }
        float* h_slot = h_embed_ring + (size_t)(embed_ring_idx++) * HIDDEN;
        W.embeddings->lookup_normed(tok_id, h_slot, eps);
        cu.check(cu.cuMemcpyHtoDAsync_v2(d_hidden, h_slot, HIDDEN * sizeof(float), st), "embed HtoD");
        cu.check(cu.cuEventRecord(embed_read, st), "embed event");
        last_start = pos;

        // 2. Execute 48 passes (+ optional LM head + argmax + d_pos++) via CUDA Graph or direct launch
        // Each graph has one fixed shape. Only ordinary decode switches to
        // direct attention for short contexts. Draft taps always use split attention.
        const bool direct = compute_head && !advance_draft && direct_q8();
        auto& graph = !compute_head ? graph_body :
                      advance_draft ? graph_spec[1] :
                      direct ? graph_direct : graph_decode;
        auto emit = [&] { emit_1tok_kernels(compute_head, advance_draft, direct); };
        if (!use_cuda_graphs || prof || !gpu.replay(graph, emit)) emit();
        // The graph records four contiguous vectors. The ring index varies
        // for every replay, so commit the vectors on this stream afterwards.
        if (advance_draft) draft.commit(C.taps, 1, 1, pos, pos + 1);

        pos++;
        kv_tokens.push_back(tok_id);
        if (!compute_head) return 0;

        if (out_logits_cpu) return read_logits(out_logits_cpu);
        return sync_head ? read_head(nullptr) : 0;
    }

    // Tokens for the next chunk at position `at` when `left` are to be read before the end or a checkpoint.
    static size_t next_chunk(size_t at, size_t left, size_t step, bool int8 = false, size_t resident = INT_MAX) {
        // Align interior chunks to the attention groups.
        if (left > step) return step > 16 ? step - (at + step) % 16 : step;
        if constexpr (POLARIS) {
            // Split off a nearly empty projection tile only in VRAM. A
            // second forward in RAM would fetch the same K/V rows again.
            constexpr size_t wide = n2_launch::WideQKV;
            const size_t tile = int8 || left > 2 * wide ? wide : DENSE_NT;
            if (left > tile && left % tile == 1 && at + left <= resident) return left - 1;
            // FP32 wins as one batch from 11 tokens, or earlier with an
            // existing tail. INT8 still benefits from the two small grids.
            if (!int8 && (left > 10 || at > resident)) return left;
        }
        return left > SMALL_T && left <= 2 * SMALL_T ? SMALL_T : left;
    }

    // A resident prefix can borrow a larger buffer while the K/V tail is idle.
    size_t prefill_size(size_t at, size_t left, size_t step) const {
        const bool roomy = wide.cap && (int)step == chunk_cap && at + wide.cap <= (size_t)tail.vram_rows;
        return next_chunk(at, left, roomy ? wide.cap : step, int8_count() != 0, tail.vram_rows);
    }

    // After a CANCELLED read (see ReadHooks), what has been read stays in the cache, so a repeated request goes on from there.
    uint32_t prefill(const std::vector<uint32_t>& tokens, float* out_logits_cpu = nullptr, bool reuse_prefix = false, size_t* out_reused = nullptr,
                     const ReadHooks& hooks = {}) {
        if (tokens.empty()) return 0;
        size_t start_idx = 0;
        // Picture IDs are local to an album. A direct caller without the
        // prefix cache has no proof that equal IDs mean equal embeddings.
        if (reuse_prefix && !kv_tokens.empty() && tokens.size() > kv_tokens.size() &&
            memcmp(tokens.data(), kv_tokens.data(), kv_tokens.size() * sizeof(uint32_t)) == 0 &&
            (hooks.pictures_checked >= kv_tokens.size() ||
             std::none_of(kv_tokens.begin(), kv_tokens.end(), [](uint32_t t) { return t >= image::FIRST_ID; }))) {
            start_idx = kv_tokens.size();
        } else {
            reset_cache();
        }
        if (out_reused) *out_reused = start_idx;
        const size_t n = tokens.size(), step = chunk_cap > 1 ? (size_t)std::clamp(prefill_chunk, 1, chunk_cap) : 1;
        for (size_t i = start_idx;;) {
            if (hooks.keep_going && !hooks.keep_going()) return CANCELLED;
            size_t stop = n;
            if (std::find(hooks.marks.begin(), hooks.marks.end(), i) != hooks.marks.end() && i > 0) hooks.at_mark(i);
            for (size_t m : hooks.marks) if (m > i) stop = std::min(stop, m);
            const size_t T = prefill_size(i, stop - i, step);
            const bool last = i + T == n;
            float* out = last ? out_logits_cpu : nullptr;
            const auto t0 = hooks.progress ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            // A cancelled read stays live, and progress can save a checkpoint.
            // A shorter follow-up may still need draft rows that would age
            // out before the original prompt reached its next mark.
            const int until = (int)((hooks.keep_going || hooks.progress) ? i + T : stop);
            // A restored prompt has exactly one token left. Use its warmed
            // graph. Intermediate draft taps and tail I/O use the chunk path.
            const bool single = (!draft_on && step == 1) ||
                                (T == 1 && (!draft_on || last) && use_single_token(pos) && tokens[i] < image::FIRST_ID);
            const auto snapshot = i ? PromptSnapshot{} : hooks.initial;
            if (snapshot.rows && (single || !hooks.at_mark)) throw std::logic_error("invalid snapshot hook");
            const uint32_t r = single ? forward_1tok(tokens[i], last, out, true, draft_on && last)
                                      : forward_chunk(tokens.data() + i, (int)T, last, out, until, snapshot);
            if (snapshot.rows) hooks.at_mark(snapshot.rows);
            if (hooks.progress) hooks.progress(i + T, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (last) return r;
            i += T;
        }
    }

    // Run T prompt tokens (positions pos .. pos+T-1) through all 48 passes together. until: where the read this chunk belongs to ends or stops
    // for a checkpoint (0 = here). Tokens too far before it for the drafter to look at are not prepared for it.
    // Each token gets exactly the arithmetic forward_1tok would give it, so the KV cache, short-conv
    // states and logits match a token-by-token prefill. With compute_head, the LM head runs for the
    // last token only and the result is returned like forward_1tok's.
    // rows (tests only): also take every token through the whole last pass and the final norm, for read_row().
    uint32_t forward_chunk(const uint32_t* toks, int T, bool compute_head, float* out_logits_cpu = nullptr, int until = 0,
                           PromptSnapshot snapshot = {}, ChunkRows* rows = nullptr) {
        if (T < 1 || (T > chunk_cap && (T > wide.cap || pos + T > tail.vram_rows))) throw std::runtime_error("forward_chunk: bad chunk size");
        if (pos + T > max_seq) throw std::runtime_error("Context length exceeded max_seq.");
        auto& cu = gpu.cu;
        CUstream st = gpu.stream;
        const float eps = 1e-6f;
        const float qk_clip = 22.627416997969522f;
        const float rel_clip = 8.0f;
        const int H = HIDDEN;
        const size_t HB = (size_t)HIDDEN * sizeof(float);
        const int pos_base = pos;
        const uint32_t uT = (uint32_t)T;
        const bool small = T <= small_t;
        const bool spec = (bool)spec_pick;
        if (spec && T > SMALL_T) throw std::runtime_error("forward_chunk: too many drafted tokens");
        if (snapshot.rows) {
            if (!snapshot.device || !checkpoint_state || pos_base || spec || small || T > SLIDING_WINDOW ||
                snapshot.rows < 3 || snapshot.rows >= T) throw std::logic_error("invalid first-chunk snapshot");
            until = T;  // keep the first draft rows even if the rest of the prompt spans several windows
        }
        if (rows) {
            *rows = {};
            // The drafter and K/V staging would reuse the memory the rows are in.
            if (spec || draft_on || snapshot.rows || T > chunk_cap) throw std::logic_error("forward_chunk: rows need a plain chunk");
        }
        // Whose final hidden state does anyone read? The last token's for the head, and for the drafter those it can still see from `until` on.
        // For the others the last pass only has to leave its K/V. Its two short convs look back 3 tokens each, and so do the states they leave.
        const int first_tap = !draft_on ? T : small ? 0 : draft.first_needed(pos_base, T, until);
        const int first_out = rows ? 0 : std::min(first_tap, compute_head ? T - 1 : T);
        const int first_state = snapshot.rows ? std::min(snapshot.rows, first_out) : first_out;
        const int last_e = small ? 0 : std::max(0, first_state - 3), last_q = std::max(0, last_e - 3);    // the last pass' first token in the experts, and in the attention
#ifdef N2_USE_PASCAL_REDUCER256
        // A text request may have an idle encoder and an empty HTTP album. In the
        // normal draft layout the four tap buffers precede shared scratch, which
        // the drafter borrows only after target attention has finished. Require
        // a bounded prefill, excluding direct warm-up and borrowed chunks.
        const bool reducer_text = draft_on
            ? until >= pos_base + T && chunk_cap == 1024 && T <= chunk_cap &&
              draft.batch == chunk_cap && draft.fused == C.shared && (!album || album->pictures.empty())
            : !vision && !album;
#endif
        const auto C0 = C;
        struct RestoreC { decltype(C)& c; const decltype(C)& saved; ~RestoreC() { c = saved; } } restore_c{ C, C0 };    // spec_ptrs() redirects some of C
        if (T > chunk_cap) { tail.lend(); C = wide; }
        const int stack_stride = C.cap * HIDDEN;        // floats between stack slots
        // Store the K/V of the chunk's first n tokens for one pass.
        auto store_kv = [&](int p, int n, int from = 0) {       // from: first token, only in FP16 (nothing is out of VRAM then)
            PassKvState& kv = passes[p];
            int cap = kv.cap, kvm = (int)kv.mode, pb = pos_base + from, is_sl = kv.is_sliding ? 1 : 0;
            CUdeviceptr ks = C.k_stage + (uint64_t)from * 2048, vs = C.v_stage + (uint64_t)from * 2048;
            const int in_vram = is_sl ? n : std::min(n, std::max(0, cap - pos_base));
            void* ac[] = { &ks, &vs, &C.k_stage_sc, &C.v_stage_sc,
                           &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc, &is_sl, &cap, &kvm, &pb };
            if (in_vram) cu.check(cu.cuLaunchKernel(fn_kv_commit_chunk, 8, (uint32_t)in_vram, 1, 128, 1, 1, 0, st, ac, nullptr), "kv commit");
            if (in_vram < n) tail.store(p / 6, pos_base, n, { C.k_stage, C.v_stage, C.k_stage_sc, C.v_stage_sc });
        };
        auto spec_ptrs = [&](int p) {
            const uint64_t o = (uint64_t)p * SMALL_T, F = sizeof(float);
            C.k_stage = spec_buf.k_stage + o * 2048; C.v_stage = spec_buf.v_stage + o * 2048;
            C.k_stage_sc = spec_buf.k_sc + o * 32; C.v_stage_sc = spec_buf.v_sc + o * 32;
            C.k_raw = spec_buf.k_raw + o * 1024 * F; C.v_raw = spec_buf.v_raw + o * 1024 * F;
            C.o_out = spec_buf.o_out + o * HIDDEN * F; C.moe_sum = spec_buf.moe_sum + o * HIDDEN * F;
        };
        const int pace_step = std::max(1, 240 / (26 + 8 * ((T + attn_batch - 1) / attn_batch)));      // a pass has about 26 launches and 8 per part of the attention

        auto d2d = [&](CUdeviceptr dst, CUdeviceptr src, size_t bytes, const char* what) {
            cu.check(cu.cuMemcpyDtoDAsync_v2(dst, src, bytes, st), what);
        };
        // Same layout as the live checkpoint arena. Only the three input
        // rows ending at the system boundary are needed for each convolution.
        auto saved = [&](CUdeviceptr live) { return snapshot.device + (live - checkpoint_state); };
        auto save_conv = [&](int stage, CUdeviceptr src, CUdeviceptr live, int width, int first) {
            CUdeviceptr dst = saved(live);
            int n = snapshot.rows - first;
            void* args[] = { &src, &width, &dst, &width, &n };
            launch_b(stage, fn_sconv_state_commit, width / 256, 1, 1, 256, 1, 1, args);
        };
        auto stack_slot = [&](int s) { return C.stack + (uint64_t)s * stack_stride * sizeof(float); };
        auto tap = [&](int i) { return C.taps + (uint64_t)i * C.cap * HB; };
        auto at = [](CUdeviceptr p, int tok, int words) { return p + (uint64_t)tok * words * sizeof(float); };      // row tok of a [T, words] buffer

        // 1. Embeddings for all T tokens -> one HtoD copy, from a ring. When it wraps, wait until the GPU has fetched what is in it. It does that at the
        // start of a chunk, so it may still work on the last one.
        load_pictures(toks, T);     // uses the ring, too, after everything in it has been fetched
        if (embed_ring_idx + T > embed_slots) {
            wait_embed();
            embed_ring_idx = 0;
        }
        float* h_emb = h_embed_ring + (size_t)embed_ring_idx * H;
        CUdeviceptr d_emb = d_embed_ring + (uint64_t)embed_ring_idx * HB;
        embed_ring_idx += T;
        for (int t = 0; t < T; ++t) {
            float* row = h_emb + (size_t)t * H;
            if (toks[t] < image::FIRST_ID) W.embeddings->lookup_normed(toks[t], row, eps);
            else memcpy(row, album->of(toks[t]).embedding(toks[t], HIDDEN), HB);
        }
        if (tail.on()) {    // a kernel reads them: a copy would queue behind the K/V prefetch
            int n = T * H; void* a[] = { &C.hidden, &d_emb, &n };
            cu.check(cu.cuLaunchKernel(fn_copy_f32, (uint32_t)(n + 255) / 256, 1, 1, 256, 1, 1, 0, st, a, nullptr), "chunk embed");
        } else {
            cu.check(cu.cuMemcpyHtoDAsync_v2(C.hidden, h_emb, (size_t)T * HB, st), "chunk embed HtoD");
        }
        cu.check(cu.cuEventRecord(embed_read, st), "embed event");
        last_start = pos;
        tail.prefetch(pos_base);

        const bool can_graph_spec = spec && small && T >= 2 && use_cuda_graphs && cu.has_graphs && !prof &&
                                    kv_mode != KV_FP16 && (!tail.on() || pos_base + T <= tail.vram_rows);

        auto emit_chunk_body = [&](bool use_dpos) {
        int stack_len = 0;
        CUdeviceptr dp_arg = use_dpos ? d_pos : 0;
        for (int p = 0; p < NUM_PASSES; ++p) {
            // Stay at most 2 * pace_step passes ahead of the GPU, about 480 launches. When its queue is full, the driver spins until there is room, and
            // a busy core shares the cooler with the GPU, which then loses its memory clock sooner.
            if (!small && !use_dpos && p % pace_step == 0) {
                CUevent& e = pace[p / pace_step % 2];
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
            } else if (p == 18 || p == 30) {
                d2d(C.bank0, stack_slot(2), T * HB, "save bank0");
                d2d(tap((p - 18) / 12), C.hidden, T * HB, "save bank1");
                d2d(C.hidden, C.prelude_h, T * HB, "restore prelude_h");
                stack_len = 1;      // slot 0 still is what the first loop started with
            } else if (p == 42 && draft_on) {
                d2d(tap(2), C.hidden, T * HB, "draft tap");
            }
            const bool last_pass = p == NUM_PASSES - 1;
            const int q0 = last_pass ? last_q : 0, e0 = last_pass ? last_e : 0;     // tokens before them only need K/V (q0) and no experts (e0)
            const bool i8 = int8_pass(p);

            bool has_msg = (l >= 6 && l <= 17 && lp > 0);
            if (has_msg) {
                const CUdeviceptr queries = W.msg_input_query + (uint64_t)(l - 6) * 4ULL * HIDDEN * sizeof(float);
                block_attn_res(C.bank0, stack_stride, 1, tap(lp - 1), queries, 4, C.msgs, uT);
            }

            int n_attn_streams = 1;
            int xs_attn = HIDDEN;
            {
                CUdeviceptr nw0 = L.is_sliding ? L.in_norm : L.q_in_norm;
                CUdeviceptr nw1 = L.is_sliding ? L.in_norm : L.k_in_norm;
                CUdeviceptr nw2 = L.is_sliding ? L.in_norm : L.v_in_norm;
                CUdeviceptr sg = L.sg_attn_in, q9 = L.Q_attn_in;
                if (L.has_attn_res && !has_msg) {
                    n_attn_streams = L.is_sliding ? 1 : 3;
                    xs_attn = n_attn_streams * HIDDEN;
                    res_rmsnorm(C.stack, stack_stride, stack_len, C.hidden, L.attn_res_q,
                                nw0, nw1, nw2, sg, q9, C.x_norm, C.x_rot,
                                n_attn_streams, xs_attn, uT, false);
                } else {
                    CUdeviceptr attn_src = C.hidden;
                    if (L.has_attn_res) {
                        n_attn_streams = L.is_sliding ? 1 : 3;
                        attn_src = C.x_rot;         // msg_gate() writes to C.gated
                        block_attn_res(C.stack, stack_stride, stack_len, C.hidden, L.attn_res_q, n_attn_streams, attn_src, uT);
                    }
                    if (has_msg) {
                        msg_gate(L, 0, 3, attn_src, n_attn_streams == 3, C.msgs, C.mg_g, C.gated, uT);
                        attn_src = C.gated;
                        n_attn_streams = 3;
                    }
                    xs_attn = n_attn_streams * HIDDEN;
                    int xs = xs_attn, os = xs_attn;
                    float feps = eps;
                    void* args[] = { &attn_src, &nw0, &nw1, &nw2, &sg, &q9, &C.x_norm, &C.x_rot, &xs, &os, &feps };
                    launch_b(2, fn_rmsnorm_r51_2304, (uint32_t)n_attn_streams, uT, 1, 256, 1, 1, args);
                }
            }

            if (L.has_eora) eora_b(L.q_eora_B, at(C.x_norm, q0, xs_attn), at(C.eora_u, q0, 32), HIDDEN, xs_attn, uT - q0);

            {
                CUdeviceptr qp = L.q_pay, qs = L.q_sc, ogp = L.og_pay, ogs = L.og_sc;
                CUdeviceptr rp = L.rel_pay, rs = L.rel_sc, kp = L.k_pay, ks = L.k_sc, vp = L.v_pay, vs = L.v_sc;
                CUdeviceptr ea = L.has_eora ? L.q_eora_A : 0;
                CUdeviceptr eu = L.has_eora ? C.eora_u : 0;
                int shared_qkv = (n_attn_streams == 1) ? 1 : 0;
                int xs = xs_attn;
                int iT = T;
                if (i8) quantize(C.x_rot, T * (xs_attn / 128), 4);
                if (small) {
                    void* a_s[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &kp, &ks, &vp, &vs, &C.x_rot, &ea, &eu,
                                    &C.q_raw, &C.og_raw, &C.rel_raw, &C.k_raw, &C.v_raw, &shared_qkv, &xs, &iT };
                    project_small_qkv(L.kv_is_nf5, T, i8, a_s);
                } else {
                    CUdeviceptr x = at(C.x_rot, q0, xs), q = at(C.q_raw, q0, 3072), og = at(C.og_raw, q0, 3072), rel = at(C.rel_raw, q0, 384);
                    if (eu) eu = at(eu, q0, 32);
                    int nq = T - q0;
                    void* args_q[] = { &qp, &qs, &ogp, &ogs, &rp, &rs, &x, &ea, &eu, &q, &og, &rel, &xs, &nq };
                    if (i8) project_dense_i8(false, nq, args_q);
                    else project_dense(false, nq, args_q);
                    void* args_kv[] = { &kp, &ks, &vp, &vs, &C.x_rot, &C.k_raw, &C.v_raw, &shared_qkv, &xs, &iT };
                    constexpr int kv_nt = n2_launch::WideQKV;
                    if (i8) launch_b(4, fn_i8.kv_batch[L.kv_is_nf5], (uT + n2_launch::I8KVTokens - 1) / n2_launch::I8KVTokens,
                                     64 / n2_launch::DenseGroups / n2_launch::I8Rows, 1, n2_launch::DenseThreads, 1, 1, args_kv);
                    else if (BLACKWELL && L.kv_is_nf5 && T >= n2_launch::KV5ExpandStart &&
                             C.k_stage + 2 * n2_launch::KV5MatrixBytes <= C.start + chunk_bytes_total) {
                        // k_stage follows all live projection inputs and outputs. Attention
                        // takes it back on this stream after the K/V projection finishes.
                        void* expand[] = { &kp, &vp, &C.k_stage };
                        launch_b(4, fn_expand_kv_nf5, n2_launch::KV5Groups, 2, 1, 256, 1, 1, expand);
                        kp = C.k_stage;
                        vp = kp + n2_launch::KV5MatrixBytes;
                        const bool wide = wide_blackwell(T, true);
                        const int nt = wide ? kv_nt : n2_launch::KV5ExpandedTokens;
                        const int rows = wide ? 1 : n2_launch::KV5ExpandedRows;
                        launch_b(4, wide ? fn_attn_kv_expanded_wide : fn_attn_kv_expanded, (uT + nt - 1) / nt,
                                 64 / (n2_launch::DenseWarps * rows), 1, n2_launch::DenseThreads, 1, 1, args_kv);
                    } else {
                        const bool wide = wide_polaris(T) || (!L.kv_is_nf5 && wide_blackwell(T, true));
                        const int nt = wide ? kv_nt : L.kv_is_nf5 ? KV5_NT : KV4_NT;
                        const int rows = wide && BLACKWELL ? 1 : L.kv_is_nf5 ? n2_launch::KV5Rows : n2_launch::KV4Rows;
                        const auto fn = wide ? fn_attn_kv_batch_wide[L.kv_is_nf5]
                                             : L.kv_is_nf5 ? fn_attn_kv_batch_nf5 : fn_attn_kv_batch_nf4;
                        launch_b(4, fn, (uT + nt - 1) / nt, 64 / (n2_launch::DenseGroups * rows), 1,
                                 n2_launch::DenseThreads, 1, 1, args_kv);
                    }
                }
            }

            // Attention for up to attn_batch tokens at a time. Its buffers from q_ready to o_unrot start at token o. A part ends on a multiple of 16,
            // where the kernel's groups of queries begin.
            const int kvm = (int)kv.mode, kv_row = kv.mode == KV_FP16 ? 512 : kv.mode == KV_Q8 ? 256 : 128;     // floats per token in k_stage
            // The 16-position kernels take packed queries. Three blocks prepare eight heads each.
            const bool packed = !small && kv.mode != KV_FP16;
            const int first_group = q0 ? ((pos_base + q0) & ~15) - pos_base : 0;
            // Rows that are out of VRAM (one-token chunks also find the token's own K/V there, hence >= for them)
            const bool streamed = !L.is_sliding && tail.on() && pos_base + (small && T == 1 ? 1 : 0) > tail.vram_rows;
            if (streamed) tail.before_attention(p / 6, pos_base);
            for (int o = 0, n; o < T; o += n) {
                n = T - o;
                if (n > attn_tokens(C.cap)) n = ((pos_base + o + attn_batch) & ~15) - (pos_base + o);
                if (o < first_group) n = std::min(n, first_group - o);
                const uint32_t un = (uint32_t)n;
                CUdeviceptr ks = at(C.k_stage, o, kv_row), vs = at(C.v_stage, o, kv_row), kss = at(C.k_stage_sc, o, 8), vss = at(C.v_stage_sc, o, 8);
                CUdeviceptr k_raw = at(C.k_raw, o, 1024), v_raw = at(C.v_raw, o, 1024);
                {
                    int is_sl = L.is_sliding ? 1 : 0, pb = pos_base + o, xs = xs_attn;
                    CUdeviceptr q = at(C.q_raw, o, 3072), rel = at(C.rel_raw, o, 384), xn = at(C.x_norm, o, xs);
                    CUdeviceptr qns = L.q_norm_scale, rns = L.rel_norm_scale, rpr = L.rel_proj, sw = L.sink_w;
                    CUdeviceptr kcw = L.k_sconv_w, kdw = L.k_dyn_wp, vcw = L.v_sconv_w, vdw = L.v_dyn_wp;
                    float fqc = qk_clip, frc = rel_clip, feps = eps;
                    void* args[] = { &q, &rel, &k_raw, &v_raw, &xn,
                                     &qns, &rns, &rpr, &sw, &kcw, &kdw, &vcw, &vdw,
                                     &kv.k_sconv, &kv.v_sconv,
                                     &C.q_ready, &C.rel_bias, &C.sink,
                                     &ks, &vs, &kss, &vss,
                                     &is_sl, (void*)&kvm, &pb, &xs, &fqc, &frc, &feps, &dp_arg };
                    launch_b(5, packed ? fn_kv_prep_prompt : fn_kv_prep_chunk, packed ? 19 : 40, un, 1, 128, 1, 1, args);
                    int c1024 = 1024, stride = 1024;
                    void* a_k[] = { &k_raw, &stride, &kv.k_sconv, &c1024, &n };
                    if (!spec) launch_b(5, fn_sconv_state_commit, 4, 1, 1, 256, 1, 1, a_k);
                    void* a_v[] = { &v_raw, &stride, &kv.v_sconv, &c1024, &n };
                    if (!spec) launch_b(5, fn_sconv_state_commit, 4, 1, 1, 256, 1, 1, a_v);
                }
                if (o < first_group) {      // nobody reads what these tokens would find
                    if (kv.mode == KV_FP16 && !spec) store_kv(p, n, o);
                    continue;
                }

                int win = L.is_sliding ? SLIDING_WINDOW : 0;
                int cap = kv.cap;
                int pb = pos_base;
                CUdeviceptr rpr = L.rel_proj;
                if (kv.mode != KV_FP16) {
                    int vram_rows = streamed ? tail.vram_rows : INT_MAX, p_first = 0, q_end = 0;
                    CUdeviceptr tl[4] = { 0, 0, 0, 0 };
                    if (streamed) for (int i = 0; i < 4; ++i) tl[i] = tail.staged(p / 6, i);
                    // The kernels count tokens from the start of the chunk, whose K/V they read from the stage.
                    CUdeviceptr q = at(C.q_ready, -o, packed ? Q_PACK : 3072), rb = at(C.rel_bias, -o, 24 * 1024);
                    CUdeviceptr po = at(C.part_out, -o, 24 * 16 * 128), pm = at(C.part_m, -o, 24 * 16), pl = at(C.part_l, -o, 24 * 16);
                    void* ab[] = { &q, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                                   &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc,
                                   &rb, &rpr, &po, &pm, &pl, &pb, &win, &cap, (void*)&kvm, &p_first, &q_end,
                                   &tl[0], &tl[1], &tl[2], &tl[3], &vram_rows, &dp_arg };
                    if (small && T == 1) {      // the decode kernels; they expect the token's own K/V in place already
                        store_kv(p, 1);
                        void* a_1[] = { &C.q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc, &C.rel_bias, &rpr, &C.part_out, &C.part_m, &C.part_l,
                                        &d_pos, &win, &cap, (void*)&kvm, &tl[0], &tl[1], &tl[2], &tl[3], &vram_rows };
                        if (streamed) {
                            void* ac[] = { &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc, &tl[0], &tl[1], &tl[2], &tl[3], &win, &cap, (void*)&kvm, &pb };
                            launch_b(5, fn_kv_commit_chunk, 8, 1, 1, 128, 1, 1, ac);
                        }
                        launch_b(6, streamed ? fn_gqa_splitk1_tail : fn_gqa_splitk1, 8, 16, 1, 128, 1, 1, a_1);
                    } else if (!small) {
                        p_first = (pos_base + o) & ~15; q_end = pos_base + o + n;
                        CUfunction fn = win ? fn_gqa_batch1_window : kv.mode == KV_Q4 ? fn_gqa_batch1_q4 : fn_gqa_batch1;
                        launch_b(6, fn, 8, 16, (uint32_t)((q_end - p_first + 15) / 16), n2_launch::GqaPromptThreads, 1, 1, ab);
                    } else if (BLACKWELL && kv.mode == KV_Q8 && !streamed) {
                        // One decode block per query and split. The chunk's K/V is still speculative.
                        void* av[] = { &q, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc,
                                       &C.k_stage, &C.v_stage, &C.k_stage_sc, &C.v_stage_sc,
                                       &rb, &rpr, &po, &pm, &pl, &pb, &win, &cap, &dp_arg };
                        launch_b(6, fn_gqa_verify_q8, 8, 16, uT, 128, 1, 1, av);
                    } else {
                        pb = use_dpos ? 0 : pos_base;
                        p_first = pb; q_end = pb + T;
                        launch_b(6, T > 4 ? fn_gqa_batch1_g8 : T > 2 ? fn_gqa_batch1_g4 : fn_gqa_batch1_g2, 8, 16, 1, 96, 1, 1, ab);
                    }
                } else {        // this kernel takes the part for a chunk of its own
                    pb += o;
                    void* a1[] = { &C.q_ready, &kv.k_cache, &kv.v_cache, &kv.k_sc, &kv.v_sc, &ks, &vs, &kss, &vss,
                                   &C.rel_bias, &rpr, &C.part_out, &C.part_m, &C.part_l, &pb, &win, &cap, (void*)&kvm };
                    launch_b(6, fn_gqa_chunk1, 8, 16, un, 128, 1, 1, a1);
                    if (!spec) store_kv(p, n, o);
                }
                CUdeviceptr osg = L.sg_o_in, q3 = L.Q_o_in, og = at(C.og_raw, o, 3072), rot = at(C.o_rot, o, 3072);
                CUdeviceptr oun = L.has_eora ? C.o_unrot : 0;
                // One block per token needs enough rows in this attention batch, including at the end of a chunk.
#ifdef N2_USE_PASCAL_REDUCER256
                if (fn_gqa_reduce_h8q3_256 && packed && un == 128 && attn_batch == 128 && !last_pass &&
                    kv_mode == KV_Q8 && kv.mode == KV_Q8 && !tail.on() && !W.offloaded_moe_layers &&
                    !spec && !snapshot.rows && !rows && reducer_text && (!draft_on || (pos_base + o) % 16 == 0)) {
                    // Partials, sink and optional adapter rows are local to this batch. og and rot already include o.
                    void* a2[] = { &C.part_out, &C.part_m, &C.part_l, &C.sink, &og, &osg, &q3, &oun, &rot };
                    launch_b(6, fn_gqa_reduce_h8q3_256, 1, un, 1, 256, 1, 1, a2);
                } else
#endif
                if (BLACKWELL && un >= 32) {
                    void* a2[] = { &C.part_out, &C.part_m, &C.part_l, &C.sink, &og, &osg, &q3, &oun, &rot };
                    launch_b(6, fn_gqa_reduce_h8q3_prompt, 1, un, 1, 24 * 32, 1, 1, a2);
                } else {
                    void* a2[] = { &C.part_out, &C.part_m, &C.part_l, &C.sink, &og, &osg, &q3, &C.o_mid, &oun, &rot, &d_sync_cnt };
                    launch_b(6, fn_gqa_reduce_h8q3, 24, un, 1, 128, 1, 1, a2);
                }
                if (L.has_eora) eora_b(L.o_eora_B, C.o_unrot, at(C.eora_u, o, 32), 3072, 3072, un);
            }
            if (streamed) tail.after_attention(p / 6, pos_base);
            if (!spec && kv.mode != KV_FP16 && !(small && T == 1)) store_kv(p, T);
            if (snapshot.rows) {
                save_conv(5, C.k_raw, kv.k_sconv, 1024, 0);
                save_conv(5, C.v_raw, kv.v_sconv, 1024, 0);
                // The leading rows of this ring are still intact. Rows to
                // their right are invisible after resume() sets the position.
                if (kv.is_sliding) {
                    const auto end = p + 1 < NUM_PASSES ? passes[p + 1].k_sconv : checkpoint_state + checkpoint_size;
                    d2d(saved(kv.k_cache), kv.k_cache, end - kv.k_cache, "system K/V");
                }
            }

            {
                CUdeviceptr op = L.o_pay, os = L.o_sc;
                CUdeviceptr ea = L.has_eora ? L.o_eora_A : 0;
                CUdeviceptr eu = L.has_eora ? C.eora_u : 0;
                int nq = T - q0;        // o_out starts at token q0. From the fourth on the conv has its inputs there, and only those tokens go on
                CUdeviceptr rot = at(C.o_rot, q0, 3072), out = C.o_out;
                if (eu) eu = at(eu, q0, 32);
                void* args[] = { &op, &os, &rot, &ea, &eu, &out, &nq };
                if (i8) quantize(rot, nq * (3072 / 128), 7);
                const CUfunction* project = i8 ? fn_i8.oproj : fn_oproj;
                const int max_tokens = i8 ? I8_OPROJ_T : OPROJ_T;
                const int blocks = 72 / n2_launch::ORows;
                if (nq > small_t) {
                    if (i8) project_dense_i8(true, nq, args);
                    else project_dense(true, nq, args);
                } else for (int t = 0, n; t < nq; t += n) {       // split at most once when the batch exceeds the largest kernel
                    n = t ? nq - t : nq > max_tokens ? (nq + 1) / 2 : nq;
                    launch_b(7, project[n], blocks, 1, 1, i8 ? 256 : 32 * n2_launch::o_warps(n), 1, 1, args);
                    rot += (uint64_t)n * 3072 * sizeof(float); out += (uint64_t)n * HB; if (eu) eu += (uint64_t)n * 32 * sizeof(float);
                }

                int rep = ((l % 6) == 0) ? 1 : 0;
                CUdeviceptr push_dst = rep ? stack_slot(stack_len) : 0;
                CUdeviceptr pac = L.post_attn_conv;
                int fused0 = 0;
                CUdeviceptr hid = at(C.hidden, q0, H);          // updated in place
                void* a_c[] = { &C.o_out, &pac, &kv.o_sconv, &hid, &push_dst, &rep, &fused0 };
                launch_b(7, fn_sconv_resid_chunk, 9, (uint32_t)nq, 1, 256, 1, 1, a_c);
                int c2304 = 2304, stride = 2304;
                void* a_s[] = { &C.o_out, &stride, &kv.o_sconv, &c2304, &nq };
                if (!spec) launch_b(7, fn_sconv_state_commit, 9, 1, 1, 256, 1, 1, a_s);
                if (snapshot.rows) save_conv(7, C.o_out, kv.o_sconv, H, q0);
                if (rep) stack_len++;
            }

            // Experts, for the tokens from e0 on: all the buffers below start there.
            const int Te = T - e0;
            const uint32_t uTe = (uint32_t)Te;
            const CUdeviceptr stack = at(C.stack, e0, H), resid = at(C.hidden, e0, H);
            if (!has_msg) {
                res_rmsnorm(stack, stack_stride, stack_len, resid, L.ffn_res_q,
                            L.post_attn_norm, L.post_attn_norm, L.post_attn_norm, L.sg_gu, L.Q_gu,
                            C.ffn_norm, C.ffn_rot, 1, HIDDEN, uTe, true);
            } else {
                block_attn_res(stack, stack_stride, stack_len, resid, L.ffn_res_q, 1, C.ffn_mix, uTe);
                msg_gate(L, 3, 1, C.ffn_mix, 0, C.msgs, C.mg_g, C.ffn_gated, uTe);
                CUdeviceptr nw = L.post_attn_norm, sg = L.sg_gu, q9 = L.Q_gu;
                int xs = HIDDEN, os = HIDDEN;
                float feps = eps;
                void* args[] = { &C.ffn_gated, &nw, &nw, &nw, &sg, &q9, &C.ffn_norm, &C.ffn_rot, &xs, &os, &feps };
                launch_b(2, fn_rmsnorm_r51_2304_i8, 1, uTe, 1, 256, 1, 1, args);
            }
            router(L, C.ffn_norm, C.router_scores, C.router_biased, C.top8_ids, C.top8_wts, uTe);
            {
                int iT = Te, ntm = segment_width(Te);
                void* a_g[] = { &C.top8_ids, &iT, &ntm, &C.n_segs, &C.seg_info, &C.seg_entries };
                launch_b(8, fn_moe_group, 1, 1, 1, 256, 1, 1, a_g);
                experts(L, Te, false);
            }
            {
                CUdeviceptr dsg = L.sg_dn, dq9 = L.Q_dn;
                void* args[] = { &C.moe_gu, &dsg, &dq9, &C.moe_dn_rot };
                launch_b(10, fn_swiglu_r51_dn, 8, uTe, 1, 128, 1, 1, args);
            }
            experts(L, Te, true);
            {
                void* a_w[] = { &C.moe_dn, &C.top8_wts, &C.moe_sum };
                launch_b(11, fn_moe_wsum_chunk, 9, uTe, 1, 256, 1, 1, a_w);
                CUdeviceptr pmc = L.post_mlp_conv;
                CUdeviceptr no_push = 0;
                int rep0 = 0;
                int fused1 = 1;
                CUdeviceptr hid = at(C.hidden, e0, H);
                void* a_c[] = { &C.moe_sum, &pmc, &kv.mlp_sconv, &hid, &no_push, &rep0, &fused1 };
                launch_b(11, fn_sconv_resid_chunk, 9, uTe, 1, 256, 1, 1, a_c);
                int c2304 = 2304, iT = Te, stride = 2304;
                void* a_s[] = { &C.moe_sum, &stride, &kv.mlp_sconv, &c2304, &iT };
                if (!spec) launch_b(11, fn_sconv_state_commit, 9, 1, 1, 256, 1, 1, a_s);
                if (snapshot.rows) save_conv(11, C.moe_sum, kv.mlp_sconv, H, e0);
            }
        }

        // The final norm: the drafter's fourth tap, and what the head reads.
        const CUdeviceptr x_norm = tap(3);
        if (first_out < T)
            head_input(at(C.stack, first_out, H), stack_stride, stack_len, at(C.hidden, first_out, H), C.ffn_mix, at(x_norm, first_out, H), at(C.x_rot, first_out, H), (uint32_t)(T - first_out));
        if (!spec && compute_head) lm_head(at(x_norm, T - 1, H), at(C.x_rot, T - 1, H), 1, head_out);       // before the drafter uses x_rot's memory
        if (spec) {
            lm_head(x_norm, C.x_rot, uT, spec_buf.head);
            cu.check(cu.cuMemcpyDtoHAsync_v2(h_argmax_id, spec_buf.head.id, T * sizeof(uint32_t), st), "argmax DtoH");
        }
        };

        if (!can_graph_spec || !gpu.replay(graph_spec[T], [&] { emit_chunk_body(true); C = C0; }))
            emit_chunk_body(false);
        if (rows) *rows = { tap(3), C.x_rot, T };

        auto finish = [&](int n) {      // the first n tokens are final
            for (int o = 0; o < n && first_tap < n; o += chunk_cap)     // the drafter's buffers have room for chunk_cap tokens
                draft.commit(at(C.taps, o, H), C.cap, std::min(chunk_cap, n - o), pos_base + o, std::max(until, pos_base + n));
            pos += n;
            kv_tokens.insert(kv_tokens.end(), toks, toks + n);
            cu.check(cu.cuMemsetD32Async(d_pos, (unsigned int)pos, 1, st), "chunk set d_pos");
            tail.prefetch(pos);
        };
        if (!spec) finish(T);
        if (!spec && !compute_head) return 0;

        if (spec) {
            spec_buf.on_host = false;
            int n = 0;
            do {
                spec_buf.row = n;
                spec_next = spec_pick(n);
                ++n;
            } while (n < T && toks[n] == spec_next);
            C = C0;
            // Fused 2-launch commit for all 48 passes (replaces 48 x 5 = 240 individual kernel launches!)
            int pb = pos_base;
            void* a_kv[] = { &spec_buf.descs, &pb, &n };
            cu.check(cu.cuLaunchKernel(fn_spec_commit_kv, 8, (uint32_t)n, NUM_PASSES, 128, 1, 1, 0, st, a_kv, nullptr), "spec commit kv");
            if (tail.on() && pos_base + n > tail.vram_rows) {
                for (int p = 0; p < NUM_PASSES; ++p) if (!passes[p].is_sliding) {
                    spec_ptrs(p);
                    tail.store(p / 6, pos_base, n, { C.k_stage, C.v_stage, C.k_stage_sc, C.v_stage_sc });
                }
                C = C0;
            }
            void* a_sc[] = { &spec_buf.descs, &n };
            cu.check(cu.cuLaunchKernel(fn_spec_commit_sconv, 26, NUM_PASSES, 1, 256, 1, 1, 0, st, a_sc, nullptr), "spec commit sconv");
            spec_accepted = n;
            finish(n);
            return spec_next;
        }
        return out_logits_cpu ? read_logits(out_logits_cpu) : read_head(nullptr);
    }

private:
    int int8_from = NUM_PASSES;     // first pass that projects in INT8, see int8_count()
    bool int8_bound = false;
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
    float min_conf = 0.5f;
    uint32_t forced = ~0u;                     // only continuation, set by the rules after the previous token
    bool try_gpu = false;                      // plain text with a rare veto, not a tool or schema constraint
    std::function<bool(uint32_t)> allowed;      // rules for the reply (unset = none): may this token come next?
    std::function<void(uint32_t)> chosen;       // told about every token, in order, before `allowed` is asked about the next one

    TokenDecoder(Neutrino2Engine& e, float t, float p, int k, std::mt19937& r, uint32_t stop)
        : eng(e), temp(t), top_p(p), top_k(k), rng(r), stop_tok(stop), logits(Neutrino2Engine::VOCAB) {}

    bool sampling() const { return temp > 1e-4f; }
    bool gpu_sampling() const { return sampling() && (!allowed || try_gpu) && forced == ~0u; }
    float* host_logits() { return sampling() && allowed && !try_gpu && forced == ~0u ? logits.data() : nullptr; }
    // Reads the prompt and returns the first token (or CANCELLED, see prefill()).
    uint32_t start(const std::vector<uint32_t>& prompt, bool reuse_prefix, size_t* reused, const ReadHooks& hooks = {}) {
        const uint32_t t = eng.prefill(prompt, host_logits(), reuse_prefix, reused, hooks);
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
            return pick(eng.forward_1tok(cur, true, host_logits(), !gpu_sampling()));
        }
        uint32_t last = cur;
        ahead.clear(); ahead_i = 0;
        eng.speculate(cur, std::min(max_draft, budget - 1), min_conf, [&](int t) {
            if (t > 0) remember(last);
            return last = pick(gpu_sampling() ? 0 : eng.read_head(host_logits()));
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
        if (forced != ~0u) best = forced;
        else if (gpu_sampling()) {
            auto draw = [&] { return eng.sample_head_gpu(temp, top_p, top_k, recent, rep_penalty, rng, logits); };
            best = !allowed ? draw() : sampler::sample_with_veto(logits, temp, top_p, top_k, rng, allowed, draw,
                                                                  [&](float* out) { eng.read_head(out); });
        } else if (sampling()) best = sampler::sample(logits, temp, top_p, top_k, recent, rep_penalty, rng, allowed);
        else if (allowed && !allowed(best)) {
            eng.read_head(logits.data());
            best = sampler::sample(logits, temp, top_p, top_k, {}, 1.0f, rng, allowed);
        }
        if (chosen) chosen(best);
        return best;
    }
};
