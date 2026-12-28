#pragma once

#ifdef N2_BLACKWELL
constexpr bool BLACKWELL = true;
#else
constexpr bool BLACKWELL = false;
#endif

// Constants shared by the host's launch sites and the two device compilers.
#if defined(N2_POLARIS) || defined(__HIP__)
constexpr bool POLARIS = true;
#else
constexpr bool POLARIS = false;
#endif

// CUDA's second bound specifies blocks per SM. HIP interprets it as waves
// per SIMD, which spills live registers on gfx803. Keep the block size.
#ifdef __HIP__
#define N2_LAUNCH_BOUNDS(threads, ...) __launch_bounds__(threads)
#else
#define N2_LAUNCH_BOUNDS __launch_bounds__
#endif

namespace n2_launch {
#ifdef N2_BLACKWELL
// One row of a cross-request decode. The host sends device addresses, never
// host pointers. The captured graph reads the current membership on each replay.
#if defined(__CUDACC__)
template <class T> using DecodeAddress = T*;
#else
template <class T> using DecodeAddress = unsigned long long;
#endif
struct DecodeRow {
    struct State {
        DecodeAddress<void> k, v;
        DecodeAddress<float> ks, vs, k_conv, v_conv, o_conv, mlp_conv;
    } pass[48];
    DecodeAddress<int> pos;
    DecodeAddress<float> logits, value;
    DecodeAddress<unsigned> id;
};
static_assert(sizeof(DecodeRow) == 8 * (48 * 8 + 4));
#endif
#if !defined(__CUDACC__) && !defined(__HIP__)
constexpr const char* Edition = BLACKWELL ? "Blackwell" : POLARIS ? "Polaris" : "Pascal";
#endif
// One 128-thread group for each 64-key split of a short Q8 prefix.
constexpr int GqaDirectKeys = 256;
// Four wavefronts on Polaris halve the number of live prompt heads per lane.
constexpr int GqaPromptThreads = POLARIS ? 256 : 128;
// Eight 32-lane groups per block project 64 gate rows.
constexpr int MSG_GATE_ROWS = POLARIS || BLACKWELL ? 1 : 2;
constexpr int MsgApplyThreads = POLARIS ? 128 : 256;
// One-token norm + rotation + projection: blocks for the rotation, then blocks for the router or the EoRA rows.
constexpr int NormProjectBlocks = 16;
// At most eight verification tokens select eight experts each. Splitting
// their runs into pairs on Polaris needs at most 64 segment descriptors.
constexpr int SmallMoE = POLARIS ? 2 : 8;
constexpr int MoETokens = POLARIS ? 16 : 32, MoEMid = POLARIS ? 8 : 20;
// Packed sub-block rows. The nine split flags need two rows at eight tokens per row.
constexpr int MoEFlags = 576 / 2, MoEScales = MoEFlags + 2, MoEPack = MoEScales + 1;
// Polaris handles two 32-row tiles in parallel, Pascal in series and Blackwell one at a time.
constexpr int GateUpThreads = POLARIS ? 256 : 128, GateUpTiles = BLACKWELL ? 1 : 2;
constexpr int GateUpBlocks = 72 / GateUpTiles;
// Interleave expert slots after each run of adjacent gate-up blocks.
constexpr int GateUpRun = POLARIS ? 4 : GateUpBlocks;
static_assert(GateUpBlocks % GateUpRun == 0);
constexpr int DenseWarps = POLARIS ? 2 : 4, DenseThreads = DenseWarps * 32;
// SM120 trades a fourth resident block for enough registers to accumulate
// complete rows. The smaller row tiles also expose more blocks on short prompts.
constexpr int DenseMinBlocks = BLACKWELL ? 3 : 4;
constexpr int DenseRows = BLACKWELL ? 2 : 3;
constexpr int WideQKV = 64, WideO = POLARIS ? 64 : 32;
constexpr int QTokens = POLARIS ? 4 : BLACKWELL ? 16 : 8, OTokens = POLARIS ? 4 : 10;
constexpr int KV4Rows = POLARIS || BLACKWELL ? 2 : 4, KV5Rows = BLACKWELL ? 1 : 2;
constexpr int KV4Tokens = POLARIS ? 4 : BLACKWELL ? 12 : 7, KV5Tokens = POLARIS ? 4 : BLACKWELL ? 20 : 13;
// One warp per 384-column group. The original 36 output tiles and 136
// two-warp QKV blocks leave most of a 70-SM GPU idle during decode.
constexpr bool SplitQKV = POLARIS || BLACKWELL;
constexpr int QWarps = SplitQKV ? 6 : 2;
// On Polaris, reuse each input tile for 64 output rows in larger batches.
#if defined(__CUDACC__) || defined(__HIP__)
__device__
#endif
constexpr int q_rows(int tokens) { return !SplitQKV || (POLARIS && tokens >= 5) ? 2 : 1; }
constexpr int ORows = SplitQKV ? 1 : 2;
// Blackwell uses one warp per NF4 group for one or two tokens. For
// larger batches, let each warp cover two groups to bound shared memory.
#if defined(__CUDACC__) || defined(__HIP__)
__device__
#endif
constexpr int o_warps(int tokens) { return BLACKWELL ? (tokens <= 2 ? 24 : 12) : 8; }
constexpr int HeadTokens = POLARIS ? 4 : 8;
constexpr int HeadTiles = POLARIS ? 4 : 8, HeadTiles8 = POLARIS ? 4 : 16;
constexpr int DraftRows = POLARIS ? 1 : 2, DraftWarps = POLARIS ? 8 : 4;
// Optional INT8 attention projections (--int8-passes), Pascal only. Q and O decode a weight once for 16 tokens, K and V for 13.
// One token uses a warp per 384 columns. Enumerators, so that the other targets' modules stay the same.
enum : int { I8Rows = 2, I8Tokens = 16, I8KVTokens = 13, I8DecodeWarps = 6 };
}
