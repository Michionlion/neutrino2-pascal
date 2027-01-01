#pragma once

#ifdef N2_BLACKWELL
constexpr bool BLACKWELL = true;
#else
constexpr bool BLACKWELL = false;
#endif

// The GPU generation the native kernels are built for. The Ampere build (sm_86, RTX 30) is the Blackwell
// source compiled for its own tensor cores: same kernels, launch shapes and host code.
#ifndef N2_TARGET_SM
#define N2_TARGET_SM 120
#endif
constexpr bool AMPERE = BLACKWELL && N2_TARGET_SM < 120;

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
#if !defined(__CUDACC__) && !defined(__HIP__)
constexpr const char* Edition = AMPERE ? "Ampere" : BLACKWELL ? "Blackwell" : POLARIS ? "Polaris" : "Pascal";
#endif
// One 128-thread group for each 64-key split of a short Q8 prefix.
constexpr int GqaDirectKeys = 256;
// Four wavefronts on Polaris halve the number of live prompt heads per lane.
constexpr int GqaPromptThreads = POLARIS ? 256 : 128;
// Eight 32-lane groups per block project 64 gate rows.
constexpr int MSG_GATE_ROWS = POLARIS || BLACKWELL ? 1 : 2;
// Rows per warp in the separate gate projection for short batches.
constexpr int MsgDownRows = BLACKWELL ? 1 : 2;
constexpr int MsgApplyThreads = POLARIS ? 128 : 256;
// Small router projections assign one expert per warp.
#if defined(__CUDACC__) || defined(__HIP__)
__device__
#endif
constexpr int router_warps(int tokens) { return BLACKWELL && tokens == 1 ? 8 : 4; }
// One-token norm + rotation + projection: blocks for the rotation, then blocks for the router or the EoRA rows.
constexpr int NormProjectBlocks = 16;
// int4s per 576 activations in the fused decoder, including one scale and bias record.
// Use enumerators for the Polaris layout so CUDA adds no device globals.
enum : int { DecodeXQ = POLARIS ? 73 : 37 };
// At most eight verification tokens select eight experts each. Splitting
// their runs into pairs on Polaris needs at most 64 segment descriptors.
constexpr int SmallMoE = POLARIS ? 2 : 8;
constexpr int MoETokens = POLARIS ? 16 : BLACKWELL ? 40 : 32;
constexpr int MoEMid = POLARIS ? 8 : BLACKWELL ? 16 : 20;
// Packed sub-block rows. The nine split flags need two rows at eight tokens per row.
constexpr int MoEFlags = 576 / 2, MoEScales = MoEFlags + 2, MoEPack = MoEScales + 1;
// Polaris handles two 32-row tiles in parallel, Pascal in series and Blackwell one at a time.
constexpr int GateUpThreads = POLARIS ? 256 : 128, GateUpTiles = BLACKWELL ? 1 : 2;
constexpr int GateUpBlocks = 72 / GateUpTiles;
// Interleave expert slots after each run of adjacent gate-up blocks.
constexpr int GateUpRun = POLARIS ? 4 : GateUpBlocks;
static_assert(GateUpBlocks % GateUpRun == 0);
// Polaris shares one group across a block. CUDA uses one per warp on the narrow path.
constexpr int DenseWarps = POLARIS ? 8 : 4, DenseThreads = DenseWarps * 32;
enum : int { DenseGroups = POLARIS ? 1 : DenseWarps };
// SM120 trades a fourth resident block for enough registers to accumulate
// complete rows. The smaller row tiles also expose more blocks on short prompts.
constexpr int DenseMinBlocks = BLACKWELL ? 3 : 4;
constexpr int DenseRows = POLARIS || BLACKWELL ? 2 : 3;
// Number of 32-row tiles per block in wide Q and O. Polaris INT8 keeps its 96-row layout.
enum : int { WideRows = 4, I8WideRows = 3 };
// The 32-token tile keeps more blocks resident for short prompts. Longer prompts reuse weights across 64 tokens.
constexpr int WideQKV = 64, WideO = POLARIS ? 64 : BLACKWELL ? 48 : 32;
enum : int { WideStart = WideQKV + WideQKV / 2 + 1 };
constexpr int QTokens = POLARIS ? 32 : BLACKWELL ? 16 : 8, OTokens = POLARIS ? 32 : 10;
constexpr int KV4Rows = POLARIS || BLACKWELL ? 2 : 4, KV5Rows = BLACKWELL ? 1 : 2;
constexpr int KV4Tokens = POLARIS ? 32 : BLACKWELL ? 12 : 7, KV5Tokens = POLARIS ? 32 : BLACKWELL ? 20 : 13;
// Reuse one lossless NF5 expansion across all token tiles of a Blackwell prompt.
constexpr int KV5ExpandedRows = 2, KV5ExpandedTokens = 12, KV5ExpandStart = 64;
constexpr int KV5Groups = (1024 / 32) * (2304 / 64), KV5MatrixBytes = 1024 * 2304 * 2;
// Split each QKV row across warps. Pascal assigns three 384-column
// groups per warp at decode and one at widths 2 through 6. Wider batches
// use four independent warps per block, including T=7 padded to eight.
constexpr int QSplitMax = POLARIS || BLACKWELL ? 8 : 6;
#if defined(__CUDACC__) || defined(__HIP__)
__device__
#endif
constexpr int q_warps(int tokens) { return !POLARIS && !BLACKWELL && tokens == 1 ? 2 : 6; }
// On Polaris, reuse each input tile for 64 output rows in larger batches.
#if defined(__CUDACC__) || defined(__HIP__)
__device__
#endif
constexpr int q_rows(int tokens) { return BLACKWELL || (POLARIS && tokens < 5) ? 1 : 2; }
constexpr int ORows = POLARIS || BLACKWELL ? 1 : 2;
// Blackwell uses one warp per NF4 group for one or two tokens. For
// larger batches, let each warp cover two groups to bound shared memory.
#if defined(__CUDACC__) || defined(__HIP__)
__device__
#endif
constexpr int o_warps(int tokens) { return BLACKWELL ? (tokens <= 2 ? 24 : 12) : 8; }
constexpr int HeadTokens = POLARIS ? 4 : 8;
constexpr int HeadTiles = POLARIS ? 4 : 8, HeadTiles8 = POLARIS ? 4 : 16;
constexpr int DraftRows = POLARIS ? 1 : BLACKWELL ? 2 : 4, DraftWarps = POLARIS || BLACKWELL ? 8 : 4;
// Optional INT8 projections. Pascal uses 12 tokens for Q/O, 13 for K/V.
// Polaris uses 64-token tiles for exact integer products in FP32.
// One token uses a warp per 384 columns. Use enumerators to avoid device globals.
enum : int { I8Rows = 2, I8QRows = 3, I8Tokens = POLARIS ? WideQKV : 12, I8KVTokens = POLARIS ? WideQKV : 13, I8DecodeWarps = 6 };
}

// The Pascal build includes a 256-thread Q8 prompt reducer for SM61.
// Its CUDA entry is guarded by __CUDA_ARCH__ == 610. The host also
// checks the device before binding it because the same Pascal PTX
// can run on newer GPUs, which use the regular reducer.
#if !defined(N2_BLACKWELL) && !defined(N2_POLARIS) && !defined(__HIP__)
#define N2_USE_PASCAL_REDUCER256
#endif
