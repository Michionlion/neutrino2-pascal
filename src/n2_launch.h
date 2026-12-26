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
#if !defined(__CUDACC__) && !defined(__HIP__)
constexpr const char* Edition = BLACKWELL ? "Blackwell" : POLARIS ? "Polaris" : "Pascal";
#endif
// Four wavefronts on Polaris halve the number of live prompt heads per lane.
constexpr int GqaPromptThreads = POLARIS ? 256 : 128;
// Eight 32-lane groups per block project 64 gate rows.
constexpr int MSG_GATE_ROWS = POLARIS ? 1 : 2;
// At most eight verification tokens select eight experts each. Splitting
// their runs into pairs on Polaris needs at most 64 segment descriptors.
constexpr int SmallMoE = POLARIS ? 2 : 8;
constexpr int GateUpTiles = POLARIS ? 1 : 2;  // 32-row tiles per block in the fused decode kernel
constexpr int DenseWarps = POLARIS ? 2 : 4, DenseThreads = DenseWarps * 32;
constexpr int DenseRows = 3;
constexpr int QTokens = POLARIS ? 4 : 8, OTokens = POLARIS ? 4 : 10;
constexpr int KV4Rows = POLARIS ? 2 : 4, KV5Rows = 2;
constexpr int KV4Tokens = POLARIS ? 4 : 7, KV5Tokens = POLARIS ? 4 : 13;
constexpr int QRows = POLARIS ? 1 : 2, QWarps = POLARIS ? 6 : 2;
constexpr int ORows = POLARIS ? 1 : 2;
constexpr int DraftRows = POLARIS ? 1 : 2, DraftWarps = POLARIS ? 8 : 4;
}
