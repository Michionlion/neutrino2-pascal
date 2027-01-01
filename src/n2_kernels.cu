// ============================================================================
// Neutrino-2 Pascal (sm_61) Optimized CUDA Kernels
// Target: NVIDIA GeForce GTX 1060 6GB Mobile (GP106, sm_61, 192 GB/s GDDR5)
//         Also JIT-compatible on Turing/Ampere/Ada/Blackwell via compute_61 PTX
//
// Strict Pascal (sm_61) Hardware Rules Enforced:
//   1. ZERO FP16 arithmetic (Pascal throttles FP16 ALU to 1/64 of FP32).
//      FP16 is used ONLY for storage loads/stores via full-speed cvt.f32.f16.
//   2. Pure FP32 FMA (__fmaf_rn) + Pascal full-speed __dp4a INT8 dot products.
//   3. 4 KB exp_lut_i8 / vocab_lut_i8 cached in __shared__ + __byte_perm rot.
//   4. Coalesced 64/128-bit warp loads across 32 output rows; <= 64 regs/thread.
//   5. Structured lockstep warp shuffles (__shfl_down_sync / __shfl_xor_sync).
// ============================================================================

#include "n2_launch.h"
#ifdef __HIP__
#include "polaris_device.h"
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

// Fast full-speed Pascal conversion intrinsics (NO fp16 arithmetic!)
__device__ __forceinline__ float h2f(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint16_t f2h(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

#endif

__device__ __forceinline__ float warp_sum_all(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, m);
        v = (lane & m) ? (other - v) : (v + other);
    }
    return v;
}
// This thread's output of the FWHT across W warps, after warp_fwht32 in each of them (s: [W][32]).
template <int W>
__device__ __forceinline__ float fwht_across_warps(const float* s, int wid, int lane) {
    float v[W];
    #pragma unroll
    for (int i = 0; i < W; ++i) v[i] = s[i * 32 + lane];
    #pragma unroll
    for (int n = W / 2, b = 1; n >= 1; n >>= 1, b <<= 1)
        #pragma unroll
        for (int i = 0; i < n; ++i) v[i] = (wid & b) ? v[2 * i] - v[2 * i + 1] : v[2 * i] + v[2 * i + 1];
    return v[0];
}
// Causal short convolution of the last four values of a channel (h3 = oldest), before its factor N2_SCONV.
#define N2_SCONV 0.4472135955f      // 1 / sqrt(5)
__device__ __forceinline__ float short_conv(float x, float h1, float h2, float h3, const float* __restrict__ w) {
    return __fmaf_rn(h3, w[0], __fmaf_rn(h2, w[1], __fmaf_rn(h1, w[2], __fmaf_rn(x, w[3], x))));
}
// Expert inputs are quantized once, by the kernel that rotates them: per sub-block of 576 values N2_XQ int4, namely 144 x int8x4, then
// { scale as float, 128 * sum of the quantized values (see trellis_decode), 0, 0 }.
#define N2_XQ 37
// Fused Polaris decode packs (|q2|, |q0|) and (|q3|, |q1|) into two 24-bit operands.
// The upper byte of the first holds signs for the next int4. The bias is 128 * sum(abs(q)).
template <bool PACKED = false>
__device__ __forceinline__ int4 quantize_576(const float4* x, int4* q, int lane) {
    float am = 0.0f;
    #pragma unroll
    for (int i = lane; i < 144; i += 32) {
        const float4 v = x[i];
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m));
    const float inv_s = (am > 1e-12f) ? (127.0f / am) : 0.0f;
#ifdef __HIP__
    uint32_t signs[5] = {};
    uint2 pairs[5];
#endif
    int sum = 0;
    #pragma unroll
    for (int i = lane; i < 144; i += 32) {
        const float4 v = x[i];
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_s))), q1 = max(-127, min(127, __float2int_rn(v.y * inv_s)));
        const int q2 = max(-127, min(127, __float2int_rn(v.z * inv_s))), q3 = max(-127, min(127, __float2int_rn(v.w * inv_s)));
        const uint32_t word = (q0 & 255) | ((q1 & 255) << 8) | ((q2 & 255) << 16) | ((uint32_t)q3 << 24);
#ifdef __HIP__
        if constexpr (PACKED) {
            const uint32_t sign = (word >> 7) & 0x01010101u;
            const uint32_t mag = (word ^ (sign * 255u)) + sign;
            signs[i >> 5] = (sign * 0x08102040u) & 0x78000000u;
            pairs[i >> 5] = make_uint2(__builtin_amdgcn_perm(mag, mag, 0x0c000c02u),
                                       __builtin_amdgcn_perm(mag, mag, 0x0c010c03u));
            sum = __builtin_amdgcn_sad_u8(mag, 0, sum);
        } else
#endif
        {
            reinterpret_cast<uint32_t*>(q)[i] = word;
            sum += q0 + q1 + q2 + q3;
        }
    }
#ifdef __HIP__
    if constexpr (PACKED) {
        // Five strips of 32, 32, 32, 32 and 16 words. At a strip boundary,
        // lanes 0 and 1 supply the first two signs of the next strip (with wrap).
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int i = k * 32 + lane;
            const uint32_t mask = lane < 2 ? signs[k == 4 ? 0 : k + 1] : signs[k];
            const uint32_t next = __shfl_sync(0xffffffffu, mask, (lane + 2) & (k == 4 ? 15 : 31));
            if (i < 144) reinterpret_cast<uint2*>(q)[i] = make_uint2(pairs[k].x | next, pairs[k].y);
        }
    }
#endif
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
    return make_int4(__float_as_int((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f), sum * 128, 0, 0);
}
// Load a quantized sub-block into shared memory. Returns { scale, 128 * sum }.
template <int LANES = 32, int STRIDE = N2_XQ>
__device__ __forceinline__ int4 load_xq(const int4* __restrict__ x, int4* s_xq, int lane) {
    constexpr int count = STRIDE - 1;
    #pragma unroll
    for (int i = lane; i < count; i += LANES) s_xq[i] = __ldg(x + i);
    return __ldg(x + count);
}
#ifdef N2_BLACKWELL
// Loads that are issued before the next barrier. ptxas may postpone an __ldg to its first use, past a barrier or into a
// branch, which turns a batch of requests back into a chain of round trips.
__device__ __forceinline__ uint4 ld_early(const uint4* p) {
    uint4 v;
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %4; ld.global.v4.u32 {%0, %1, %2, %3}, [g]; }"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float ld_early(const float* p) {
    float v;
    asm volatile("{ .reg .u64 g; cvta.to.global.u64 g, %1; ld.global.f32 %0, [g]; }" : "=f"(v) : "l"(p));
    return v;
}
#endif
// Eight fp16 weights times eight inputs, added in column order.
__device__ __forceinline__ float f16_dot8(uint4 w, float4 x0, float4 x1, float a) {
    a = __fmaf_rn(h2f(w.x & 0xFFFFu), x0.x, a); a = __fmaf_rn(h2f(w.x >> 16), x0.y, a);
    a = __fmaf_rn(h2f(w.y & 0xFFFFu), x0.z, a); a = __fmaf_rn(h2f(w.y >> 16), x0.w, a);
    a = __fmaf_rn(h2f(w.z & 0xFFFFu), x1.x, a); a = __fmaf_rn(h2f(w.z >> 16), x1.y, a);
    a = __fmaf_rn(h2f(w.w & 0xFFFFu), x1.z, a); a = __fmaf_rn(h2f(w.w >> 16), x1.w, a);
    return a;
}
// acc[t] += dot products of one fp16 weight row with nt <= NT tokens, over columns c, c + step, ... (8 columns each).
template <int NT>
__device__ __forceinline__ void f16_row_dot(const uint16_t* __restrict__ w, const float* __restrict__ x, size_t stride, int nt,
                                            int c, int step, int n, float* acc) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (; c < n; c += step) {
        const uint4 w8 = __ldg(reinterpret_cast<const uint4*>(w + c));
        const float f[8] = { h2f(w8.x & 0xFFFFu), h2f(w8.x >> 16), h2f(w8.y & 0xFFFFu), h2f(w8.y >> 16),
                             h2f(w8.z & 0xFFFFu), h2f(w8.z >> 16), h2f(w8.w & 0xFFFFu), h2f(w8.w >> 16) };
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= nt) break;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + (size_t)t * stride + c));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + (size_t)t * stride + c + 4));
            float a = acc[t];
            a = __fmaf_rn(f[0], x0.x, a); a = __fmaf_rn(f[1], x0.y, a); a = __fmaf_rn(f[2], x0.z, a); a = __fmaf_rn(f[3], x0.w, a);
            a = __fmaf_rn(f[4], x1.x, a); a = __fmaf_rn(f[5], x1.y, a); a = __fmaf_rn(f[6], x1.z, a); a = __fmaf_rn(f[7], x1.w, a);
            acc[t] = a;
        }
    }
}

// The same for prompt chunks: a warp multiplies R rows with NT tokens, so every load of weights and inputs is used several times. A block walks
// through the columns in steps of 256 and keeps the inputs of one step in shared memory: s_x[t][h * 32 + lane] = columns lane * 8 + h * 4 .. + 3,
// so that a warp reads 512 bytes in a row. Load the weights of a step before staging its inputs: the two waits overlap.
// Every sum adds up in the order of f16_row_dot.
#define N2_F16_NT 4         // tokens per block (engine: F16_NT)
#define N2_F16_R 8          // rows per warp
__device__ __forceinline__ void f16_stage(const float* __restrict__ x, size_t stride, int c, int nt, const float* s_scale, float4 (*s_x)[64]) {
    static_assert(N2_F16_NT * 64 == 256);
    const int t = threadIdx.x >> 6, j = threadIdx.x & 63;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < nt) {
        v = __ldg(reinterpret_cast<const float4*>(x + (size_t)t * stride + c) + (j & 31) * 2 + (j >> 5));
        if (s_scale) { const float s = s_scale[t]; v.x *= s; v.y *= s; v.z *= s; v.w *= s; }
    }
    s_x[t][j] = v;
}
__device__ __forceinline__ void f16_load(const uint16_t* __restrict__ w, int row_stride, int lane, uint4* p) {
    #pragma unroll
    for (int r = 0; r < N2_F16_R; ++r) p[r] = __ldg(reinterpret_cast<const uint4*>(w + r * row_stride) + lane);
}
__device__ __forceinline__ void f16_mul(const uint4* p, const float4 (*s_x)[64], int lane, float (*acc)[N2_F16_NT]) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float4 x[N2_F16_NT];
        #pragma unroll
        for (int t = 0; t < N2_F16_NT; ++t) x[t] = s_x[t][h * 32 + lane];
        #pragma unroll
        for (int r = 0; r < N2_F16_R; ++r) {
            const uint32_t a = h ? p[r].z : p[r].x, b = h ? p[r].w : p[r].y;
            const float f0 = h2f(a & 0xFFFFu), f1 = h2f(a >> 16), f2 = h2f(b & 0xFFFFu), f3 = h2f(b >> 16);
            #pragma unroll
            for (int t = 0; t < N2_F16_NT; ++t)
                acc[r][t] = __fmaf_rn(f3, x[t].w, __fmaf_rn(f2, x[t].z, __fmaf_rn(f1, x[t].y, __fmaf_rn(f0, x[t].x, acc[r][t]))));
        }
    }
}

#ifdef __HIP__
// Fold the output index into the lane in the same 16,8,4,2,1 order
// as warp_sum. Each of the 32 lanes ends with one row of one token.
template<int R, int NT>
__device__ __forceinline__ float f16_reduce(float (&acc)[R][NT], int lane) {
    static_assert(R * NT == 32);
    float v[32];
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int r = 0; r < R; ++r) v[t * R + r] = acc[r][t];
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1) {
        const bool high = (lane & bit) != 0;
        #pragma unroll
        for (int i = 0; i < bit; ++i) {
            const float a = v[i], b = v[i + bit];
            const float other = __shfl_xor_sync(0xffffffffu, high ? a : b, bit);
            v[i] = (high ? other : a) + (high ? b : other);
        }
    }
    return v[0];
}
#endif

__device__ __forceinline__ uint32_t fshl32(uint32_t hi, uint32_t lo, int shift) {
    return (hi << shift) | (lo >> (32 - shift));
}

// Constant-memory NF3 / NF4 / NF5 centroid tables (exact FV51MAC1 IEEE FP16->FP32 values)
__constant__ float c_NF4[16] = {
    -2.732421875f, -2.068359375f, -1.6181640625f, -1.255859375f,
    -0.9423828125f, -0.65673828125f, -0.387939453125f, -0.12841796875f,
     0.12841796875f,  0.387939453125f,  0.65673828125f,  0.9423828125f,
     1.255859375f,  1.6181640625f,  2.068359375f,  2.732421875f
};

__constant__ float c_NF3[8] = {
    -2.15234375f, -1.34375f, -0.755859375f, -0.2451171875f,
     0.2451171875f,  0.755859375f,  1.34375f,  2.15234375f
};

__constant__ float c_NF5[32] = {
    -3.26171875f, -2.69140625f, -2.318359375f, -2.029296875f,
    -1.7880859375f, -1.5771484375f, -1.3876953125f, -1.212890625f,
    -1.0498046875f, -0.8955078125f, -0.748046875f, -0.60546875f,
    -0.46728515625f, -0.331787109375f, -0.1983642578125f, -0.06597900390625f,
     0.06597900390625f,  0.1983642578125f,  0.331787109375f,  0.46728515625f,
     0.60546875f,  0.748046875f,  0.8955078125f,  1.0498046875f,
     1.212890625f,  1.3876953125f,  1.5771484375f,  1.7880859375f,
     2.029296875f,  2.318359375f,  2.69140625f,  3.26171875f
};

// ============================================================================
// 1. Block Attention Residual Mix of S = 2..5 states (stack[0..S-2] + cur)
//    Grid: (n_queries, n_tok, 1), Block: (256, 1, 1)
//    One block per query and token. The states stay in shared memory between the two steps.
// ============================================================================
// Softmax over S states from the eight partial sums of each: lane s has state s. The weight also norms the state.
template <int S>
__device__ __forceinline__ void state_weights(const float (*s_sq)[8], const float (*s_dot)[8], float* s_weight, int lane, float eps) {
    float score = -1e38f, inv_rms = 0.0f;
    if (lane < S) {
        const float sq = s_sq[lane][0] + s_sq[lane][1] + s_sq[lane][2] + s_sq[lane][3]
                       + s_sq[lane][4] + s_sq[lane][5] + s_sq[lane][6] + s_sq[lane][7];
        const float dot = s_dot[lane][0] + s_dot[lane][1] + s_dot[lane][2] + s_dot[lane][3]
                        + s_dot[lane][4] + s_dot[lane][5] + s_dot[lane][6] + s_dot[lane][7];
        inv_rms = rsqrtf(__fmaf_rn(sq, 1.0f / 2304.0f, eps));
        score = dot * inv_rms * (1.0f / 48.0f);
    }
    float mx = score;
    #pragma unroll
    for (int m = 4; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    const float e = expf(score - mx);
    float denom = 0.0f;
    #pragma unroll
    for (int s = 0; s < S; ++s) denom += __shfl_sync(0xFFFFFFFFu, e, s);
    const float inv_d = 1.0f / denom;
    if (lane < S) s_weight[lane] = (e * inv_d) * inv_rms;
}

template <int S>
__device__ __forceinline__ void block_attn_res(
    const float* __restrict__ stack_buf,   // [max_stack, stack_tok_stride]
    const float* __restrict__ cur_buf,     // [n_tok, 2304]
    const float* __restrict__ queries,     // [n_queries, 2304]
    float* __restrict__ out_buf,           // [n_tok, n_queries, 2304]
    int stack_tok_stride,                  // floats from one state to the next
    int n_queries,
    float eps
) {
    const int q = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* qptr = queries + (size_t)q * 2304;

    __shared__ float s_state[S][2304];
    __shared__ float s_sq[S][8];
    __shared__ float s_dot[S][8];
    __shared__ float s_weight[S];

    // Step 1: squared norm of each state and its dot product with the query
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        const float* src = (s == S - 1) ? cur_buf + (size_t)tok * 2304 : stack_buf + ((size_t)s * stack_tok_stride + (size_t)tok * 2304);
        float sum_sq = 0.0f, dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int idx = (b << 8) + tid;
            const float v = __ldg(src + idx);
            s_state[s][idx] = v;
            sum_sq = __fmaf_rn(v, v, sum_sq);
            dot = __fmaf_rn(v, __ldg(qptr + idx), dot);
        }
        sum_sq = warp_sum(sum_sq);
        dot = warp_sum(dot);
        if (lane == 0) { s_sq[s][wid] = sum_sq; s_dot[s][wid] = dot; }
    }
    __syncthreads();

    if (wid == 0) state_weights<S>(s_sq, s_dot, s_weight, lane, eps);
    __syncthreads();

    // Step 3: weighted sum of the normed states
    float* dst = out_buf + ((size_t)tok * n_queries + q) * 2304;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int idx = (b << 8) + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) acc = __fmaf_rn(s_state[s][idx], s_weight[s], acc);
        dst[idx] = acc;
    }
}
#define N2_BLOCK_ATTN_RES(S) \
extern "C" __global__ void n2_block_attn_res_s##S(const float* stack_buf, const float* cur_buf, const float* queries, float* out_buf, \
                                                  int stack_tok_stride, int n_queries, float eps) { \
    block_attn_res<S>(stack_buf, cur_buf, queries, out_buf, stack_tok_stride, n_queries, eps); \
}
N2_BLOCK_ATTN_RES(2)
N2_BLOCK_ATTN_RES(3)
N2_BLOCK_ATTN_RES(4)
N2_BLOCK_ATTN_RES(5)

// ============================================================================
// 2. Loop Message Gate (passes 1 & 2, layers 6..17), n_gates = 3 (Q, K, V in 1 launch!) or 1 (FFN)
//    Stage A: n2_msg_gate_down: Grid (8 / MsgDownRows, n_gates, n_tok), Block (256) -> norms x & msg, 64 rows
//    Stage B: n2_msg_gate_apply_t1/t4/t8 -> fused forget/gain tanh + blend, for 1/4/8 tokens per block
//    Prompt chunks: n2_msg_gate_down_batch, n2_msg_gate_apply_batch
// ============================================================================
extern "C" __global__ void n2_msg_gate_down(
    const float* __restrict__ x_in,
    const float* __restrict__ msg_in,
    const uint16_t* __restrict__ down_w0,
    const uint16_t* __restrict__ down_w1,
    const uint16_t* __restrict__ down_w2,
    float* __restrict__ g_out,        // [n_tok, n_gates, 64]
    int x_is_3stream,                 // 1 if x has 3 distinct streams, 0 if shared single 2304 stream
    int msg_base_idx,                 // 0 for QKV (uses msg[0..2]), 3 for FFN (uses msg[3])
    float eps
) {
    const int g = blockIdx.y;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xp = x_in + (size_t)tok * (x_is_3stream ? 6912 : 2304) + (size_t)(x_is_3stream ? g : 0) * 2304;
    const float* mp = msg_in + ((size_t)tok * 4 + (msg_base_idx + g)) * 2304;
    const uint16_t* dw = (g == 0) ? down_w0 : ((g == 1) ? down_w1 : down_w2);

    __shared__ float s_x[2304];
    __shared__ float s_m[2304];
    __shared__ float s_red_x[8];
    __shared__ float s_red_m[8];
    float sx = 0.0f, sm = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int idx = (b << 8) + tid;
        const float vx = __ldg(xp + idx), vm = __ldg(mp + idx);
        s_x[idx] = vx;
        s_m[idx] = vm;
        sx = __fmaf_rn(vx, vx, sx);
        sm = __fmaf_rn(vm, vm, sm);
    }
    sx = warp_sum(sx);
    sm = warp_sum(sm);
    if (lane == 0) { s_red_x[wid] = sx; s_red_m[wid] = sm; }
    __syncthreads();
    // Blackwell can finish the two norms in every warp and skip the second barrier.
    float inv_x, inv_m;
    if (BLACKWELL || tid == 0) {
        const float tx = s_red_x[0]+s_red_x[1]+s_red_x[2]+s_red_x[3]+s_red_x[4]+s_red_x[5]+s_red_x[6]+s_red_x[7];
        const float tm = s_red_m[0]+s_red_m[1]+s_red_m[2]+s_red_m[3]+s_red_m[4]+s_red_m[5]+s_red_m[6]+s_red_m[7];
        inv_x = rsqrtf(__fmaf_rn(tx, 1.0f / 2304.0f, eps));
        inv_m = rsqrtf(__fmaf_rn(tm, 1.0f / 2304.0f, eps));
        if constexpr (!BLACKWELL) { s_red_x[0] = inv_x; s_red_m[0] = inv_m; }
    }
    if constexpr (!BLACKWELL) {
        __syncthreads();
        inv_x = s_red_x[0];
        inv_m = s_red_m[0];
    }

    constexpr int R = n2_launch::MsgDownRows;
    const int r0 = (blockIdx.x * 8 + wid) * R;
    float acc[R] = {};
#ifdef N2_BLACKWELL
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int c = lane * 8 + j * 256;
#else
    for (int c = lane * 8; c < 2304; c += 256) {
#endif
        const float4 x0 = *reinterpret_cast<const float4*>(s_x + c), x1 = *reinterpret_cast<const float4*>(s_x + c + 4);
        const float4 m0 = *reinterpret_cast<const float4*>(s_m + c), m1 = *reinterpret_cast<const float4*>(s_m + c + 4);
        const float x[8] = { x0.x * inv_x, x0.y * inv_x, x0.z * inv_x, x0.w * inv_x, x1.x * inv_x, x1.y * inv_x, x1.z * inv_x, x1.w * inv_x };
        const float m[8] = { m0.x * inv_m, m0.y * inv_m, m0.z * inv_m, m0.w * inv_m, m1.x * inv_m, m1.y * inv_m, m1.z * inv_m, m1.w * inv_m };
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint16_t* wrow = dw + (size_t)(r0 + i) * 4608;
            const uint4 wx = __ldg(reinterpret_cast<const uint4*>(wrow + c));
            const uint4 wm = __ldg(reinterpret_cast<const uint4*>(wrow + 2304 + c));
            const uint32_t wxs[4] = { wx.x, wx.y, wx.z, wx.w }, wms[4] = { wm.x, wm.y, wm.z, wm.w };
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[i] = __fmaf_rn(h2f((wxs[k >> 1] >> ((k & 1) << 4)) & 0xFFFFu), x[k], acc[i]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[i] = __fmaf_rn(h2f((wms[k >> 1] >> ((k & 1) << 4)) & 0xFFFFu), m[k], acc[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const float sum = warp_sum(acc[i]);
        if (lane == 0) g_out[((size_t)tok * gridDim.y + g) * 64 + r0 + i] = sum;
    }
}

// Fused 1-token Block-AttnRes (x stream S states + message from bank 2 states) + Message Gate Down.
// Grid: (8 / MSG_GATE_ROWS, n_gates, 1), Block: (256, 1, 1). Replicates block_attn_res + msg_gate_down arithmetic bit-for-bit.
template <int S>
__device__ __forceinline__ void msg_gate_prep_down_1tok(
    const float* __restrict__ x_stack,      // [S-1, 2304]
    const float* __restrict__ x_cur,        // [2304]
    const float* __restrict__ x_queries,    // [n_q, 2304]
    const float* __restrict__ bank_buf,     // [2, 2304], or four precomputed messages on Polaris
    const float* __restrict__ msg_queries,  // [4, 2304] (unused on Polaris)
    const uint16_t* __restrict__ down_w0,
    const uint16_t* __restrict__ down_w1,
    const uint16_t* __restrict__ down_w2,
    float* __restrict__ g_out,              // [n_gates, 64]
    float* __restrict__ x_out,              // [n_q, 2304] (written by blockIdx.x == 0)
    float* __restrict__ msg_out,            // [4, 2304] (unused on Polaris)
    int x_is_3stream, int msg_base_idx, float eps
) {
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_x[2304];
    __shared__ float s_m[2304];
    __shared__ float s_sq[S + 2][8];
    __shared__ float s_dot[S + 2][8];
    __shared__ float s_weight[S + 2];
    __shared__ float s_red_x[8];
    __shared__ float s_red_m[8];

    // Polaris already mixed the two bank states for every layer at loop entry.
    constexpr int states = POLARIS ? S : S + 2;
    const int xq = x_is_3stream ? g : 0, mq = msg_base_idx + g;
    auto state = [&](int s) { return s < S - 1 ? x_stack + s * 2304 : s == S - 1 ? x_cur : bank_buf + (s - S) * 2304; };
    float values[S + 2][9];
    float x_query[9], message[9];
    // Load the independent states and queries before starting the first reduction.
    if constexpr (POLARIS) {
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int i = b * 256 + tid;
            x_query[b] = __ldg(x_queries + xq * 2304 + i);
            message[b] = __ldg(bank_buf + mq * 2304 + i);
            #pragma unroll
            for (int s = 0; s < states; ++s) values[s][b] = __ldg(state(s) + i);
        }
    }
    #pragma unroll
    for (int s = 0; s < states; ++s) {
        const float* src = state(s);
        const float* q = s < S ? x_queries + xq * 2304 : msg_queries + mq * 2304;
        float sq = 0.0f, dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int i = b * 256 + tid;
            const float v = POLARIS ? values[s][b] : __ldg(src + i);
            values[s][b] = v;
            sq = __fmaf_rn(v, v, sq);
            dot = __fmaf_rn(v, POLARIS ? x_query[b] : __ldg(q + i), dot);
        }
        sq = warp_sum(sq);
        dot = warp_sum(dot);
        if (lane == 0) { s_sq[s][wid] = sq; s_dot[s][wid] = dot; }
    }
    __syncthreads();
    if (wid < (POLARIS ? 1 : 2)) {
        const int n = wid == 0 ? S : 2, base = wid == 0 ? 0 : S;
        const int s = base + lane;
        float score = -1e38f, inv_rms = 0.0f;
        if (lane < n) {
            const float sq = s_sq[s][0] + s_sq[s][1] + s_sq[s][2] + s_sq[s][3]
                           + s_sq[s][4] + s_sq[s][5] + s_sq[s][6] + s_sq[s][7];
            const float dot = s_dot[s][0] + s_dot[s][1] + s_dot[s][2] + s_dot[s][3]
                            + s_dot[s][4] + s_dot[s][5] + s_dot[s][6] + s_dot[s][7];
            inv_rms = rsqrtf(__fmaf_rn(sq, 1.0f / 2304.0f, eps));
            score = dot * inv_rms * (1.0f / 48.0f);
        }
        float mx = score;
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
        const float e = expf(score - mx);
        float denom = 0.0f;
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const float v = __shfl_sync(0xFFFFFFFFu, e, j);
            if (j < n) denom += v;
        }
        const float inv_d = 1.0f / denom;
        if (lane < n) s_weight[s] = (e * inv_d) * inv_rms;
    }
    __syncthreads();

    float sx = 0.0f, sm = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int i = b * 256 + tid;
        float xv = 0.0f, mv = POLARIS ? message[b] : 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) xv = __fmaf_rn(values[s][b], s_weight[s], xv);
        #pragma unroll
        for (int s = S; s < states; ++s) mv = __fmaf_rn(values[s][b], s_weight[s], mv);
        if (blockIdx.x == 0 && (x_is_3stream || g == 0)) x_out[xq * 2304 + i] = xv;
        if (!POLARIS && blockIdx.x == 0) msg_out[mq * 2304 + i] = mv;
        s_x[i] = xv;
        s_m[i] = mv;
        sx = __fmaf_rn(xv, xv, sx);
        sm = __fmaf_rn(mv, mv, sm);
    }
    sx = warp_sum(sx);
    sm = warp_sum(sm);
    if (lane == 0) { s_red_x[wid] = sx; s_red_m[wid] = sm; }
    __syncthreads();
    const float tx = s_red_x[0]+s_red_x[1]+s_red_x[2]+s_red_x[3]+s_red_x[4]+s_red_x[5]+s_red_x[6]+s_red_x[7];
    const float tm = s_red_m[0]+s_red_m[1]+s_red_m[2]+s_red_m[3]+s_red_m[4]+s_red_m[5]+s_red_m[6]+s_red_m[7];
    const float inv_x = rsqrtf(__fmaf_rn(tx, 1.0f / 2304.0f, eps));
    const float inv_m = rsqrtf(__fmaf_rn(tm, 1.0f / 2304.0f, eps));

    // The gate dot uses the same nine groups of eight values as msg_gate_down.
    const uint16_t* dw = (g == 0) ? down_w0 : ((g == 1) ? down_w1 : down_w2);
    constexpr int R = n2_launch::MSG_GATE_ROWS;
    const int r0 = (blockIdx.x * 8 + wid) * R;
    float acc[R] = {};
#ifdef __HIP__
    #pragma unroll
#endif
    for (int j = 0; j < 9; ++j) {
        const int c = lane * 8 + j * 256;
        const float4 x0 = *reinterpret_cast<const float4*>(s_x + c), x1 = *reinterpret_cast<const float4*>(s_x + c + 4);
        const float4 m0 = *reinterpret_cast<const float4*>(s_m + c), m1 = *reinterpret_cast<const float4*>(s_m + c + 4);
        const float x[8] = { x0.x * inv_x, x0.y * inv_x, x0.z * inv_x, x0.w * inv_x, x1.x * inv_x, x1.y * inv_x, x1.z * inv_x, x1.w * inv_x };
        const float m[8] = { m0.x * inv_m, m0.y * inv_m, m0.z * inv_m, m0.w * inv_m, m1.x * inv_m, m1.y * inv_m, m1.z * inv_m, m1.w * inv_m };
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint16_t* wrow = dw + (size_t)(r0 + i) * 4608;
            const uint4 wx = __ldg(reinterpret_cast<const uint4*>(wrow + c));
            const uint4 wm = __ldg(reinterpret_cast<const uint4*>(wrow + 2304 + c));
            const uint32_t wxs[4] = { wx.x, wx.y, wx.z, wx.w }, wms[4] = { wm.x, wm.y, wm.z, wm.w };
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[i] = __fmaf_rn(h2f((wxs[k >> 1] >> ((k & 1) << 4)) & 0xFFFFu), x[k], acc[i]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[i] = __fmaf_rn(h2f((wms[k >> 1] >> ((k & 1) << 4)) & 0xFFFFu), m[k], acc[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const float sum = warp_sum(acc[i]);
        if (lane == 0) g_out[g * 64 + r0 + i] = sum;
    }
}
#define N2_MSG_GATE_PREP(S) \
extern "C" __global__ void N2_LAUNCH_BOUNDS(256, 3) n2_msg_gate_prep_down_s##S( \
    const float* x_stack, const float* x_cur, const float* x_queries, \
    const float* bank_buf, const float* msg_queries, \
    const uint16_t* down_w0, const uint16_t* down_w1, const uint16_t* down_w2, \
    float* g_out, float* x_out, float* msg_out, int x_is_3stream, int msg_base_idx, float eps) { \
    msg_gate_prep_down_1tok<S>(x_stack, x_cur, x_queries, bank_buf, msg_queries, down_w0, down_w1, down_w2, g_out, x_out, msg_out, x_is_3stream, msg_base_idx, eps); \
}
N2_MSG_GATE_PREP(2)
N2_MSG_GATE_PREP(3)
N2_MSG_GATE_PREP(4)
N2_MSG_GATE_PREP(5)

// The forget and gain weights [2304, 64] are stored for this kernel (tile_rows in fv51_weights.h): 72 tiles of 32 rows, in a
// tile 8 groups of 8 columns, in a group 32 rows x 16 bytes. So one load by a warp reads 512 bytes in a row.
// Grid: (2304 / BLOCK, n_gates, ceil(n_tok / NT)), Block: (BLOCK, 1, 1)
template <int BLOCK, int NT>
__device__ __forceinline__ void msg_gate_apply(
    const float* __restrict__ x_in,
    const float* __restrict__ msg_in,
    const float* __restrict__ g_in,         // [n_tok, n_gates, 64]
    const uint16_t* __restrict__ fw0, const uint16_t* __restrict__ fw1, const uint16_t* __restrict__ fw2,
    const uint16_t* __restrict__ gw0, const uint16_t* __restrict__ gw1, const uint16_t* __restrict__ gw2,
    float* __restrict__ out_buf,
    int x_is_3stream,
    int msg_base_idx,
    int n_tok
) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x * BLOCK + tid;
    const int g = blockIdx.y;
    const int tok0 = blockIdx.z * NT;
    const int nt = (NT == 1) ? 1 : min(NT, n_tok - tok0);

    __shared__ float s_g[NT][64];
    // With one token every lane uses the same gate. Load it into scalar
    // registers before the two dot products on Polaris.
    constexpr bool uniform = POLARIS && NT == 1;
    float gates[64];
    if constexpr (uniform) {
        const float* row_gates = g_in + ((size_t)tok0 * gridDim.y + g) * 64;
        #pragma unroll
        for (int i = 0; i < 64; ++i) gates[i] = __ldg(row_gates + i);
    } else {
        for (int i = tid; i < nt * 64; i += BLOCK)
            s_g[i >> 6][i & 63] = g_in[((size_t)(tok0 + (i >> 6)) * gridDim.y + g) * 64 + (i & 63)];
        __syncthreads();
    }

    const size_t w0 = (size_t)(row >> 5) * 256 + (row & 31);
    const uint4* fwp = reinterpret_cast<const uint4*>((g == 0) ? fw0 : ((g == 1) ? fw1 : fw2)) + w0;
    const uint4* gwp = reinterpret_cast<const uint4*>((g == 0) ? gw0 : ((g == 1) ? gw1 : gw2)) + w0;
    float df[NT], dg[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) df[t] = dg[t] = 0.0f;
    #pragma unroll
    for (int gr = 0; gr < 8; ++gr) {
        const uint4 f = __ldg(fwp + gr * 32), w = __ldg(gwp + gr * 32);
        const float f8[8] = { h2f(f.x & 0xFFFFu), h2f(f.x >> 16), h2f(f.y & 0xFFFFu), h2f(f.y >> 16),
                              h2f(f.z & 0xFFFFu), h2f(f.z >> 16), h2f(f.w & 0xFFFFu), h2f(f.w >> 16) };
        const float g8[8] = { h2f(w.x & 0xFFFFu), h2f(w.x >> 16), h2f(w.y & 0xFFFFu), h2f(w.y >> 16),
                              h2f(w.z & 0xFFFFu), h2f(w.z >> 16), h2f(w.w & 0xFFFFu), h2f(w.w >> 16) };
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= nt) break;
            const float* gate = uniform ? gates : s_g[t];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                df[t] = __fmaf_rn(f8[k], gate[gr * 8 + k], df[t]);
                dg[t] = __fmaf_rn(g8[k], gate[gr * 8 + k], dg[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        const size_t tok = tok0 + t;
        const float* xp = x_in + tok * (x_is_3stream ? 6912 : 2304) + (size_t)(x_is_3stream ? g : 0) * 2304;
        const float* mp = msg_in + (tok * 4 + (msg_base_idx + g)) * 2304;
        out_buf[(tok * gridDim.y + g) * 2304 + row] = __fmaf_rn(1.0f - tanhf(df[t]), xp[row], __fmul_rn(tanhf(dg[t]), mp[row]));
    }
}
#define N2_MSG_GATE_APPLY(NT, BLOCK) \
extern "C" __global__ void n2_msg_gate_apply_t##NT( \
    const float* x_in, const float* msg_in, const float* g_in, const uint16_t* fw0, const uint16_t* fw1, const uint16_t* fw2, \
    const uint16_t* gw0, const uint16_t* gw1, const uint16_t* gw2, float* out_buf, int x_is_3stream, int msg_base_idx, int n_tok) { \
    msg_gate_apply<BLOCK, NT>(x_in, msg_in, g_in, fw0, fw1, fw2, gw0, gw1, gw2, out_buf, x_is_3stream, msg_base_idx, n_tok); \
}
N2_MSG_GATE_APPLY(1, n2_launch::MsgApplyThreads)
N2_MSG_GATE_APPLY(4, 256)
N2_MSG_GATE_APPLY(8, 128)

// Prompt chunks. In both kernels grid z is the gate, so that the blocks of one gate, which share its weights, run together: the weights of three
// gates do not fit in the L2 cache.
// Stage A, same sums as n2_msg_gate_down. Grid: (1, ceil(n_tok / NT), n_gates), Block: (256, 1, 1)
extern "C" __global__ void N2_LAUNCH_BOUNDS(256, 2) n2_msg_gate_down_batch(
    const float* __restrict__ x_in, const float* __restrict__ msg_in,
    const uint16_t* __restrict__ down_w0, const uint16_t* __restrict__ down_w1, const uint16_t* __restrict__ down_w2,
    float* __restrict__ g_out, int x_is_3stream, int msg_base_idx, float eps, int n_tok
) {
    constexpr int NT = N2_F16_NT, R = N2_F16_R;
    __shared__ float4 s_x[2][NT][64];                       // x and message
    __shared__ float s_red[2][NT][8], s_inv[2][NT];
    const int g = blockIdx.z, tok0 = blockIdx.y * NT, nt = min(NT, n_tok - tok0);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const size_t xs = x_is_3stream ? 6912 : 2304;
    const float* in[2] = { x_in + (size_t)tok0 * xs + (size_t)(x_is_3stream ? g : 0) * 2304,
                           msg_in + ((size_t)tok0 * 4 + (msg_base_idx + g)) * 2304 };
    #pragma unroll 2
    for (int k = 0; k < 2 * NT; ++k) {
        if (k >= 2 * nt) break;
        const float* p = in[k & 1] + (size_t)(k >> 1) * ((k & 1) ? 9216 : xs) + tid;
        float sq = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) { const float v = __ldg(p + (b << 8)); sq = __fmaf_rn(v, v, sq); }
        sq = warp_sum(sq);
        if (lane == 0) s_red[k & 1][k >> 1][wid] = sq;
    }
    __syncthreads();
    if (tid < 2 * nt) {
        const float* r = s_red[tid & 1][tid >> 1];
        s_inv[tid & 1][tid >> 1] = rsqrtf(__fmaf_rn(r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7], 1.0f / 2304.0f, eps));
    }
    const uint16_t* w = ((g == 0) ? down_w0 : ((g == 1) ? down_w1 : down_w2)) + (size_t)(wid * R) * 4608;
    float acc[R][NT];
    #pragma unroll
    for (int i = 0; i < R * NT; ++i) acc[i / NT][i % NT] = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < 2304; c += 256) {
        uint4 p[R];
        f16_load(w + c, 4608, lane, p);
        __syncthreads();
        f16_stage(in[0], xs, c, nt, s_inv[0], s_x[0]);
        f16_stage(in[1], 9216, c, nt, s_inv[1], s_x[1]);
        __syncthreads();
        f16_mul(p, s_x[0], lane, acc);
        f16_load(w + 2304 + c, 4608, lane, p);
        f16_mul(p, s_x[1], lane, acc);
    }
#ifdef __HIP__
    const int r = lane % R, t = lane / R;
    const float sum = f16_reduce(acc, lane);
    if (t < nt) g_out[((size_t)(tok0 + t) * gridDim.z + g) * 64 + wid * R + r] = sum;
#else
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum(acc[r][t]);
            if (lane == 0 && t < nt) g_out[((size_t)(tok0 + t) * gridDim.z + g) * 64 + wid * R + r] = sum;
        }
#endif
}

// Stage B, same arithmetic as msg_gate_apply, 8 tokens per block. Grid: (18, ceil(n_tok / 8), n_gates), Block: (128, 1, 1)
extern "C" __global__ void N2_LAUNCH_BOUNDS(128, 4) n2_msg_gate_apply_batch(
    const float* __restrict__ x_in, const float* __restrict__ msg_in, const float* __restrict__ g_in,
    const uint16_t* __restrict__ fw0, const uint16_t* __restrict__ fw1, const uint16_t* __restrict__ fw2,
    const uint16_t* __restrict__ gw0, const uint16_t* __restrict__ gw1, const uint16_t* __restrict__ gw2,
    float* __restrict__ out_buf, int x_is_3stream, int msg_base_idx, int n_tok
) {
    constexpr int NT = 8;
    __shared__ float4 s_g[NT][16];
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x * 128 + tid;
    const int g = blockIdx.z, tok0 = blockIdx.y * NT, nt = min(NT, n_tok - tok0);
    const size_t w0 = (size_t)(row >> 5) * 256 + lane;
    const uint4* wp[2] = { reinterpret_cast<const uint4*>((g == 0) ? fw0 : ((g == 1) ? fw1 : fw2)) + w0,
                           reinterpret_cast<const uint4*>((g == 0) ? gw0 : ((g == 1) ? gw1 : gw2)) + w0 };
    uint4 next[2] = { __ldg(wp[0]), __ldg(wp[1]) };         // the weights of a group of 8 columns are loaded while the one before is in use
    // All eight rows participate in the unrolled dot, including in the tail.
    const int tok = tok0 + min(tid >> 4, nt - 1);
    s_g[tid >> 4][tid & 15] = __ldg(reinterpret_cast<const float4*>(g_in + ((size_t)tok * gridDim.z + g) * 64) + (tid & 15));
    __syncthreads();
    float d[2][NT];                                         // forget, gain
    #pragma unroll
    for (int t = 0; t < NT; ++t) d[0][t] = d[1][t] = 0.0f;
    #pragma unroll 1
    for (int gr = 0; gr < 8; ++gr) {
        const uint4 u[2] = { next[0], next[1] };
        if (gr < 7) { next[0] = __ldg(wp[0] + (gr + 1) * 32); next[1] = __ldg(wp[1] + (gr + 1) * 32); }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float f[2][4];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t a = h ? u[k].z : u[k].x, b = h ? u[k].w : u[k].y;
                f[k][0] = h2f(a & 0xFFFFu); f[k][1] = h2f(a >> 16); f[k][2] = h2f(b & 0xFFFFu); f[k][3] = h2f(b >> 16);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 x = s_g[t][gr * 2 + h];
                #pragma unroll
                for (int k = 0; k < 2; ++k)
                    d[k][t] = __fmaf_rn(f[k][3], x.w, __fmaf_rn(f[k][2], x.z, __fmaf_rn(f[k][1], x.y, __fmaf_rn(f[k][0], x.x, d[k][t]))));
            }
        }
    }
    #pragma unroll
    for (int t0 = 0; t0 < NT; t0 += 4) {                    // four tokens' loads at a time
        if (t0 >= nt) break;
        float xv[4], mv[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const size_t tok = tok0 + min(t0 + t, nt - 1);
            xv[t] = __ldg(x_in + tok * (x_is_3stream ? 6912 : 2304) + (size_t)(x_is_3stream ? g : 0) * 2304 + row);
            mv[t] = __ldg(msg_in + (tok * 4 + (msg_base_idx + g)) * 2304 + row);
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t)
            if (t0 + t < nt)
                out_buf[((size_t)(tok0 + t0 + t) * gridDim.z + g) * 2304 + row] =
                    __fmaf_rn(1.0f - tanhf(d[0][t0 + t]), xv[t], __fmul_rn(tanhf(d[1][t0 + t]), mv[t]));
    }
}

// ============================================================================
// 3. Fused RMSNorm + r51 Rotation (dim 2304 = 9 x 256: signs -> Q9 -> FWHT256)
//    Grid: (n_streams, n_tok, 1), Block: (256, 1, 1)
//    n_streams = 1 (sliding attn, moe gu, lm head) or 3 (full attn q/k/v)
//    Outputs x_norm (FP32) and x_rot: FP32, or quantized for the experts (4 sub-blocks per token, see quantize_576).
// ============================================================================
// Every warp does the first five Hadamard stages. One warp then finishes each
// row, except row eight, which uses the whole block. A split block rotates
// three rows. Quantized group g starts at 576*g = 256*(2*g) + 64*g, so two
// neighbors recompute their boundary row but write disjoint 576-value groups.
template <bool QUANT, bool SPLIT = false, bool PACKED = false>
__device__ __forceinline__ void r51_rotate_2304(const float* vals, const float* Q, float (*buf)[256],
                                                 void* out, size_t offset, int tok, int group = 0) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    constexpr int ROWS = SPLIT ? 3 : 9;
    const int first = SPLIT ? group * (QUANT ? 2 : 3) : 0;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float u = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) u = __fmaf_rn(Q[(first + r) * 9 + b], vals[b], u);
        buf[r][tid] = warp_fwht32(u, lane);
    }
    __syncthreads();
    float* xr = QUANT ? &buf[0][0] : static_cast<float*>(out) + offset + first * 256;
    float last = 0.0f;
    if constexpr (!SPLIT) last = fwht_across_warps<8>(buf[8], wid, lane) * 0.0625f;
    if (!SPLIT || wid < ROWS) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = buf[wid][i * 32 + lane];
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(i & h)) { const float a = v[i], o = v[i + h]; v[i] = a + o; v[i + h] = a - o; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) xr[(wid << 8) + i * 32 + lane] = v[i] * 0.0625f;
    }
    if constexpr (!SPLIT) {
        if (QUANT) __syncthreads();
        xr[(8 << 8) + tid] = last;
    }
    if (QUANT) {
        __syncthreads();
        if (wid < (SPLIT ? 1 : 4)) {
            const int g = SPLIT ? group : wid;
            constexpr int stride = PACKED ? n2_launch::DecodeXQ : N2_XQ;
            int4* dst = static_cast<int4*>(out) + ((size_t)tok * 4 + g) * stride;
            const int4 e = quantize_576<PACKED>(reinterpret_cast<const float4*>(xr) + g * (SPLIT ? 16 : 144), dst, lane);
            if (lane == 0) dst[stride - 1] = e;
        }
    }
}

template <bool QUANT>
__device__ __forceinline__ void rmsnorm_r51_2304(
    const float* __restrict__ x_in,      // [n_tok, x_stride]
    const float* __restrict__ nw0,
    const float* __restrict__ nw1,       // may equal nw0 if n_streams==1
    const float* __restrict__ nw2,
    const float* __restrict__ signs,     // [2304]
    const float* __restrict__ Q9,        // [9, 9]
    float* __restrict__ x_norm_out,      // [n_tok, out_stride] (may be nullptr)
    void* __restrict__ x_rot_out,        // [n_tok, out_stride] FP32 or [n_tok, 4 * N2_XQ] int4
    int x_stride,
    int out_stride,
    float eps
) {
    const int st = blockIdx.x;   // 0, 1, or 2
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xp = x_in + (size_t)tok * x_stride + (size_t)st * 2304;
    const float* nw = (st == 0) ? nw0 : ((st == 1) ? nw1 : nw2);

    __shared__ float s_red[8];
    __shared__ __align__(16) float s_buf[9][256];
    __shared__ float s_Q[81];

    if (tid < 81) s_Q[tid] = Q9[tid];

    float x_vals[9];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        float v = __ldg(xp + (b << 8) + tid);
        x_vals[b] = v;
        sum_sq = __fmaf_rn(v, v, sum_sq);
    }
    float wsum = warp_sum(sum_sq);
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    const float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
    const float inv_rms = rsqrtf(__fmaf_rn(tot, 1.0f / 2304.0f, eps));

    float s_vals[9];
    float* xn_dst = x_norm_out ? (x_norm_out + (size_t)tok * out_stride + (size_t)st * 2304) : nullptr;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = (b << 8) + tid;
        float yn = x_vals[b] * inv_rms * __ldg(nw + idx);
        if (xn_dst) xn_dst[idx] = yn;
        s_vals[b] = yn * __ldg(signs + idx);
    }

    r51_rotate_2304<QUANT>(s_vals, s_Q, s_buf, x_rot_out, (size_t)tok * out_stride + st * 2304, tok);
}
#define N2_RMSNORM(NAME, QUANT) \
extern "C" __global__ void NAME(const float* x_in, const float* nw0, const float* nw1, const float* nw2, const float* signs, const float* Q9, \
                                float* x_norm_out, void* x_rot_out, int x_stride, int out_stride, float eps) { \
    rmsnorm_r51_2304<QUANT>(x_in, nw0, nw1, nw2, signs, Q9, x_norm_out, x_rot_out, x_stride, out_stride, eps); \
}
N2_RMSNORM(n2_rmsnorm_r51_2304, false)
N2_RMSNORM(n2_rmsnorm_r51_2304_i8, true)

// Fused Block Attention Residual Mix (S = 2..5) + RMSNorm + r51 Rotation (+ optional int8 quantize).
// Grid: (n_queries, n_tok, rotation groups), Block: (256, 1, 1).
template <int S, bool QUANT>
__device__ __forceinline__ void res_rmsnorm_r51_2304(
    const float* __restrict__ stack_buf,
    const float* __restrict__ cur_buf,
    const float* __restrict__ queries,
    const float* __restrict__ nw0,
    const float* __restrict__ nw1,
    const float* __restrict__ nw2,
    const float* __restrict__ signs,
    const float* __restrict__ Q9,
    float* __restrict__ x_norm_out,
    void* __restrict__ x_rot_out,
    int stack_tok_stride,
    int out_stride,
    float eps
) {
    const int st = blockIdx.x;   // query / stream 0..2
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* qptr = queries + (size_t)st * 2304;
    const float* nw = (st == 0) ? nw0 : ((st == 1) ? nw1 : nw2);
    float wn[9], sn[9];
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        wn[b] = __ldg(nw + b * 256 + tid);
        sn[b] = __ldg(signs + b * 256 + tid);
    }

    __shared__ __align__(16) float s_state[S][2304];
    __shared__ float s_sq[S][8];
    __shared__ float s_dot[S][8];
    __shared__ float s_weight[S];
    __shared__ float s_Q[81];

    if (tid < 81) s_Q[tid] = Q9[tid];

    #pragma unroll
    for (int s = 0; s < S; ++s) {
        const float* src = (s == S - 1) ? cur_buf + (size_t)tok * 2304 : stack_buf + ((size_t)s * stack_tok_stride + (size_t)tok * 2304);
        float sum_sq = 0.0f, dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int idx = (b << 8) + tid;
            const float v = __ldg(src + idx);
            s_state[s][idx] = v;
            sum_sq = __fmaf_rn(v, v, sum_sq);
            dot = __fmaf_rn(v, __ldg(qptr + idx), dot);
        }
        sum_sq = warp_sum(sum_sq);
        dot = warp_sum(dot);
        if (lane == 0) { s_sq[s][wid] = sum_sq; s_dot[s][wid] = dot; }
    }
    __syncthreads();

    if (wid == 0) state_weights<S>(s_sq, s_dot, s_weight, lane, eps);
    __syncthreads();

    // Weighted sum directly into registers + RMSNorm sum_sq (exact same arithmetic as separate kernels!)
    float x_vals[9];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int idx = (b << 8) + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) acc = __fmaf_rn(s_state[s][idx], s_weight[s], acc);
        x_vals[b] = acc;
        sum_sq = __fmaf_rn(acc, acc, sum_sq);
    }
    float wsum = warp_sum(sum_sq);
    if (lane == 0) s_sq[0][wid] = wsum;
    __syncthreads();
    const float tot = s_sq[0][0]+s_sq[0][1]+s_sq[0][2]+s_sq[0][3]+s_sq[0][4]+s_sq[0][5]+s_sq[0][6]+s_sq[0][7];
    const float inv_rms = rsqrtf(__fmaf_rn(tot, 1.0f / 2304.0f, eps));

    float s_vals[9];
    float* xn_dst = x_norm_out ? (x_norm_out + (size_t)tok * out_stride + (size_t)st * 2304) : nullptr;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int idx = (b << 8) + tid;
        const float yn = x_vals[b] * inv_rms * wn[b];
        if (xn_dst && (!POLARIS || blockIdx.z == 0)) xn_dst[idx] = yn;
        s_vals[b] = yn * sn[b];
    }

    // Reuse s_state[0] (2304 floats = 9 x 256) as s_buf — zero extra shared memory!
    float (*s_buf)[256] = reinterpret_cast<float (*)[256]>(&s_state[0][0]);
    const size_t offset = (size_t)tok * out_stride + st * 2304;
    if (POLARIS && gridDim.z > 1) r51_rotate_2304<QUANT, true>(s_vals, s_Q, s_buf, x_rot_out, offset, tok, blockIdx.z);
    else                          r51_rotate_2304<QUANT>(s_vals, s_Q, s_buf, x_rot_out, offset, tok);
}
#define N2_RES_RMSNORM(S) \
extern "C" __global__ void n2_res_rmsnorm_r51_s##S( \
    const float* stack_buf, const float* cur_buf, const float* queries, \
    const float* nw0, const float* nw1, const float* nw2, const float* signs, const float* Q9, \
    float* x_norm_out, void* x_rot_out, int stack_tok_stride, int out_stride, float eps) { \
    res_rmsnorm_r51_2304<S, false>(stack_buf, cur_buf, queries, nw0, nw1, nw2, signs, Q9, x_norm_out, x_rot_out, stack_tok_stride, out_stride, eps); \
} \
extern "C" __global__ void n2_res_rmsnorm_r51_i8_s##S( \
    const float* stack_buf, const float* cur_buf, const float* queries, \
    const float* nw0, const float* nw1, const float* nw2, const float* signs, const float* Q9, \
    float* x_norm_out, void* x_rot_out, int stack_tok_stride, int out_stride, float eps) { \
    res_rmsnorm_r51_2304<S, true>(stack_buf, cur_buf, queries, nw0, nw1, nw2, signs, Q9, x_norm_out, x_rot_out, stack_tok_stride, out_stride, eps); \
}
N2_RES_RMSNORM(2)
N2_RES_RMSNORM(3)
N2_RES_RMSNORM(4)
N2_RES_RMSNORM(5)

// All threads publish their part of the output before the last block reduces it.
// HIP atomicAdd is relaxed. Acquire the other blocks' writes before reading them.
__device__ __forceinline__ bool last_block(uint32_t* counter, unsigned blocks) {
    __shared__ int last;
#ifdef __HIP__
    __syncthreads();
    if (threadIdx.x == 0)
        last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == blocks - 1;
#else
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == blocks - 1;
#endif
    __syncthreads();
    if (!last) return false;
    if (threadIdx.x == 0) *counter = 0;
    return true;
}

// Fused 1-token msg_gate_apply + rmsnorm_r51_2304(_i8): last-arriving CTA of the 9 per stream runs RMSNorm+r51 in place!
// Eliminates 48 launches/token (24 attn + 24 FFN) and keeps d_gated hot in L2. Grid: (9, ng, 1), Block: (256, 1, 1).
template <bool QUANT>
__device__ __forceinline__ void msg_gate_apply_rmsnorm_t1(
    const float* __restrict__ x_in,
    const float* __restrict__ msg_in,
    const float* __restrict__ g_in,
    const uint16_t* __restrict__ fw0, const uint16_t* __restrict__ fw1, const uint16_t* __restrict__ fw2,
    const uint16_t* __restrict__ gw0, const uint16_t* __restrict__ gw1, const uint16_t* __restrict__ gw2,
    float* __restrict__ out_buf,
    int x_is_3stream, int msg_base_idx,
    const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
    const float* __restrict__ signs, const float* __restrict__ Q9,
    float* __restrict__ x_norm_out, void* __restrict__ x_rot_out,
    int out_stride, float eps,
    uint32_t* __restrict__ done_cnt
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 256 + tid;
    const int g = blockIdx.y;

    // Each wave reads the same 64 values through the scalar cache on Polaris.
    __shared__ float s_g[64];
    if constexpr (!POLARIS) {
        if (tid < 64) s_g[tid] = g_in[g * 64 + tid];
        __syncthreads();
    }

    {
        const size_t w0 = (size_t)(row >> 5) * 256 + (row & 31);
        const uint4* fwp = reinterpret_cast<const uint4*>((g == 0) ? fw0 : ((g == 1) ? fw1 : fw2)) + w0;
        const uint4* gwp = reinterpret_cast<const uint4*>((g == 0) ? gw0 : ((g == 1) ? gw1 : gw2)) + w0;
        const float xp0 = x_in[(size_t)(x_is_3stream ? g : 0) * 2304 + row];
        const float mp0 = msg_in[(size_t)(msg_base_idx + g) * 2304 + row];
        float df = 0.0f, dg = 0.0f;
        #pragma unroll
        for (int gr = 0; gr < 8; ++gr) {
            const uint4 f = __ldg(fwp + gr * 32), w = __ldg(gwp + gr * 32);
            const float f8[8] = { h2f(f.x & 0xFFFFu), h2f(f.x >> 16), h2f(f.y & 0xFFFFu), h2f(f.y >> 16),
                                  h2f(f.z & 0xFFFFu), h2f(f.z >> 16), h2f(f.w & 0xFFFFu), h2f(f.w >> 16) };
            const float g8[8] = { h2f(w.x & 0xFFFFu), h2f(w.x >> 16), h2f(w.y & 0xFFFFu), h2f(w.y >> 16),
                                  h2f(w.z & 0xFFFFu), h2f(w.z >> 16), h2f(w.w & 0xFFFFu), h2f(w.w >> 16) };
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = POLARIS ? g_in[g * 64 + gr * 8 + k] : s_g[gr * 8 + k];
                df = __fmaf_rn(f8[k], gv, df);
                dg = __fmaf_rn(g8[k], gv, dg);
            }
        }
        out_buf[(size_t)g * 2304 + row] = __fmaf_rn(1.0f - tanhf(df), xp0, __fmul_rn(tanhf(dg), mp0));
    }

    if (!last_block(done_cnt + g, 9)) return;

    __shared__ float s_red[8];
    __shared__ __align__(16) float s_buf[9][256];
    __shared__ float s_Q[81];
    if (tid < 81) s_Q[tid] = Q9[tid];

    // Plain L2-coherent loads (never __ldg on same-kernel writes!)
    const float* gp = out_buf + (size_t)g * 2304;
    const float* nw = (g == 0) ? nw0 : ((g == 1) ? nw1 : nw2);
    float wn[9], sn[9];
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        wn[b] = __ldg(nw + b * 256 + tid);
        sn[b] = __ldg(signs + b * 256 + tid);
    }
    float x_vals[9];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const float v = gp[(b << 8) + tid];
        x_vals[b] = v;
        sum_sq = __fmaf_rn(v, v, sum_sq);
    }
    const float wsum = warp_sum(sum_sq);
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    const float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
    const float inv_rms = rsqrtf(__fmaf_rn(tot, 1.0f / 2304.0f, eps));

    float s_vals[9];
    float* xn_dst = x_norm_out ? (x_norm_out + (size_t)g * 2304) : nullptr;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int idx = (b << 8) + tid;
        const float yn = x_vals[b] * inv_rms * wn[b];
        if (xn_dst) xn_dst[idx] = yn;
        s_vals[b] = yn * sn[b];
    }
    r51_rotate_2304<QUANT>(s_vals, s_Q, s_buf, x_rot_out, (size_t)g * 2304, 0);
}
extern "C" __global__ void N2_LAUNCH_BOUNDS(256, 2) n2_msg_gate_apply_rmsnorm_t1(
    const float* x_in, const float* msg_in, const float* g_in,
    const uint16_t* fw0, const uint16_t* fw1, const uint16_t* fw2,
    const uint16_t* gw0, const uint16_t* gw1, const uint16_t* gw2,
    float* out_buf, int x_is_3stream, int msg_base_idx,
    const float* nw0, const float* nw1, const float* nw2, const float* signs, const float* Q9,
    float* x_norm_out, void* x_rot_out, int out_stride, float eps, uint32_t* done_cnt
) {
    msg_gate_apply_rmsnorm_t1<false>(x_in, msg_in, g_in, fw0, fw1, fw2, gw0, gw1, gw2, out_buf, x_is_3stream, msg_base_idx,
                                     nw0, nw1, nw2, signs, Q9, x_norm_out, x_rot_out, out_stride, eps, done_cnt);
}
extern "C" __global__ void N2_LAUNCH_BOUNDS(256, 2) n2_msg_gate_apply_rmsnorm_t1_i8(
    const float* x_in, const float* msg_in, const float* g_in,
    const uint16_t* fw0, const uint16_t* fw1, const uint16_t* fw2,
    const uint16_t* gw0, const uint16_t* gw1, const uint16_t* gw2,
    float* out_buf, int x_is_3stream, int msg_base_idx,
    const float* nw0, const float* nw1, const float* nw2, const float* signs, const float* Q9,
    float* x_norm_out, void* x_rot_out, int out_stride, float eps, uint32_t* done_cnt
) {
    msg_gate_apply_rmsnorm_t1<true>(x_in, msg_in, g_in, fw0, fw1, fw2, gw0, gw1, gw2, out_buf, x_is_3stream, msg_base_idx,
                                    nw0, nw1, nw2, signs, Q9, x_norm_out, x_rot_out, out_stride, eps, done_cnt);
}

// ============================================================================
// 4. EoRA Rank-32 B Projection: u[n_tok, 32] = B_f16[32, D_in] @ x_unrot[n_tok, D_in]
//    Grid: (32, ceil(T / NT), 1), Block: (128, 1, 1)
// ============================================================================
template <int NT>
__device__ __forceinline__ void eora_b(
    const uint16_t* __restrict__ B_w,  // [32, D_in] fp16
    const float* __restrict__ x_in,    // [T, x_stride] fp32
    float* __restrict__ u_out,         // [T, 32] fp32
    int D_in, int x_stride, int T
) {
    const int r = blockIdx.x, tok0 = blockIdx.y * NT, nt = min(NT, T - tok0);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float acc[NT];
    f16_row_dot<NT>(B_w + (size_t)r * D_in, x_in + (size_t)tok0 * x_stride, x_stride, nt, tid * 8, 1024, D_in, acc);
    __shared__ float s_red[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float ws = warp_sum(acc[t]);
        if (lane == 0) s_red[t][wid] = ws;
    }
    __syncthreads();
    if (tid < nt) u_out[(size_t)(tok0 + tid) * 32 + r] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
}
#define N2_EORA_B(NT) \
extern "C" __global__ void n2_eora_b_t##NT(const uint16_t* B_w, const float* x_in, float* u_out, int D_in, int x_stride, int T) { \
    eora_b<NT>(B_w, x_in, u_out, D_in, x_stride, T); \
}
N2_EORA_B(1)
N2_EORA_B(4)

// For long prompts share each input load across eight rows. Keep the same columns per thread and the same four warp sums.
// Grid: (4, ceil(T / 4), 1), Block: (128, 1, 1).
extern "C" __global__ void N2_LAUNCH_BOUNDS(128, 4) n2_eora_b_batch(
    const uint16_t* __restrict__ B, const float* __restrict__ x, float* __restrict__ out, int dim, int stride, int T
) {
    const int row = blockIdx.x * 8, tok = blockIdx.y * 4, nt = min(4, T - tok);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float acc[8][4] = {};
    for (int c = tid * 8; c < dim; c += 1024) {
        float w[8][8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint4 b = __ldg(reinterpret_cast<const uint4*>(B + (row + r) * dim + c));
            w[r][0] = h2f(b.x); w[r][1] = h2f(b.x >> 16); w[r][2] = h2f(b.y); w[r][3] = h2f(b.y >> 16);
            w[r][4] = h2f(b.z); w[r][5] = h2f(b.z >> 16); w[r][6] = h2f(b.w); w[r][7] = h2f(b.w >> 16);
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float4* p = reinterpret_cast<const float4*>(x + (tok + min(t, nt - 1)) * stride + c);
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                const float4 a = __ldg(p + j / 4);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float v = acc[r][t];
                    v = __fmaf_rn(w[r][j], a.x, v);     v = __fmaf_rn(w[r][j + 1], a.y, v);
                    v = __fmaf_rn(w[r][j + 2], a.z, v); v = __fmaf_rn(w[r][j + 3], a.w, v);
                    acc[r][t] = v;
                }
            }
        }
    }
    __shared__ float red[32][4];
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float ws = warp_sum(acc[r][t]);
            if (!lane) red[t * 8 + r][wid] = ws;
        }
    __syncthreads();
    if (tid < nt * 8)
        out[(tok + tid / 8) * 32 + row + tid % 8] = red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3];
}

// Q4 stores each 32-value group's scale as an 8-bit float (4-bit exponent, 4-bit mantissa, 2^-10 .. 2^6), so a value costs 4.25 bits
// instead of the 5 it takes with a 32-bit scale. The 4-bit codes are computed from the rounded scale.
#define N2_SC8_BIAS ((127 - 10) << 4)
__device__ __forceinline__ float sc8_decode(uint32_t c) { return __int_as_float((int)((c << 19) + ((uint32_t)N2_SC8_BIAS << 19))); }
__device__ __forceinline__ uint32_t sc8_encode(float s) { return (uint32_t)max(0, min(255, ((__float_as_int(s) + 0x40000) >> 19) - N2_SC8_BIAS)); }
__device__ __forceinline__ float sc8_load(const float* __restrict__ sc, size_t row, int group) {
    return sc8_decode((uint32_t)__ldg(reinterpret_cast<const uint8_t*>(sc) + row * 4 + group));
}

// ============================================================================
// 7. Q/REL/SINK Prep + K/V Short-Conv (static or dynamic) + L2-Clip/V-Norm + KV Store
//    Supports KV modes: 0 = FP16, 1 = Q8_0 (int8 + fp32 scale per head-tok), 2 = Q4_0 (int4 + 8-bit float scale per 32)
//    Note: Runs sequentially per token for short-conv state update (or single token B=1).
//    Grid: (40, 1, 1), Block: (128, 1, 1)
//      block 0..23  : Q head h (clip + log_scale), REL head h (clip + log_scale + bias[1024]), SINK head h
//      block 24..31 : K kv_head kh (sconv + clip + KV store)
//      block 32..39 : V kv_head vh (sconv + rmsnorm + KV store)
// ============================================================================
extern "C" __global__ void n2_kv_qkv_prep_1tok(
    const float* __restrict__ q_raw,         // [3072]
    const float* __restrict__ rel_raw,       // [384]
    const float* __restrict__ k_raw,         // [1024]
    const float* __restrict__ v_raw,         // [1024]
    const float* __restrict__ x_norm,        // [2304] (sliding) or [6912] (full: q, k, v)
    const float* __restrict__ q_scale,       // [24, 128]
    const float* __restrict__ rel_scale,     // [24, 16]
    const float* __restrict__ rel_proj,      // [1024, 16], used by the attention (see rel_dot16)
    const float* __restrict__ sink_w,        // [24, 2304]
    const float* __restrict__ k_conv_w,      // [1024, 4] (sliding) or [4, 1024] (full static)
    const float* __restrict__ k_dyn_wp,      // [32, 2304] (full only)
    const float* __restrict__ v_conv_w,      // [1024, 4] (sliding) or [4, 1024] (full static)
    const float* __restrict__ v_dyn_wp,      // [32, 2304] (full only)
    float* __restrict__ k_sconv_st,          // [1024, 3]
    float* __restrict__ v_sconv_st,          // [1024, 3]
    float* __restrict__ q_ready,             // [24, 128]
    float* __restrict__ rel_bias_out,        // [24, 1024]
    float* __restrict__ sink_out,            // [24]
    void* __restrict__ k_cache,              // [cap, 8, 128] fp16 or int8 or uint8(64)
    void* __restrict__ v_cache,              // [cap, 8, 128] fp16 or int8 or uint8(64)
    float* __restrict__ k_cache_sc,          // [cap, 8] (for Q8/Q4)
    float* __restrict__ v_cache_sc,          // [cap, 8] (for Q8/Q4)
    int is_sliding,
    int kv_mode,                             // 0=fp16, 1=q8, 2=q4
    const int* __restrict__ d_pos_ptr,       // device-side pos (CUDA Graph compatible!)
    float qk_clip,
    float rel_clip,
    float eps
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];

    if (bid < 24) {
        // ---- Q head h = bid ----
        int h = bid;
        int idx = (h << 7) + tid;
        float qv = q_raw[idx] * __ldg(q_scale + idx);

        // ---- SINK head h: dot(x_norm[0..2303], sink_w[h, 0..2303]) ----
        const float* sw = sink_w + (size_t)h * 2304;
        float sacc = 0.0f;
        #pragma unroll 5
        for (int c = tid * 4; c < 2304; c += 512) {
            float4 xv = *reinterpret_cast<const float4*>(x_norm + c);
            float4 wv = *reinterpret_cast<const float4*>(sw + c);
            sacc = __fmaf_rn(xv.x, wv.x, sacc);
            sacc = __fmaf_rn(xv.y, wv.y, sacc);
            sacc = __fmaf_rn(xv.z, wv.z, sacc);
            sacc = __fmaf_rn(xv.w, wv.w, sacc);
        }
        // The query norm and the sink dot share a single block barrier.
        float swsum = warp_sum(sacc);
        float qsq = warp_sum(qv * qv);
        __shared__ float s_sink[4];
        if (lane == 0) { s_red[wid] = qsq; s_sink[wid] = swsum; }
        __syncthreads();
        if (tid == 0) sink_out[h] = s_sink[0] + s_sink[1] + s_sink[2] + s_sink[3];

        float log_scale = 1.0f;
        if (!is_sliding) {
            const float ratio = (float)(*d_pos_ptr + 1) * (1.0f / 8192.0f);
            if (ratio > 1.0f) log_scale = __fmaf_rn(0.1f, logf(ratio), 1.0f);
        }
        float qnorm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        float qf = fminf(1.0f, qk_clip / (qnorm + eps)) * log_scale;
        q_ready[idx] = qv * qf;

        // ---- REL head h (store 16-dim clipped+scaled state; dot against L2-resident rel_proj_T[1024, 16] on the fly in softmax!) ----
        if (tid < 16) {
            float rv = rel_raw[(h << 4) + tid] * __ldg(rel_scale + (h << 4) + tid);
            float rsq = rv * rv;
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 8);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 4);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 2);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 1);
            float rf = fminf(1.0f, rel_clip / (sqrtf(rsq) + eps)) * log_scale;
            rel_bias_out[(size_t)h * 16 + tid] = rv * rf;
        }
        return;
    }

    // ---- K (bid 24..31) or V (bid 32..39) ----
    const int is_v = (bid >= 32) ? 1 : 0;
    const int kh = is_v ? (bid - 32) : (bid - 24);
    const int ch = (kh << 7) + tid;

    float* st_ptr = (is_v ? v_sconv_st : k_sconv_st) + ch * 3;
    float x0 = (is_v ? v_raw : k_raw)[ch];
    float h3 = st_ptr[0]; // t-3
    float h2 = st_ptr[1]; // t-2
    float h1 = st_ptr[2]; // t-1
    st_ptr[0] = h2;
    st_ptr[1] = h1;
    st_ptr[2] = x0;

    float conv_val = 0.0f;
    if (is_sliding) {
        conv_val = __fmul_rn(short_conv(x0, h1, h2, h3, (is_v ? v_conv_w : k_conv_w) + (ch << 2)), N2_SCONV);
    } else {
        // Dynamic short conv: static_weight[lag, ch] + dot(weight_proj[kh*4 + lag], x_norm_{k,v})
        const float* xn_kv = x_norm + (is_v ? 4608 : 2304);
        const float* wp = (is_v ? v_dyn_wp : k_dyn_wp) + (size_t)(kh * 4) * 2304;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 5
        for (int c = tid * 4; c < 2304; c += 512) {
            float4 xv = *reinterpret_cast<const float4*>(xn_kv + c);
            float4 w0 = *reinterpret_cast<const float4*>(wp + c);
            float4 w1 = *reinterpret_cast<const float4*>(wp + 2304 + c);
            float4 w2 = *reinterpret_cast<const float4*>(wp + 4608 + c);
            float4 w3 = *reinterpret_cast<const float4*>(wp + 6912 + c);
            d0 = __fmaf_rn(xv.x, w0.x, __fmaf_rn(xv.y, w0.y, __fmaf_rn(xv.z, w0.z, __fmaf_rn(xv.w, w0.w, d0))));
            d1 = __fmaf_rn(xv.x, w1.x, __fmaf_rn(xv.y, w1.y, __fmaf_rn(xv.z, w1.z, __fmaf_rn(xv.w, w1.w, d1))));
            d2 = __fmaf_rn(xv.x, w2.x, __fmaf_rn(xv.y, w2.y, __fmaf_rn(xv.z, w2.z, __fmaf_rn(xv.w, w2.w, d2))));
            d3 = __fmaf_rn(xv.x, w3.x, __fmaf_rn(xv.y, w3.y, __fmaf_rn(xv.z, w3.z, __fmaf_rn(xv.w, w3.w, d3))));
        }
        __shared__ float s_dp[4][4];
        float wd0 = warp_sum(d0), wd1 = warp_sum(d1), wd2 = warp_sum(d2), wd3 = warp_sum(d3);
        if (lane == 0) {
            s_dp[wid][0] = wd0; s_dp[wid][1] = wd1; s_dp[wid][2] = wd2; s_dp[wid][3] = wd3;
        }
        __syncthreads();
        float dyn0 = s_dp[0][0] + s_dp[1][0] + s_dp[2][0] + s_dp[3][0];
        float dyn1 = s_dp[0][1] + s_dp[1][1] + s_dp[2][1] + s_dp[3][1];
        float dyn2 = s_dp[0][2] + s_dp[1][2] + s_dp[2][2] + s_dp[3][2];
        float dyn3 = s_dp[0][3] + s_dp[1][3] + s_dp[2][3] + s_dp[3][3];

        const float* sw = (is_v ? v_conv_w : k_conv_w);
        float t0 = sw[ch]        + dyn0;
        float t1 = sw[ch + 1024] + dyn1;
        float t2 = sw[ch + 2048] + dyn2;
        float t3 = sw[ch + 3072] + dyn3;
        float acc = __fmaf_rn(h3, t3, x0);
        acc = __fmaf_rn(h2, t2, acc);
        acc = __fmaf_rn(h1, t1, acc);
        acc = __fmaf_rn(x0, t0, acc);
        conv_val = acc * (1.0f / 3.0f);
    }

    // L2-clip for K, unweighted RMSNorm for V
    float sq = warp_sum(conv_val * conv_val);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    float tot_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float final_v;
    if (!is_v) {
        float fac = fminf(1.0f, qk_clip / (sqrtf(tot_sq) + eps));
        final_v = conv_val * fac;
    } else {
        final_v = conv_val * rsqrtf(__fmaf_rn(tot_sq, 1.0f / 128.0f, eps));
    }

    // Store to KV cache at [kv_slot, kh, tid]
    const int pos = *d_pos_ptr;
    const int kv_slot = is_sliding ? (pos & 1023) : pos;
    size_t row_idx = (size_t)kv_slot * 8 + kh;
    if (kv_mode == 0) {
        // FP16 storage
        uint16_t* dst = reinterpret_cast<uint16_t*>(is_v ? v_cache : k_cache) + row_idx * 128;
        dst[tid] = f2h(final_v);
    } else if (kv_mode == 1) {
        // Q8_0 symmetric per-head-token (int8 + fp32 scale)
        float amax = fabsf(final_v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        __shared__ float s_amax[4];
        if (lane == 0) s_amax[wid] = amax;
        __syncthreads();
        float gmax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        float scale = (gmax > 1e-12f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
        float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
        int q = __float2int_rn(final_v * inv_s);
        q = max(-127, min(127, q));
        int8_t* dst = reinterpret_cast<int8_t*>(is_v ? v_cache : k_cache) + row_idx * 128;
        dst[tid] = (int8_t)q;
        if (tid == 0) (is_v ? v_cache_sc : k_cache_sc)[row_idx] = scale;
    } else {
        // Q4_0 per-32-group symmetric (4 scales per 128-dim head: wid = tid >> 5 is the group 0..3!)
        // Zero cross-warp sync needed, +5 dB SNR over per-128 Q4!
        float amax = fabsf(final_v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint32_t sc = sc8_encode(amax * (1.0f / 7.0f));
        const float inv_s = 1.0f / sc8_decode(sc);
        int q = __float2int_rn(final_v * inv_s);
        q = max(-7, min(7, q)) + 8; // bias to [1..15]
        __shared__ uint8_t s_q4[128];
        s_q4[tid] = (uint8_t)q;
        __syncthreads();
        if (tid < 64) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? v_cache : k_cache) + row_idx * 64;
            dst[tid] = (uint8_t)((s_q4[tid * 2] & 15u) | ((s_q4[tid * 2 + 1] & 15u) << 4));
        }
        if (lane == 0) reinterpret_cast<uint8_t*>(is_v ? v_cache_sc : k_cache_sc)[row_idx * 4 + wid] = (uint8_t)sc;
    }
}

// ============================================================================
// 8. 3:1 GQA-Shared Split-K FlashDecoding Attention (Stage 1 + Stage 2 Reduce/OGate/FWHT128)
//    Stage 1: Grid (8 KV heads, 16 splits, 1), Block (128, 1, 1) -> 128 blocks!
//      - Reads each K[t, kh] and V[t, kh] ONCE for all 3 Q heads -> 3x LESS KV BANDWIDTH!
//      - Parallelizes sequence length 16x across SMs -> keeps pos=2048..32768 near full speed!
//      - 100% CUDA-Graph compatible (reads *d_pos_ptr, skips inactive splits in <20 ns).
//    Stage 2: Grid (24 Q heads, 1, 1), Block (128, 1, 1)
//      - Exact log-sum-exp combine of 16 splits + sink logit + sigmoid(ogate) + o_signs + FWHT128.
// ============================================================================
// A float has unit spacing from 2^23 to 2^24. Build the biased value in that range to avoid Pascal's I2F.
// The dot products fit comfortably on either side of 1.5 * 2^23 (128 * 127 * 127 < 2^22).
__device__ __forceinline__ float i2f_magic(int32_t dot) {
#ifdef __HIP__
    return (float)dot;
#else
    return __fsub_rn(__int_as_float(0x4B400000 + dot), 12582912.0f);
#endif
}

// Put signed byte i, biased by 128, in the low byte of 2^23.
__device__ __forceinline__ float i8_byte_to_f32(uint32_t w, int i) {
#ifdef __HIP__
    return (float)(int8_t)(w >> (i * 8));
#else
    const uint32_t bits = __byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7650u | i);
    return __fsub_rn(__uint_as_float(bits), 8388736.0f);
#endif
}

// One warp packs a query head, four adjacent dimensions per lane.
__device__ __forceinline__ void gqa_quantize_q(float4 v, int lane, int4* q, float* scale) {
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m));
    const float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    const int a = max(-127, min(127, __float2int_rn(v.x * inv))), b = max(-127, min(127, __float2int_rn(v.y * inv)));
    const int c = max(-127, min(127, __float2int_rn(v.z * inv))), d = max(-127, min(127, __float2int_rn(v.w * inv)));
    reinterpret_cast<uint32_t*>(q)[lane] = (a & 255u) | ((b & 255u) << 8) | ((c & 255u) << 16) | ((uint32_t)d << 24);
    if (lane == 0) *scale = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1.0f;
}

// Exact 16-dim relative bias dot(rel_states[head, 0..15], rel_proj_T[dist, 0..15]) in r = 0..15 order (0-ULP bit-identical!).
__device__ __forceinline__ float rel_dot16(const float4* __restrict__ rs_h, const float4* __restrict__ rel_proj_T, int dist) {
    const float4* rp = rel_proj_T + (size_t)dist * 4;
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 s = __ldg(rs_h + g), p = __ldg(rp + g);
        acc = __fmaf_rn(s.x, p.x, acc);
        acc = __fmaf_rn(s.y, p.y, acc);
        acc = __fmaf_rn(s.z, p.z, acc);
        acc = __fmaf_rn(s.w, p.w, acc);
    }
    return acc;
}

// A warp handles one head. Sum each half of the 64-key tile separately, just as in decode.
__device__ __forceinline__ float gqa_softmax(float* p, int lane, int n, float& m, float& l,
                                             const float* rel_states, const float* rel_proj_T, int head, int dist, bool chunk = false) {
    float a = lane < n ? p[lane] : -1e30f;
    float b = lane + 32 < n ? p[lane + 32] : -1e30f;
    // Bias covers only the nearest 1024 keys. Compute on the fly from 16-dim rel_states and L2-resident 64 KB rel_proj_T.
    if (n > 0 && dist < 1024 + 63) {
        const float4* rs_h = reinterpret_cast<const float4*>(rel_states) + (size_t)head * 4;
        const float4* rp_T = reinterpret_cast<const float4*>(rel_proj_T);
        if (lane < n && (uint32_t)(dist - lane) < 1024) a += rel_dot16(rs_h, rp_T, dist - lane);
        if (lane + 32 < n && (uint32_t)(dist - lane - 32) < 1024) b += rel_dot16(rs_h, rp_T, dist - lane - 32);
    }
    auto maximum = [](float v) {
        #pragma unroll
        for (int k = 16; k >= 1; k >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, k));
        return v;
    };
    // Match the FP16 chunk kernel's signed zero when a key has no bias,
    // and combine the two half maxima in the same order.
    if (chunk && dist - lane >= 1024) a += 0.0f;
    if (chunk && dist - lane - 32 >= 1024) b += 0.0f;
    const float wm = chunk ? fmaxf(maximum(a), maximum(b)) : maximum(fmaxf(a, b));
    const float tile_max = fmaxf(m, wm);
    const float rescale = l > 0.0f ? expf(m - tile_max) : 0.0f;
    const float e0 = lane < n ? expf(a - tile_max) : 0.0f;
    const float e1 = lane + 32 < n ? expf(b - tile_max) : 0.0f;
    p[lane] = e0;
    p[lane + 32] = e1;
    l = __fmaf_rn(l, rescale, warp_sum_all(e0) + warp_sum_all(e1));
    m = tile_max;
    return rescale;
}

#ifdef __HIP__
// Interleave the low and high nibbles, then subtract eight per byte without borrowing across bytes.
template <uint32_t SEL>
__device__ __forceinline__ int32_t gqa_unpack_word(uint32_t x) {
    const uint32_t n = __builtin_amdgcn_perm(x >> 4, x, SEL) & 0x0F0F0F0Fu;
    return (int32_t)(((n | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
}

__device__ __forceinline__ int4 gqa_unpack_q4(uint2 p) {
    return make_int4(gqa_unpack_word<0x05010400u>(p.x), gqa_unpack_word<0x07030602u>(p.x),
                     gqa_unpack_word<0x05010400u>(p.y), gqa_unpack_word<0x07030602u>(p.y));
}

// A lane reuses each byte across the opposite tile dimension. All integer sums fit in FP32
// (at most 128 * 128 * 128). Contract only this dot so Polaris can use full-rate V_MAC_F32.
template <int M, int N>
__device__ __forceinline__ void gqa_dot16(const int4 (&a)[M], const int4 (&b)[N], float (&dot)[M][N]) {
    #pragma unroll
    for (int z = 0; z < 16; ++z) {
        #pragma clang fp contract(fast)
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float x = (float)reinterpret_cast<const int8_t*>(&b[j])[z];
            #pragma unroll
            for (int i = 0; i < M; ++i) dot[i][j] += x * (float)reinterpret_cast<const int8_t*>(&a[i])[z];
        }
    }
}

// DPP row shifts stay within each aligned group of eight for the lanes that consume the result.
template <int D>
__device__ __forceinline__ float gqa_add_down(float x) {
    return x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x100 + D, 15, 15, true));
}
#endif

// Keep the same accumulation order and rounding for decode, verification and prefill.
// Separate FP32 multiply and add lower to full-speed V_MAC_F32 on Polaris.
__device__ __forceinline__ float native_mac(float a, float b, float acc) {
#ifdef __HIP__
    return __fadd_rn(__fmul_rn(a, b), acc);
#else
    return __fmaf_rn(a, b, acc);
#endif
}

#ifdef N2_BLACKWELL
// Q8 decode on Blackwell. Dense weights and experts evict the KV cache from L2 between tokens, so waiting for one group of
// rows at a time costs a DRAM round trip per group. Request a tile's K, V, scales and relative projections together, stage
// them in shared memory, and request the next tile before this one is summed. Every FP32 operation and its order match the
// generic path below (and the prompt kernels).
template <bool TAIL, bool STAGED = false>
__device__ __forceinline__ void gqa_splitk_stage1_q8(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc,
    const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    int pos, int s_beg, int s_end, int window, int kv_cap,
    const void* __restrict__ k_tail, const void* __restrict__ v_tail,
    const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows
) {
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int d = lane & 7;                 // eight lanes hold a row, 16 dimensions each
    const float inv_sqrt_d = 0.08838834764831845f;

    __shared__ int4 s_q[3][8];
    __shared__ float s_qsc[3], s_rs[3];
    __shared__ int4 s_v[64][8];
    __shared__ float4 s_rp[64][4];
    __shared__ float4 s_pv[64];             // x, y, z: scores, then probabilities, of the three heads. w: scale of V.

    int4 k[4], v[4];
    float ks[4], vs[4];
    float4 rp[2];
    // Rows past the end of a partial tile repeat its last one. The softmax and the sum over V skip them.
    auto fetch = [&](int t0) {
        const int last = min(64, s_end - t0) - 1;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int t = t0 + min((tid >> 3) + r * 16, last);
            // A streamed tail uses absolute positions. A speculative tail starts at row zero.
            const bool tl = (TAIL || STAGED) && t >= vram_rows;
            const int slot = STAGED && tl ? t - vram_rows : window > 0 ? t & (kv_cap - 1) : t;
            const size_t row = (size_t)slot * 8 + kh;
            k[r] = __ldg(reinterpret_cast<const int4*>(tl ? k_tail : k_cache) + row * 8 + d);
            v[r] = __ldg(reinterpret_cast<const int4*>(tl ? v_tail : v_cache) + row * 8 + d);
            ks[r] = __ldg((tl ? k_tail_sc : k_cache_sc) + row);
            vs[r] = __ldg((tl ? v_tail_sc : v_cache_sc) + row);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int dist = min(pos - t0 - min((tid >> 2) + r * 32, last), 1023);      // farther keys have no bias
            rp[r] = __ldg(reinterpret_cast<const float4*>(rel_proj_T) + (size_t)dist * 4 + (tid & 3));
        }
    };
    // Concurrent queries hide latency during verification. Avoid keeping two tiles in registers.
    if constexpr (!STAGED) fetch(s_beg);

    float4 rs[4];
    if (wid < 3) {
        const int head = kh * 3 + wid;
        #pragma unroll
        for (int g = 0; g < 4; ++g) rs[g] = __ldg(reinterpret_cast<const float4*>(rel_states) + (size_t)head * 4 + g);
        gqa_quantize_q(__ldg(reinterpret_cast<const float4*>(q_ready) + head * 32 + lane), lane, s_q[wid], &s_qsc[wid]);
    }
    __syncthreads();

    float r_max = -1e30f, r_den = 0.0f;
    float r_out[3] = { 0.0f, 0.0f, 0.0f };

    #pragma unroll 1
    for (int t0 = s_beg; t0 < s_end; t0 += 64) {
        if constexpr (STAGED) fetch(t0);
        const int tile_n = min(64, s_end - t0);

        int dots[4][3];
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            const int4 q = s_q[h][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                dots[r][h] = __dp4a(k[r].w, q.w, __dp4a(k[r].z, q.z, __dp4a(k[r].y, q.y, __dp4a(k[r].x, q.x, 0))));
        }
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1)
            #pragma unroll
            for (int i = 0; i < 12; ++i) dots[i / 3][i % 3] += __shfl_down_sync(0xFFFFFFFFu, dots[i / 3][i % 3], m);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = (tid >> 3) + r * 16;
            s_v[i][d] = v[r];
            if (d == 0) {
                const float sc = ks[r] * inv_sqrt_d;
                s_pv[i] = make_float4(__fmul_rn(i2f_magic(dots[r][0]), s_qsc[0] * sc), __fmul_rn(i2f_magic(dots[r][1]), s_qsc[1] * sc),
                                      __fmul_rn(i2f_magic(dots[r][2]), s_qsc[2] * sc), vs[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) s_rp[(tid >> 2) + r * 32][tid & 3] = rp[r];
        if (!STAGED && t0 + 64 < s_end) fetch(t0 + 64);
        __syncthreads();

        // A warp handles one head, with the operations of gqa_softmax.
        if (wid < 3) {
            float* p = reinterpret_cast<float*>(s_pv) + wid;
            float x[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int i = lane + r * 32;
                x[r] = i < tile_n ? p[i * 4] : -1e30f;
                if (i < tile_n && pos - t0 - i < 1024) {
                    float b = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float4 y = s_rp[i][g];
                        b = __fmaf_rn(rs[g].x, y.x, b);
                        b = __fmaf_rn(rs[g].y, y.y, b);
                        b = __fmaf_rn(rs[g].z, y.z, b);
                        b = __fmaf_rn(rs[g].w, y.w, b);
                    }
                    x[r] += b;
                }
            }
            float wm = fmaxf(x[0], x[1]);
            #pragma unroll
            for (int m = 16; m >= 1; m >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, m));
            const float tile_max = fmaxf(r_max, wm);
            const float rescale = r_den > 0.0f ? expf(r_max - tile_max) : 0.0f;
            const float e0 = lane < tile_n ? expf(x[0] - tile_max) : 0.0f;
            const float e1 = lane + 32 < tile_n ? expf(x[1] - tile_max) : 0.0f;
            p[lane * 4] = e0;
            p[(lane + 32) * 4] = e1;
            r_den = __fmaf_rn(r_den, rescale, warp_sum_all(e0) + warp_sum_all(e1));
            r_max = tile_max;
            if (lane == 0) s_rs[wid] = rescale;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; ++h) if (s_rs[h] != 1.0f) r_out[h] *= s_rs[h];

        #pragma unroll (STAGED ? 16 : 8)
        for (int i = 0; i < tile_n; ++i) {
            const float4 pv = s_pv[i];
            const float vv = __fmul_rn((float)reinterpret_cast<const int8_t*>(s_v[i])[tid], pv.w);
            r_out[0] = __fmaf_rn(pv.x, vv, r_out[0]);
            r_out[1] = __fmaf_rn(pv.y, vv, r_out[1]);
            r_out[2] = __fmaf_rn(pv.z, vv, r_out[2]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        const int h = kh * 3 + qg;
        part_out[((size_t)h * 16 + sp) * 128 + tid] = r_out[qg];
        if (wid == qg && lane == 0) {
            part_m[h * 16 + sp] = r_max;
            part_l[h * 16 + sp] = r_den;
        }
    }
}

// Small Q8 chunks on Blackwell. Grid (8, 16, T), one 128-thread block per head, split and query.
extern "C" __global__ void __launch_bounds__(128) n2_gqa_verify_q8(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc,
    const void* __restrict__ k_stage, const void* __restrict__ v_stage,
    const float* __restrict__ k_stage_sc, const float* __restrict__ v_stage_sc,
    const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    int pos_base, int window, int kv_cap, const int* __restrict__ d_pos_ptr
) {
    const int tok = blockIdx.z, sp = blockIdx.y;
    const int start = d_pos_ptr ? *d_pos_ptr : pos_base;
    const int pos = start + tok;
    const int first = window ? max(0, pos + 1 - window) : 0;
    const int chunk = max(64, (pos + 1 - first + 15) >> 4);
    const int beg = first + sp * chunk, end = min(pos + 1, beg + chunk);
    const int offset = tok * 24 * 16;
    if (beg >= end) {
        if (threadIdx.x < 3) {
            const int i = offset + (blockIdx.x * 3 + threadIdx.x) * 16 + sp;
            part_m[i] = -1e30f;
            part_l[i] = 0.0f;
        }
        return;
    }
    gqa_splitk_stage1_q8<false, true>(q_ready + tok * 3072, k_cache, v_cache, k_cache_sc, v_cache_sc,
                                     rel_states + tok * 384, rel_proj_T, part_out + offset * 128, part_m + offset, part_l + offset,
                                     pos, beg, end, window, kv_cap, k_stage, v_stage, k_stage_sc, v_stage_sc, start);
}
#endif

// TAIL: positions from vram_rows on are read from the k_tail/v_tail arrays (also indexed by position).
// STAGED: FP16 chunks keep their newest rows at t - vram_rows.
template <bool TAIL, bool STAGE_Q8 = false, bool STAGED = false>
__device__ __forceinline__ void gqa_splitk_stage1(
    const float* __restrict__ q_ready,      // [24, 128]
    const void* __restrict__ k_cache,       // [cap, 8, 128] (fp16/int8) or [cap, 8, 64] (q4)
    const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc,   // [cap, 8] (q8) or [cap, 8, 4] 8-bit codes (q4)
    const float* __restrict__ v_cache_sc,
    const float* __restrict__ rel_states,   // [24, 16]
    const float* __restrict__ rel_proj_T,   // [1024, 16]
    float* __restrict__ part_out,           // [24, 16, 128]
    float* __restrict__ part_m,             // [24, 16]
    float* __restrict__ part_l,             // [24, 16]
    const int* __restrict__ d_pos_ptr,      // device-side pos
    int window,                             // 1024 if sliding, 0 if full
    int kv_cap,                             // 1024 if sliding, max_seq if full
    int kv_mode,                            // 0=fp16, 1=q8, 2=q4
    const void* __restrict__ k_tail, const void* __restrict__ v_tail,
    const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows
) {
    const int kh = blockIdx.x;  // 0..7
    const int sp = blockIdx.y;  // 0..15
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = *d_pos_ptr;
    const int first_t = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    const int total_len = pos - first_t + 1;
    const int chunk = max(64, (total_len + 15) >> 4);
    const int s_beg = first_t + sp * chunk;
    const int s_end = min(pos + 1, s_beg + chunk);

    if (s_beg >= s_end) {
        if (tid < 3) {
            int h = kh * 3 + tid;
            part_m[h * 16 + sp] = -1e30f;
            part_l[h * 16 + sp] = 0.0f;
        }
        return;
    }

#ifdef N2_BLACKWELL
    if (kv_mode == 1) {
        gqa_splitk_stage1_q8<TAIL>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l,
                                   pos, s_beg, s_end, window, kv_cap, k_tail, v_tail, k_tail_sc, v_tail_sc, vram_rows);
        return;
    }
#endif

    __shared__ float4 s_q[3][32];
    __shared__ int4 s_q_i8[3][8];
    __shared__ const int8_t* s_vrow[64];
    __shared__ float s_vsc[POLARIS ? 4 * 64 : 64];
    __shared__ int4 s_v8[64][8];
    __shared__ float s_qsc[3], s_rs[3];
    __shared__ float s_p[3][64];        // scores, then probabilities

    if (wid < 3) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(q_ready) + (kh * 3 + wid) * 32 + lane);
        if (kv_mode == 0) s_q[wid][lane] = v;
        else gqa_quantize_q(v, lane, s_q_i8[wid], &s_qsc[wid]);
    }
    __syncthreads();

    const float inv_sqrt_d = 0.08838834764831845f;
    const int32_t* sq0_i32 = reinterpret_cast<const int32_t*>(s_q_i8[0]);
    const int32_t* sq1_i32 = reinterpret_cast<const int32_t*>(s_q_i8[1]);
    const int32_t* sq2_i32 = reinterpret_cast<const int32_t*>(s_q_i8[2]);
    float r_max = -1e30f, r_den = 0.0f;
    float r_out[3] = { 0.0f, 0.0f, 0.0f };

    for (int t0 = s_beg; t0 < s_end; t0 += 64) {
        int tile_n = min(64, s_end - t0);

#ifdef __HIP__
        if (kv_mode != 0) {
            // Each group of eight lanes reads four K/V rows. Softmax masks the duplicated
            // rows at the end of a partial tile. Specialize both formats to stay under 128 VGPRs.
            const int d = lane & 7;
            auto score = [&](bool q4) {
                int4 k[4], v[4];
                uint32_t ks[4], vs[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int t = t0 + min((tid >> 3) + r * 16, tile_n - 1);
                    const int slot = window > 0 ? t & (kv_cap - 1) : t;
                    const size_t row = (size_t)slot * 8 + kh;
                    const bool tl = TAIL && t >= vram_rows;
                    const void* kc = tl ? k_tail : k_cache;
                    const void* vc = tl ? v_tail : v_cache;
                    ks[r] = __ldg(reinterpret_cast<const uint32_t*>(tl ? k_tail_sc : k_cache_sc) + row);
                    vs[r] = __ldg(reinterpret_cast<const uint32_t*>(tl ? v_tail_sc : v_cache_sc) + row);
                    if (q4) {
                        k[r] = gqa_unpack_q4(__ldg(reinterpret_cast<const uint2*>(kc) + row * 8 + d));
                        v[r] = gqa_unpack_q4(__ldg(reinterpret_cast<const uint2*>(vc) + row * 8 + d));
                    } else {
                        k[r] = __ldg(reinterpret_cast<const int4*>(kc) + row * 8 + d);
                        v[r] = __ldg(reinterpret_cast<const int4*>(vc) + row * 8 + d);
                    }
                }
                const int4 q8[] = { s_q_i8[0][d], s_q_i8[1][d], s_q_i8[2][d] };
                float dots[4][3] = {};
                gqa_dot16(k, q8, dots);
                // Two lanes make a Q4 group. Apply its scale before the (0+2)+(1+3) reduction.
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float x = gqa_add_down<1>(dots[r][h]);
                        if (q4) x *= sc8_decode((ks[r] >> ((d >> 1) * 8)) & 255u);
                        dots[r][h] = gqa_add_down<2>(gqa_add_down<4>(x));
                    }
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int i = (tid >> 3) + r * 16;
                    s_v8[i][d] = v[r];
                    if (d < 4) s_vsc[d * 64 + i] = q4 ? sc8_decode((vs[r] >> (d * 8)) & 255u) : __uint_as_float(vs[r]);
                    if (d == 0) {
                        const float scale = q4 ? inv_sqrt_d : __uint_as_float(ks[r]) * inv_sqrt_d;
                        #pragma unroll
                        for (int h = 0; h < 3; ++h) s_p[h][i] = __fmul_rn(dots[r][h], s_qsc[h] * scale);
                    }
                }
            };
            if (kv_mode == 2) score(true);
            else score(false);
        } else {
            // Eight lanes score a half-precision key. Fold the 16- and
            // 8-lane steps locally, preserving the 32-lane sum tree.
            const int d = lane & 7;
            for (int i = tid >> 3; i < tile_n; i += 16) {
                const int t = t0 + i;
                const bool staged = STAGED && t >= vram_rows;
                const int slot = staged ? t - vram_rows : window > 0 ? t & (kv_cap - 1) : t;
                const void* kc = (TAIL || STAGED) && t >= vram_rows ? k_tail : k_cache;
                const uint2* kp = reinterpret_cast<const uint2*>(kc) + ((size_t)slot * 8 + kh) * 32;
                float partial[4][3];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = d + j * 8;
                    const uint2 v = __ldg(kp + col);
                    const float k0 = h2f(v.x & 0xFFFFu), k1 = h2f(v.x >> 16);
                    const float k2 = h2f(v.y & 0xFFFFu), k3 = h2f(v.y >> 16);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        const float4 q = s_q[h][col];
                        partial[j][h] = __fmaf_rn(k0, q.x, __fmaf_rn(k1, q.y, __fmaf_rn(k2, q.z, k3 * q.w)));
                    }
                }
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float sum = (partial[0][h] + partial[2][h]) + (partial[1][h] + partial[3][h]);
                    const float dot = gqa_add_down<1>(gqa_add_down<2>(gqa_add_down<4>(sum)));
                    if (d == 0) s_p[h][i] = dot * inv_sqrt_d;
                }
            }
#else
        // On Pascal each group of eight lanes stages a value as it scores its key.
        // Clamp padding reads to the last row. Softmax and the value sum
        // still visit only the valid keys in their original order.
        if (kv_mode == 1) {
            const int d = lane & 7;
            const int end = STAGE_Q8 ? 64 : tile_n;
            for (int base = wid * 4; base < end; base += 16) {
                const int i = base + (lane >> 3);
                const int t = t0 + (STAGE_Q8 ? min(i, tile_n - 1) : i);
                const int slot = window > 0 ? t & (kv_cap - 1) : t;
                const size_t row = (size_t)slot * 8 + kh;
                const bool tl = TAIL && t >= vram_rows;
                int4 k = make_int4(0, 0, 0, 0);
                if (STAGE_Q8 || i < tile_n) k = __ldg(reinterpret_cast<const int4*>(tl ? k_tail : k_cache) + row * 8 + d);
                if constexpr (STAGE_Q8) s_v8[i][d] = __ldg(reinterpret_cast<const int4*>(tl ? v_tail : v_cache) + row * 8 + d);
                // Storing the padded scales and scores too saves registers on the tail path.
                const bool write = d == 0 && ((STAGE_Q8 && TAIL) || i < tile_n);
                const float ks = write ? __ldg((tl ? k_tail_sc : k_cache_sc) + row) * inv_sqrt_d : 0.0f;
                if (write) {
                    if constexpr (!STAGE_Q8) s_vrow[i] = reinterpret_cast<const int8_t*>(tl ? v_tail : v_cache) + row * 128;
                    s_vsc[i] = __ldg((tl ? v_tail_sc : v_cache_sc) + row);
                }
                int dots[3];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const int4 q = s_q_i8[h][d];
                    int dot = __dp4a(k.x, q.x, 0);
                    dot = __dp4a(k.y, q.y, dot);
                    dot = __dp4a(k.z, q.z, dot);
                    dot = __dp4a(k.w, q.w, dot);
                    dots[h] = dot;
                }
                #pragma unroll
                for (int m = 4; m >= 1; m >>= 1)
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) dots[h] += __shfl_down_sync(0xFFFFFFFFu, dots[h], m, 8);
                if (write) {
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) s_p[h][i] = __fmul_rn(i2f_magic(dots[h]), s_qsc[h] * ks);
                }
            }
        } else {
            for (int k_off = wid; k_off < tile_n; k_off += 4) {
                int t = t0 + k_off;
                int slot = (window > 0) ? (t & (kv_cap - 1)) : t;
                size_t row = (size_t)slot * 8 + kh;
                const bool tl = TAIL && t >= vram_rows;
                const void* kc = tl ? k_tail : k_cache;
                const float* kcs = tl ? k_tail_sc : k_cache_sc;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;

                if (kv_mode == 0) {
                    const uint2* kp = reinterpret_cast<const uint2*>(kc) + row * 32;
                    uint2 kv4 = __ldg(kp + lane);
                    float k0 = h2f(kv4.x & 0xFFFFu), k1 = h2f(kv4.x >> 16);
                    float k2 = h2f(kv4.y & 0xFFFFu), k3 = h2f(kv4.y >> 16);
                    float4 q0 = s_q[0][lane], q1 = s_q[1][lane], q2 = s_q[2][lane];
                    d0 = warp_sum(__fmaf_rn(k0, q0.x, __fmaf_rn(k1, q0.y, __fmaf_rn(k2, q0.z, k3 * q0.w)))) * inv_sqrt_d;
                    d1 = warp_sum(__fmaf_rn(k0, q1.x, __fmaf_rn(k1, q1.y, __fmaf_rn(k2, q1.z, k3 * q1.w)))) * inv_sqrt_d;
                    d2 = warp_sum(__fmaf_rn(k0, q2.x, __fmaf_rn(k1, q2.y, __fmaf_rn(k2, q2.z, k3 * q2.w)))) * inv_sqrt_d;
                } else {
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(kc) + row * 32;
                    uint32_t p = (uint32_t)__ldg(kp + lane);
                    int32_t k4 = ((uint8_t)(int8_t)((p & 15u) - 8))
                               | (((uint32_t)(uint8_t)(int8_t)(((p >> 4) & 15u) - 8)) << 8)
                               | (((uint32_t)(uint8_t)(int8_t)(((p >> 8) & 15u) - 8)) << 16)
                               | (((uint32_t)(uint8_t)(int8_t)(((p >> 12) & 15u) - 8)) << 24);
                    int i0 = __dp4a(k4, sq0_i32[lane], 0);
                    int i1 = __dp4a(k4, sq1_i32[lane], 0);
                    int i2 = __dp4a(k4, sq2_i32[lane], 0);
                    #pragma unroll
                    for (int m = 4; m >= 1; m >>= 1) {
                        i0 += __shfl_down_sync(0xFFFFFFFFu, i0, m);
                        i1 += __shfl_down_sync(0xFFFFFFFFu, i1, m);
                        i2 += __shfl_down_sync(0xFFFFFFFFu, i2, m);
                    }
                    float gsc = ((lane & 7) == 0) ? sc8_load(kcs, row, lane >> 3) : 0.0f;
                    float g0 = (float)i0 * gsc, g1 = (float)i1 * gsc, g2 = (float)i2 * gsc;
                    g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 16); g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 8);
                    g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 16); g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 8);
                    g2 += __shfl_down_sync(0xFFFFFFFFu, g2, 16); g2 += __shfl_down_sync(0xFFFFFFFFu, g2, 8);
                    d0 = g0 * (s_qsc[0] * inv_sqrt_d);
                    d1 = g1 * (s_qsc[1] * inv_sqrt_d);
                    d2 = g2 * (s_qsc[2] * inv_sqrt_d);
                }
                if (lane == 0) {
                    s_p[0][k_off] = d0;
                    s_p[1][k_off] = d1;
                    s_p[2][k_off] = d2;
                    if (kv_mode == 2) {
                        s_vrow[k_off] = reinterpret_cast<const int8_t*>(tl ? v_tail : v_cache) + row * 64;
                        reinterpret_cast<uint32_t*>(s_vsc)[k_off] = __ldg(reinterpret_cast<const uint32_t*>(tl ? v_tail_sc : v_cache_sc) + row);
                    }
                }
            }
#endif
        }
        __syncthreads();

        if (wid < 3) {
            const float rescale = gqa_softmax(s_p[wid], lane, tile_n, r_max, r_den, rel_states, rel_proj_T, kh * 3 + wid, pos - t0, STAGED);
            if (lane == 0) s_rs[wid] = rescale;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; ++h) if (s_rs[h] != 1.0f) r_out[h] *= s_rs[h];

        // ---- V Phase: Load V[slot, kh, tid] ONCE and accumulate all 3 Q heads! ----
        if (kv_mode == 0) {
            const uint16_t* vbase = reinterpret_cast<const uint16_t*>(v_cache);
#ifdef __HIP__
            #pragma unroll 8
#endif
            for (int i = 0; i < tile_n; ++i) {
                int t = t0 + i;
                const bool staged = STAGED && t >= vram_rows;
                const int slot = staged ? t - vram_rows : (window > 0) ? (t & (kv_cap - 1)) : t;
                const size_t row = (size_t)slot * 8 + kh;
                const uint16_t* v = staged ? reinterpret_cast<const uint16_t*>(v_tail) : vbase;
                float vv = h2f(__ldg(v + row * 128 + tid));
                r_out[0] = __fmaf_rn(s_p[0][i], vv, r_out[0]);
                r_out[1] = __fmaf_rn(s_p[1][i], vv, r_out[1]);
                r_out[2] = __fmaf_rn(s_p[2][i], vv, r_out[2]);
            }
        } else if (POLARIS || kv_mode == 1) {
            // Accumulate the staged or cached values in increasing key order.
            #pragma unroll 8
            for (int i = 0; i < tile_n; ++i) {
                const int8_t v = POLARIS || STAGE_Q8 ? reinterpret_cast<const int8_t*>(s_v8[i])[tid] : __ldg(s_vrow[i] + tid);
                const float vv = __fmul_rn((float)v, s_vsc[(POLARIS ? wid * 64 : 0) + i]);
                #pragma unroll
                for (int h = 0; h < 3; ++h) r_out[h] = native_mac(s_p[h][i], vv, r_out[h]);
            }
        } else {
            const int byte_idx = tid >> 1;
            const int hi_nib = tid & 1;
            const int grp_sh = (tid >> 5) * 8;
            #pragma unroll 4
            for (int i = 0; i < tile_n; ++i) {
                const uint8_t b = __ldg(reinterpret_cast<const uint8_t*>(s_vrow[i]) + byte_idx);
                const int q = hi_nib ? ((b >> 4) & 15) : (b & 15);
                const float sc = sc8_decode((reinterpret_cast<const uint32_t*>(s_vsc)[i] >> grp_sh) & 255u);
                const float vv = (float)(q - 8) * sc;
                r_out[0] = __fmaf_rn(s_p[0][i], vv, r_out[0]);
                r_out[1] = __fmaf_rn(s_p[1][i], vv, r_out[1]);
                r_out[2] = __fmaf_rn(s_p[2][i], vv, r_out[2]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        int h = kh * 3 + qg;
        part_out[((size_t)h * 16 + sp) * 128 + tid] = r_out[qg];
        if (wid == qg && lane == 0) {
            part_m[h * 16 + sp] = r_max;
            part_l[h * 16 + sp] = r_den;
        }
    }
}
extern "C" __global__ void n2_gqa_splitk_stage1(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ d_pos_ptr, int window, int kv_cap, int kv_mode
) {
    gqa_splitk_stage1<false>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l, d_pos_ptr, window, kv_cap, kv_mode,
                             nullptr, nullptr, nullptr, nullptr, 0);
}
extern "C" __global__ void n2_gqa_splitk_stage1_tail(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ d_pos_ptr, int window, int kv_cap, int kv_mode,
    const void* __restrict__ k_tail, const void* __restrict__ v_tail, const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows
) {
    gqa_splitk_stage1<true>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l, d_pos_ptr, window, kv_cap, kv_mode,
                            k_tail, v_tail, k_tail_sc, v_tail_sc, vram_rows);
}

#ifdef N2_BLACKWELL
// Q4 alone. The entries above also hold the Q8 path, and its shared memory and registers, which cost Q4 resident blocks.
extern "C" __global__ void n2_gqa_splitk_q4(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ d_pos_ptr, int window, int kv_cap, int /*kv_mode*/
) {
    gqa_splitk_stage1<false>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l, d_pos_ptr, window, kv_cap, 2,
                             nullptr, nullptr, nullptr, nullptr, 0);
}
extern "C" __global__ void n2_gqa_splitk_q4_tail(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ d_pos_ptr, int window, int kv_cap, int /*kv_mode*/,
    const void* __restrict__ k_tail, const void* __restrict__ v_tail, const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows
) {
    gqa_splitk_stage1<true>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l, d_pos_ptr, window, kv_cap, 2,
                            k_tail, v_tail, k_tail_sc, v_tail_sc, vram_rows);
}
#endif

#if !defined(__HIP__) && !defined(N2_BLACKWELL)
extern "C" __global__ void n2_gqa_splitk_q8(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ d_pos_ptr, int window, int kv_cap, int /*kv_mode*/
) {
    gqa_splitk_stage1<false, true>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l, d_pos_ptr, window, kv_cap, 1,
                                   nullptr, nullptr, nullptr, nullptr, 0);
}
extern "C" __global__ void n2_gqa_splitk_q8_tail(
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const float* __restrict__ rel_states, const float* __restrict__ rel_proj_T,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ d_pos_ptr, int window, int kv_cap, int /*kv_mode*/,
    const void* __restrict__ k_tail, const void* __restrict__ v_tail, const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows
) {
    gqa_splitk_stage1<true, true>(q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, rel_states, rel_proj_T, part_out, part_m, part_l, d_pos_ptr, window, kv_cap, 1,
                                  k_tail, v_tail, k_tail_sc, v_tail_sc, vram_rows);
}
#endif

// Attention, stage 2: softmax over the 16 splits and the sink, output gate, signs + FWHT-128. Grid: (24, T, 1), Block: (128, 1, 1).
extern "C" __global__ void n2_gqa_reduce(
    const float* __restrict__ part_out,     // [T, 24, 16, 128]
    const float* __restrict__ part_m,       // [T, 24, 16]
    const float* __restrict__ part_l,       // [T, 24, 16]
    const float* __restrict__ sink_in,      // [T, 24]
    const float* __restrict__ ogate_in,     // [T, 3072]
    const float* __restrict__ o_signs,      // [3072]
    float* __restrict__ o_mid_out,          // [T, 3072]
    float* __restrict__ o_unrot_out         // [T, 3072] or nullptr
) {
    const int hq = blockIdx.x, tok = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const size_t h = (size_t)tok * 24 + hq;
    __shared__ float s_w[16];
    __shared__ float s_gden;
    __shared__ float s_buf[128];

    if (wid == 0) {                          // lane = split
        const float sink = sink_in[h];
        const float m = lane < 16 ? part_m[h * 16 + lane] : 0.0f, l = lane < 16 ? part_l[h * 16 + lane] : 0.0f;
        float gmax = l > 0.0f ? fmaxf(m, sink) : sink;
        #pragma unroll
        for (int k = 8; k >= 1; k >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, k));
        const float w = l > 0.0f ? expf(m - gmax) : 0.0f;
        float gden = expf(sink - gmax);
        #pragma unroll
        for (int sp = 0; sp < 16; ++sp) {    // in order of the splits, so that the sum does not depend on the shape
            const float ls = __shfl_sync(0xFFFFFFFFu, l, sp), ws = __shfl_sync(0xFFFFFFFFu, w, sp);
            if (ls > 0.0f) gden = __fmaf_rn(ls, ws, gden);
        }
        if (lane < 16) s_w[lane] = w;
        if (lane == 0) s_gden = 1.0f / gden;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) {
        const float w = s_w[sp];
        if (w > 0.0f) acc = __fmaf_rn(w, __ldg(part_out + (h * 16 + sp) * 128 + tid), acc);
    }
    const float ctx_v = acc * s_gden;
    const int idx = (hq << 7) + tid;
    const size_t tidx = (size_t)tok * 3072 + idx;
    const float gated = ctx_v / (1.0f + expf(-ogate_in[tidx]));
    if (o_unrot_out) o_unrot_out[tidx] = gated;
    s_buf[tid] = warp_fwht32(gated * __ldg(o_signs + idx), lane);
    __syncthreads();
    o_mid_out[tidx] = fwht_across_warps<4>(s_buf, wid, lane) * 0.08838834764831845f;      // 1 / sqrt(128)
}

// ============================================================================
// 9. O-proj H8 + Q3 Rotation (finishes 3072 = 3 x 8 x 128 Kronecker rotation)
//    A block of 128 threads computes one or all three output groups.
// ============================================================================
template <int ROWS = 3>
__device__ __forceinline__ void rotate_h8q3(const float* in, const float* Q3, float* out, int first = 0) {
    const int d = threadIdx.x;
    float v[3][8];
    const float inv_sqrt8 = 0.3535533905932738f;
    #pragma unroll
    for (int b = 0; b < 3; ++b) {
        float x0 = in[((b * 8 + 0) << 7) + d];
        float x1 = in[((b * 8 + 1) << 7) + d];
        float x2 = in[((b * 8 + 2) << 7) + d];
        float x3 = in[((b * 8 + 3) << 7) + d];
        float x4 = in[((b * 8 + 4) << 7) + d];
        float x5 = in[((b * 8 + 5) << 7) + d];
        float x6 = in[((b * 8 + 6) << 7) + d];
        float x7 = in[((b * 8 + 7) << 7) + d];

        float a0 = x0 + x1, a1 = x0 - x1;
        float a2 = x2 + x3, a3 = x2 - x3;
        float a4 = x4 + x5, a5 = x4 - x5;
        float a6 = x6 + x7, a7 = x6 - x7;

        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

        v[b][0] = (b0 + b4) * inv_sqrt8;
        v[b][1] = (b1 + b5) * inv_sqrt8;
        v[b][2] = (b2 + b6) * inv_sqrt8;
        v[b][3] = (b3 + b7) * inv_sqrt8;
        v[b][4] = (b0 - b4) * inv_sqrt8;
        v[b][5] = (b1 - b5) * inv_sqrt8;
        v[b][6] = (b2 - b6) * inv_sqrt8;
        v[b][7] = (b3 - b7) * inv_sqrt8;
    }

    #pragma unroll
    for (int ob = first; ob < first + ROWS; ++ob) {
        float q0 = Q3[ob * 3 + 0];
        float q1 = Q3[ob * 3 + 1];
        float q2 = Q3[ob * 3 + 2];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = __fmaf_rn(q0, v[0][k], __fmaf_rn(q1, v[1][k], q2 * v[2][k]));
            out[((ob * 8 + k) << 7) + d] = val;
        }
    }
}

extern "C" __global__ void n2_o_h8q3(
    const float* __restrict__ o_mid,   // [n_tok, 3072]
    const float* __restrict__ Q3,      // [3, 3]
    float* __restrict__ o_rot_out      // [n_tok, 3072]
) {
    const int tok = blockIdx.y;
    rotate_h8q3(o_mid + (size_t)tok * 3072, Q3, o_rot_out + (size_t)tok * 3072);
}

#if defined(__HIP__) || defined(N2_BLACKWELL)
// The 32 independent adapter rows and H8/Q3 consume different outputs of
// the same attention reduction. Grid: (35, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void n2_eora_b_rotate(
    const uint16_t* B, const float* x, float* u, const float* mid, const float* Q3, float* rot
) {
    if (blockIdx.x < 32) eora_b<1>(B, x, u, 3072, 3072, 1);
    else rotate_h8q3<1>(mid, Q3, rot, blockIdx.x - 32);
}
#endif

// The last head of each token finishes H8/Q3 unless the O adapter launch handles it.
// Grid: (24, T, 1), Block: (128, 1, 1).
extern "C" __global__ void n2_gqa_reduce_h8q3(
    const float* __restrict__ part_out,     // [T, 24, 16, 128]
    const float* __restrict__ part_m,       // [T, 24, 16]
    const float* __restrict__ part_l,       // [T, 24, 16]
    const float* __restrict__ sink_in,      // [T, 24]
    const float* __restrict__ ogate_in,     // [T, 3072]
    const float* __restrict__ o_signs,      // [3072]
    const float* __restrict__ Q3,           // [3, 3]
    float* __restrict__ o_mid_out,          // [T, 3072]
    float* __restrict__ o_unrot_out,        // [T, 3072] or nullptr
    float* __restrict__ o_rot_out,          // [T, 3072]
    uint32_t* __restrict__ done_cnt         // [T], zero-initialized (self-resets to 0!)
) {
    const int hq = blockIdx.x, tok = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const size_t h = (size_t)tok * 24 + hq;
    __shared__ float s_buf[128];
#ifdef N2_BLACKWELL
    __shared__ float s_q3[9];               // requested early, since the last block would wait for DRAM
    const float q3 = ld_early(Q3 + min(tid, 8));
#endif

    const int idx = (hq << 7) + tid;
    const size_t tidx = (size_t)tok * 3072 + idx;
    const float gate = ogate_in[tidx], sign = __ldg(o_signs + idx);

    const float sink = sink_in[h];
    // Both halves of each warp reduce the same 16 splits. This keeps
    // the denominator and weights in registers through the gated sum.
    const int split = lane & 15;
    const float m = part_m[h * 16 + split], l = part_l[h * 16 + split];
    const unsigned live = __ballot_sync(0xFFFFFFFFu, l > 0.0f) & 0xffffu;
    // Empty splits leave their part_out rows untouched.
    float partial[16];
#ifdef N2_BLACKWELL
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) partial[sp] = live & (1u << sp) ? __ldg(part_out + (h * 16 + sp) * 128 + tid) : 0.0f;
#endif
    if constexpr (POLARIS) {
        #pragma unroll
        for (int sp = 0; sp < 16; ++sp)
            if (live & (1u << sp)) partial[sp] = __ldg(part_out + (h * 16 + sp) * 128 + tid);
    }

    float gmax = l > 0.0f ? fmaxf(m, sink) : sink;
    #pragma unroll
    for (int k = 8; k >= 1; k >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, k));
    const float weight = l > 0.0f ? expf(m - gmax) : 0.0f;
    float gden = expf(sink - gmax), acc = 0.0f;
#ifdef N2_BLACKWELL
    // No branches here: the compiler would move each load back to its use, and every split would wait for the one before it.
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) {
        const bool on = live & (1u << sp);
        const float ls = __shfl_sync(0xFFFFFFFFu, l, sp), w = __shfl_sync(0xFFFFFFFFu, weight, sp);
        gden = on ? __fmaf_rn(ls, w, gden) : gden;
        acc = on && w > 0.0f ? __fmaf_rn(w, partial[sp], acc) : acc;
    }
#else
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) if (live & (1u << sp)) {
        const float ls = __shfl_sync(0xFFFFFFFFu, l, sp), w = __shfl_sync(0xFFFFFFFFu, weight, sp);
        gden = __fmaf_rn(ls, w, gden);
        if (w > 0.0f) {
            const float v = POLARIS ? partial[sp] : __ldg(part_out + (h * 16 + sp) * 128 + tid);
            acc = __fmaf_rn(w, v, acc);
        }
    }
#endif
    const float ctx_v = acc * (1.0f / gden);
    const float gated = ctx_v / (1.0f + expf(-gate));
    if (o_unrot_out) o_unrot_out[tidx] = gated;
    s_buf[tid] = warp_fwht32(gated * sign, lane);
#ifdef N2_BLACKWELL
    if (tid < 9) s_q3[tid] = q3;
#endif
    __syncthreads();
    o_mid_out[tidx] = fwht_across_warps<4>(s_buf, wid, lane) * 0.08838834764831845f;

    // When the O adapter launch finishes the rotation, no block needs to wait here.
    if ((POLARIS || BLACKWELL) && !o_rot_out) return;
    if (!last_block(done_cnt + tok, 24)) return;
    // Plain L2-coherent global reads (never __ldg on same-kernel writes!)
#ifdef N2_BLACKWELL
    const float* rotation = s_q3;
#else
    const float* rotation = Q3;
#endif
    rotate_h8q3(o_mid_out + (size_t)tok * 3072, rotation, o_rot_out + (size_t)tok * 3072);
}

#ifdef __HIP__
// For the resident Q8 prefix one block owns a query head. Each 128-thread
// group computes a complete 64-key split. Merge in the usual split order
// without writing partials to VRAM or launching a second kernel.
extern "C" __global__ void __launch_bounds__(2 * n2_launch::GqaDirectKeys) n2_gqa_q8_direct(
    const float* __restrict__ q_ready, const int4* __restrict__ k_cache, const int4* __restrict__ v_cache,
    const float* __restrict__ k_sc, const float* __restrict__ v_sc,
    const float* __restrict__ rel, const float* __restrict__ rel_proj_T, const int* __restrict__ d_pos,
    const float* __restrict__ sink_in, const float* __restrict__ ogate, const float* __restrict__ signs,
    const float* __restrict__ Q3, float* __restrict__ mid, float* __restrict__ unrot, float* __restrict__ rot,
    uint32_t* __restrict__ done_cnt
) {
    constexpr int P = n2_launch::GqaDirectKeys / 64;
    const int tid = threadIdx.x, t = tid & 127, sp = tid >> 7, lane = tid & 31;
    const int h = blockIdx.x, kh = h / 3, idx = h * 128 + t;
    const int pos = *d_pos, n = min(64, pos + 1 - sp * 64);
    const float gate = ogate[idx], sign = signs[idx], sink = sink_in[h];
    __shared__ int4 q8[8], v8[P][64][8];
    __shared__ float qs, vs[P][64], prob[P][64], partial[P][128];
    __shared__ float2 ml[P];

    if (tid < 32) {
        const float4 q = __ldg(reinterpret_cast<const float4*>(q_ready) + h * 32 + lane);
        gqa_quantize_q(q, lane, q8, &qs);
    }
    __syncthreads();
    if (n > 0) {
        const int d = lane & 7;
        int4 k[4], v[4];
        float ks[4], sv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = min((t >> 3) + r * 16, n - 1);
            const int row = (sp * 64 + i) * 8 + kh;
            k[r] = __ldg(k_cache + row * 8 + d);
            v[r] = __ldg(v_cache + row * 8 + d);
            ks[r] = __ldg(k_sc + row);
            sv[r] = __ldg(v_sc + row);
        }
        const int4 q[] = { q8[d] };
        float dots[4][1] = {};
        gqa_dot16(k, q, dots);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = (t >> 3) + r * 16;
            const float dot = gqa_add_down<2>(gqa_add_down<4>(gqa_add_down<1>(dots[r][0])));
            v8[sp][i][d] = v[r];
            if (!d) {
                vs[sp][i] = sv[r];
                prob[sp][i] = __fmul_rn(dot, qs * (ks[r] * 0.08838834764831845f));
            }
        }
    }
    __syncthreads();
    if (t < 32 && n > 0) {
        float m = -1e30f, l = 0.0f;
        gqa_softmax(prob[sp], lane, n, m, l, rel, rel_proj_T, h, pos - 64 * sp);
        if (!lane) ml[sp] = make_float2(m, l);
    }
    __syncthreads();
    float v = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < n; ++i) {
        const float x = __fmul_rn((float)reinterpret_cast<const int8_t*>(v8[sp][i])[t], vs[sp][i]);
        v = native_mac(prob[sp][i], x, v);
    }
    partial[sp][t] = v;
    __syncthreads();

    if (!sp) {
        float mx = sink;
        #pragma unroll
        for (int s = 0; s < P; ++s) if (pos >= s * 64) mx = fmaxf(mx, ml[s].x);
        float den = expf(sink - mx), acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < P; ++s) if (pos >= s * 64) {
            const float w = expf(ml[s].x - mx);
            den = __fmaf_rn(ml[s].y, w, den);
            if (w > 0.0f) acc = __fmaf_rn(w, partial[s][t], acc);
        }
        const float gated = (acc * (1.0f / den)) / (1.0f + expf(-gate));
        if (unrot) unrot[idx] = gated;
        partial[0][t] = warp_fwht32(gated * sign, lane);
    }
    __syncthreads();
    if (!sp) mid[idx] = fwht_across_warps<4>(partial[0], t >> 5, lane) * 0.08838834764831845f;
    if (rot && last_block(done_cnt, 24) && !sp) rotate_h8q3(mid, Q3, rot);
}
#endif

// ============================================================================
// 11. Parallel MoE Router + Top-8 Selection
//     Stage A: n2_router_logits: one expert per warp, NT tokens per block. Prompt chunks use n2_router_logits_batch.
//     Stage B: n2_router_select_top8: Grid (1, T, 1), Block (32, 1, 1): each thread holds 4 experts
// ============================================================================
template <int NT>
__device__ __forceinline__ void router_logits(
    const float* __restrict__ x_norm,      // [T, 2304]
    const uint16_t* __restrict__ gate_w,   // [128, 2304] fp16
    const float* __restrict__ router_bias, // [128] fp32
    float* __restrict__ scores_out,        // [T, 128]
    float* __restrict__ biased_out,        // [T, 128]
    int T
) {
    const int e = blockIdx.x * n2_launch::router_warps(NT) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int tok0 = blockIdx.y * NT, nt = min(NT, T - tok0);
    float acc[NT];
    // Each lane reads nine groups of eight. A fixed loop start lets NVRTC unroll the loads on Blackwell.
    if constexpr (BLACKWELL && NT == 1)
        f16_row_dot<1>(gate_w + (size_t)e * 2304 + lane * 8, x_norm + (size_t)tok0 * 2304 + lane * 8, 2304, nt, 0, 256, 2304, acc);
    else
        f16_row_dot<NT>(gate_w + (size_t)e * 2304, x_norm + (size_t)tok0 * 2304, 2304, nt, lane * 8, 256, 2304, acc);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt) break;
        const float logit = warp_sum(acc[t]);
        if (lane == 0) {
            const float sc = 1.0f / (1.0f + expf(-logit));
            scores_out[(size_t)(tok0 + t) * 128 + e] = sc;
            biased_out[(size_t)(tok0 + t) * 128 + e] = sc + router_bias[e];
        }
    }
}
#define N2_ROUTER_LOGITS(NT) \
extern "C" __global__ void n2_router_logits_t##NT(const float* x_norm, const uint16_t* gate_w, const float* router_bias, \
                                                  float* scores_out, float* biased_out, int T) { \
    router_logits<NT>(x_norm, gate_w, router_bias, scores_out, biased_out, T); \
}
N2_ROUTER_LOGITS(1)
N2_ROUTER_LOGITS(4)

// Prompt chunks. Grid: (2, ceil(T / N2_F16_NT), 1), Block: (256, 1, 1) -> N2_F16_R experts per warp
extern "C" __global__ void N2_LAUNCH_BOUNDS(256, 2) n2_router_logits_batch(
    const float* __restrict__ x_norm, const uint16_t* __restrict__ gate_w, const float* __restrict__ router_bias,
    float* __restrict__ scores_out, float* __restrict__ biased_out, int T
) {
    constexpr int NT = N2_F16_NT, R = N2_F16_R;
    __shared__ float4 s_x[NT][64];
    const int lane = threadIdx.x & 31, e0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R, tok0 = blockIdx.y * NT, nt = min(NT, T - tok0);
    float acc[R][NT];
    #pragma unroll
    for (int i = 0; i < R * NT; ++i) acc[i / NT][i % NT] = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < 2304; c += 256) {
        uint4 p[R];
        f16_load(gate_w + (size_t)e0 * 2304 + c, 2304, lane, p);
        __syncthreads();
        f16_stage(x_norm + (size_t)tok0 * 2304, 2304, c, nt, nullptr, s_x);
        __syncthreads();
        f16_mul(p, s_x, lane, acc);
    }
#ifdef __HIP__
    const int r = lane % R, t = lane / R;
    const float logit = f16_reduce(acc, lane);
    if (t < nt) {
        const float sc = 1.0f / (1.0f + expf(-logit));
        scores_out[(size_t)(tok0 + t) * 128 + e0 + r] = sc;
        biased_out[(size_t)(tok0 + t) * 128 + e0 + r] = sc + router_bias[e0 + r];
    }
#else
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float logit = warp_sum(acc[r][t]);
            if (lane == 0 && t < nt) {
                const float sc = 1.0f / (1.0f + expf(-logit));
                scores_out[(size_t)(tok0 + t) * 128 + e0 + r] = sc;
                biased_out[(size_t)(tok0 + t) * 128 + e0 + r] = sc + router_bias[e0 + r];
            }
        }
#endif
}

// Each lane owns four experts. Pick by biased score, break ties by lower
// index, and add raw scores in selection order for a stable normalization.
__device__ __forceinline__ void router_top8(
    const float* raw, const float* biased, uint32_t* top8_ids, float* top8_weights, int lane
) {
    float b[4], scores[4], my_w = 0.0f, sum_w = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b[i] = biased[lane + i * 32];
        if constexpr (POLARIS || BLACKWELL) scores[i] = raw[lane + i * 32];
    }
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float bv = b[0];
        int bi = lane;
        #pragma unroll
        for (int i = 1; i < 4; ++i) if (b[i] > bv) { bv = b[i]; bi = lane + i * 32; }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            const bool take = (ov > bv) | ((ov == bv) & (oi < bi));
            bv = take ? ov : bv;
            bi = take ? oi : bi;
        }
        float w = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (bi == lane + i * 32) {
                w = POLARIS || BLACKWELL ? scores[i] : raw[lane + i * 32];
                b[i] = -1e30f;
            }
        }
        w = __shfl_sync(0xFFFFFFFFu, w, bi & 31);
        if (lane == k) { my_w = w; top8_ids[k] = (uint32_t)bi; }
        sum_w += w;
    }
    if (lane < 8) top8_weights[lane] = my_w * (8.0f / (sum_w + 1e-20f));
}

// Fused 1-token MoE Router + Top-8 Selection: last-arriving CTA runs 1-warp top-8 in place (eliminates 48 launches/tok!).
// Grid: (32, 1, 1), Block: (128, 1, 1). CUDA-Graph safe via self-resetting done_cnt.
extern "C" __global__ void n2_router_fused_t1(
    const float* __restrict__ x_norm,      // [2304]
    const uint16_t* __restrict__ gate_w,   // [128, 2304] fp16
    const float* __restrict__ router_bias, // [128] fp32
    float* __restrict__ scores_buf,        // [128]
    float* __restrict__ biased_buf,        // [128]
    uint32_t* __restrict__ top8_ids,       // [8]
    float* __restrict__ top8_weights,      // [8]
    uint32_t* __restrict__ done_cnt        // [1], zero-initialized (self-resets to 0!)
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int e = blockIdx.x * 4 + wid;
    float acc[1];
#ifdef N2_BLACKWELL
    // The gate comes from DRAM. Request a lane's nine pieces of the row at once, and share one copy of x between the
    // four experts. The FMAs keep the order of f16_row_dot.
    __shared__ uint4 s_x[576];              // float4s
    uint4 w[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) w[j] = ld_early(reinterpret_cast<const uint4*>(gate_w + (size_t)e * 2304 + j * 256) + lane);
    const float bias = lane == 0 ? ld_early(router_bias + e) : 0.0f;
    uint4 xs[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) xs[j] = ld_early(reinterpret_cast<const uint4*>(x_norm) + min(tid + j * 128, 575));
    __syncthreads();                        // all requests are out before anything waits for one (this does not wait for the data)
    #pragma unroll
    for (int j = 0; j < 5; ++j) if (j < 4 || tid < 64) s_x[tid + j * 128] = xs[j];
    __syncthreads();
    float a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        const float4 x0 = reinterpret_cast<const float4*>(s_x)[j * 64 + lane * 2], x1 = reinterpret_cast<const float4*>(s_x)[j * 64 + lane * 2 + 1];
        a = __fmaf_rn(h2f(w[j].x & 0xFFFFu), x0.x, a); a = __fmaf_rn(h2f(w[j].x >> 16), x0.y, a);
        a = __fmaf_rn(h2f(w[j].y & 0xFFFFu), x0.z, a); a = __fmaf_rn(h2f(w[j].y >> 16), x0.w, a);
        a = __fmaf_rn(h2f(w[j].z & 0xFFFFu), x1.x, a); a = __fmaf_rn(h2f(w[j].z >> 16), x1.y, a);
        a = __fmaf_rn(h2f(w[j].w & 0xFFFFu), x1.z, a); a = __fmaf_rn(h2f(w[j].w >> 16), x1.w, a);
    }
    acc[0] = a;
#else
    f16_row_dot<1>(gate_w + (size_t)e * 2304, x_norm, 2304, 1, lane * 8, 256, 2304, acc);
#endif
    const float logit = warp_sum(acc[0]);
    if (lane == 0) {
        const float sc = 1.0f / (1.0f + expf(-logit));
        scores_buf[e] = sc;
#ifdef N2_BLACKWELL
        biased_buf[e] = sc + bias;
#else
        biased_buf[e] = sc + router_bias[e];
#endif
    }
    if (!last_block(done_cnt, 32) || wid != 0) return;

    router_top8(scores_buf, biased_buf, top8_ids, top8_weights, lane);
}

#if defined(__HIP__) || defined(N2_BLACKWELL)
// Keep each base in scalar registers on Polaris. Only the lane offset varies.
__device__ __forceinline__ float norm_load(const float* p, int b, int tid) {
#ifdef __HIP__
    const auto buf = __builtin_amdgcn_make_buffer_rsrc((void*)p, 0, 2304 * sizeof(float), 0x00027000);
    return __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(buf, (unsigned)tid * 4, b * 1024, 0));
#else
    return __ldg(p + b * 256 + tid);
#endif
}

// One token: mix of S states (S = 1: none) + RMSNorm, repeated by every block, then
//   blocks 0 .. n_rot - 1 rotate one of 3 parts of a stream (attention), or one of the 4 quantized sub-blocks (experts),
//   the other 16 multiply fp16 rows by the normed stream 0: 8 router rows, or 2 rows of the Q EoRA B.
// Same sums in the same order as res_rmsnorm_r51_2304, router_fused_t1 and eora_b. Grid: (n_rot + 16, 1, 1), Block: (256, 1, 1).
template <int S, bool ROUTER>
__device__ __forceinline__ bool norm_project(
    const float* __restrict__ stack, const float* __restrict__ cur, const float* __restrict__ queries,
    const float* nw, const float* __restrict__ signs, const float* __restrict__ Q9, const uint16_t* __restrict__ rows,
    float* __restrict__ x_norm_out, void* __restrict__ x_rot_out, int st, int n_rot, float eps, float& acc
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const bool rotate = blockIdx.x < n_rot;
    const int group = ROUTER ? blockIdx.x : blockIdx.x % 3;
    constexpr int STEP = ROUTER ? 256 : 1024, STEPS = ROUTER ? 9 : 3;
    const int col = ROUTER ? lane * 8 : (tid & 127) * 8;

    __shared__ __align__(16) float s_x[2304];      // the normed stream, or the rows being rotated
    __shared__ float s_sq[S][8], s_dot[S][8], s_weight[S], s_Q[81];

    // Issue every load before the first wait: one wait for the vectors and the weights together.
    float v[S][9], q[9], wn[9], sn[9];
    uint4 w[STEPS];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        const float* src = s < S - 1 ? stack + s * 2304 : S == 1 ? cur + st * 2304 : cur;
        #pragma unroll
        for (int b = 0; b < 9; ++b) v[s][b] = norm_load(src, b, tid);
    }
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        if constexpr (S > 1) q[b] = norm_load(queries + st * 2304, b, tid);
        wn[b] = norm_load(nw, b, tid);
    }
    if (rotate) {
        #pragma unroll
        for (int b = 0; b < 9; ++b) sn[b] = norm_load(signs, b, tid);
        // Split rotation reads just three Q9 rows, uniform across the wave.
        if (!POLARIS && tid < 81) s_Q[tid] = Q9[tid];
    } else {
#ifdef __HIP__
        constexpr int rows_per_block = ROUTER ? 8 : 2;
        const unsigned first = (blockIdx.x - n_rot) * rows_per_block;
        const int row = ROUTER ? wid : wid >> 2;
        const auto buf = __builtin_amdgcn_make_buffer_rsrc((void*)(rows + first * 2304), 0, rows_per_block * 4608, 0x00027000);
#else
        const int row = (blockIdx.x - n_rot) * (ROUTER ? 8 : 2) + (ROUTER ? wid : wid >> 2);
#endif
        #pragma unroll
        for (int j = 0; j < STEPS; ++j) if (ROUTER || col + j * STEP < 2304) {
#ifdef __HIP__
            const unsigned offset = (row * 2304 + col) * 2;
            w[j] = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(buf, offset, j * STEP * 2, 0));
#else
            const auto* p = reinterpret_cast<const uint4*>(rows + row * 2304 + col + j * STEP);
            w[j] = ld_early(p);
#endif
        }
    }

    if constexpr (S > 1) {
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 9; ++b) { sq = __fmaf_rn(v[s][b], v[s][b], sq); dot = __fmaf_rn(v[s][b], q[b], dot); }
            sq = warp_sum(sq);
            dot = warp_sum(dot);
            if (lane == 0) { s_sq[s][wid] = sq; s_dot[s][wid] = dot; }
        }
        __syncthreads();
        if (wid == 0) state_weights<S>(s_sq, s_dot, s_weight, lane, eps);
        __syncthreads();
    }
    float x[9], sum_sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        x[b] = S == 1 ? v[0][b] : 0.0f;
        if constexpr (S > 1) {
            #pragma unroll
            for (int s = 0; s < S; ++s) x[b] = __fmaf_rn(v[s][b], s_weight[s], x[b]);
        }
        sum_sq = __fmaf_rn(x[b], x[b], sum_sq);
    }
    if constexpr (S > 1) __syncthreads();       // s_sq is used again
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) s_sq[0][wid] = sum_sq;
    __syncthreads();
    const float tot = s_sq[0][0]+s_sq[0][1]+s_sq[0][2]+s_sq[0][3]+s_sq[0][4]+s_sq[0][5]+s_sq[0][6]+s_sq[0][7];
    const float inv_rms = rsqrtf(__fmaf_rn(tot, 1.0f / 2304.0f, eps));
    #pragma unroll
    for (int b = 0; b < 9; ++b) x[b] = x[b] * inv_rms * wn[b];

    if (rotate) {
        if (x_norm_out && group == 0) {
            #pragma unroll
            for (int b = 0; b < 9; ++b) x_norm_out[st * 2304 + b * 256 + tid] = x[b];
        }
        #pragma unroll
        for (int b = 0; b < 9; ++b) x[b] *= sn[b];
        r51_rotate_2304<ROUTER, true, POLARIS && ROUTER>(x, POLARIS ? Q9 : s_Q, reinterpret_cast<float (*)[256]>(s_x), x_rot_out, st * 2304, 0, group);
        return false;
    }
    #pragma unroll
    for (int b = 0; b < 9; ++b) s_x[b * 256 + tid] = x[b];
    __syncthreads();
    acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < STEPS; ++j) {
        const int c = col + j * STEP;
        if (ROUTER || c < 2304) acc = f16_dot8(w[j], *reinterpret_cast<const float4*>(s_x + c), *reinterpret_cast<const float4*>(s_x + c + 4), acc);
    }
    acc = warp_sum(acc);
    return true;
}

#ifdef __HIP__
// The last block ranks 128 experts in parallel. Each lane pair compares
// expert e to [e, 128) then [0, e). Adding one to the wrapped keys lets
// lower IDs win ties with the same unsigned comparison.
__device__ __forceinline__ void router_rank(
    const float* raw, const float* biased, uint32_t* top8_ids, float* top8_weights
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t keys[256], ids[8];
    __shared__ float winners[8];
    const int e = tid / 2, part = tid % 2;
    const float w = raw[e];
    const float score = biased[e];
    // Map both zeros to the same key. Put NaNs and scores at or below the
    // removal sentinel above +inf so any such input selects router_top8.
    const uint32_t u = __float_as_uint(score);
    const bool invalid = !(score > -1e30f);
    const uint32_t key = invalid ? 0xfffffffeu : ((u >> 31) ? 0u - u : u ^ 0x80000000u);
    keys[e + part * 128] = key + part;
    __syncthreads();
    int better = 0;
    #pragma unroll 32
    for (int j = 0; j < 64; ++j) better += keys[e + part + 2 * j] > key;
    better += __shfl_xor_sync(0xFFFFFFFFu, better, 1);
    if (!part && better < 8) {
        ids[better] = invalid ? 128 : e;
        winners[better] = w;
    }
    __syncthreads();
    if (tid >= 32) return;
    if (ids[0] == 128) {
        router_top8(raw, biased, top8_ids, top8_weights, tid);
    } else if (tid < 8) {
        float sum_w = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum_w += winners[j];
        top8_ids[tid] = ids[tid];
        top8_weights[tid] = winners[tid] * (8.0f / (sum_w + 1e-20f));
    }
}
#endif

template <int S>
__device__ __forceinline__ void norm_router(
    const float* stack, const float* cur, const float* query, const float* nw, const float* signs, const float* Q9,
    const uint16_t* gate_w, const float* router_bias, void* x_rot_out, float* scores, float* biased,
    uint32_t* top8_ids, float* top8_weights, uint32_t* done_cnt, float eps
) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float bias = POLARIS && blockIdx.x >= 4 ? __ldg(router_bias + (blockIdx.x - 4) * 8 + wid) : 0.0f;
    float logit;
    if (!norm_project<S, true>(stack, cur, query, nw, signs, Q9, gate_w, nullptr, x_rot_out, 0, 4, eps, logit)) return;
    if (lane == 0) {
        const int e = (blockIdx.x - 4) * 8 + wid;
        const float sc = 1.0f / (1.0f + expf(-logit));
        scores[e] = sc;
        biased[e] = sc + (POLARIS ? bias : router_bias[e]);
    }
#ifdef __HIP__
    if (last_block(done_cnt, n2_launch::NormProjectBlocks)) router_rank(scores, biased, top8_ids, top8_weights);
#else
    if (last_block(done_cnt, n2_launch::NormProjectBlocks) && wid == 0) router_top8(scores, biased, top8_ids, top8_weights, lane);
#endif
}

template <int S>
__device__ __forceinline__ void norm_eora(
    const float* stack, const float* cur, const float* queries, const float* nw0, const float* nw1, const float* nw2,
    const float* signs, const float* Q9, const uint16_t* B, float* x_norm_out, float* x_rot_out, float* u_out, int streams, float eps
) {
    const int tid = threadIdx.x, n_rot = 3 * streams, st = blockIdx.x < n_rot ? blockIdx.x / 3 : 0;
    __shared__ float s_red[8];
    float sum;
    if (!norm_project<S, false>(stack, cur, queries, st == 0 ? nw0 : st == 1 ? nw1 : nw2, signs, Q9, B, x_norm_out, x_rot_out, st, n_rot, eps, sum)) return;
    if ((tid & 31) == 0) s_red[tid >> 5] = sum;
    __syncthreads();
    if ((tid & 127) == 0) {
        const int r = tid >> 7;
        u_out[(blockIdx.x - n_rot) * 2 + r] = s_red[r * 4] + s_red[r * 4 + 1] + s_red[r * 4 + 2] + s_red[r * 4 + 3];
    }
}
#define N2_NORM_PROJECT(S) \
extern "C" __global__ void n2_norm_router_s##S( \
    const float* stack, const float* cur, const float* query, const float* nw, const float* signs, const float* Q9, \
    const uint16_t* gate_w, const float* router_bias, void* x_rot_out, float* scores, float* biased, \
    uint32_t* top8_ids, float* top8_weights, uint32_t* done_cnt, float eps) { \
    norm_router<S>(stack, cur, query, nw, signs, Q9, gate_w, router_bias, x_rot_out, scores, biased, top8_ids, top8_weights, done_cnt, eps); \
} \
extern "C" __global__ void n2_norm_eora_s##S( \
    const float* stack, const float* cur, const float* queries, const float* nw0, const float* nw1, const float* nw2, \
    const float* signs, const float* Q9, const uint16_t* B, float* x_norm_out, float* x_rot_out, float* u_out, int streams, float eps) { \
    norm_eora<S>(stack, cur, queries, nw0, nw1, nw2, signs, Q9, B, x_norm_out, x_rot_out, u_out, streams, eps); \
}
N2_NORM_PROJECT(1)
N2_NORM_PROJECT(2)
N2_NORM_PROJECT(3)
N2_NORM_PROJECT(4)
N2_NORM_PROJECT(5)
#endif

extern "C" __global__ void n2_router_select_top8(
    const float* __restrict__ scores_in,   // [T, 128]
    const float* __restrict__ biased_in,   // [T, 128]
    uint32_t* __restrict__ top8_ids,       // [T, 8]
    float* __restrict__ top8_weights       // [T, 8]
) {
    const int tok = blockIdx.y, lane = threadIdx.x;
    router_top8(scores_in + (size_t)tok * 128, biased_in + (size_t)tok * 128,
                top8_ids + (size_t)tok * 8, top8_weights + (size_t)tok * 8, lane);
}

// ============================================================================
// 12. Trellis codebook weights
//     A 16-bit state decodes to 4 int8 weights: a hash of the state picks one of 1,024 codebook words (10 bits), a byte rotation (2) and 4 signs.
//     This is the hot spot of the model (~40% of a decode step), so it is written for the fewest Maxwell/Pascal instructions: XMAD and BFE
//     read just the bits they need, so 16-bit wrap-around needs no masking, and one PRMT does the rotation and the signs.
//     Bits 16 and up of a state and of every intermediate are garbage and never reach the result.
// ============================================================================
#ifdef __HIP__
// Polaris V_PERM uses one byte per selector and reads bytes 0..3 from its second source.
constexpr int TRELLIS_SEL_BITS = 8;
constexpr unsigned TRELLIS_NORM_UNIT = 512;
template <int P, int N> __device__ __forceinline__ uint32_t bfe32(uint32_t x) {
    return (x >> P) & ((1u << N) - 1);
}
template <int M> __device__ __forceinline__ uint32_t mulw16(uint32_t x) {
    // LLVM turns __umul24 back into the slower v_mul_lo_u32 when the high bits are dead.
    uint32_t v;
    asm("v_mul_u32_u24 %0, %2, %1" : "=v"(v) : "v"(x), "s"(M));
    return v;
}
__device__ __forceinline__ uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
    return __builtin_amdgcn_perm(b, a, sel);
}
template <int P, int N> __device__ __forceinline__ uint32_t bfi32(uint32_t f, uint32_t b) {
    constexpr uint32_t mask = ((1u << N) - 1) << P;
    return (b & ~mask) | ((f << P) & mask);
}
// For one token, SDWA selects and extends the two bytes as part of each multiply.
template <int I> __device__ __forceinline__ int trellis_byte_product(uint32_t a, int32_t b) {
    int v;
    asm("v_mul_i32_i24_sdwa %0, %1, sext(%2) dst_unused:UNUSED_PAD src0_sel:BYTE_%3 src1_sel:BYTE_%3"
        : "=v"(v) : "v"(a), "v"(b), "n"(I));
    return v;
}
__device__ __forceinline__ int32_t trellis_dot4(uint32_t a, int32_t b, int32_t c) {
    return c + ((trellis_byte_product<0>(a, b) + trellis_byte_product<1>(a, b)) +
                (trellis_byte_product<2>(a, b) + trellis_byte_product<3>(a, b)));
}
#else
constexpr int TRELLIS_SEL_BITS = 4;
template <int P, int N> __device__ __forceinline__ uint32_t bfe32(uint32_t x) {
    uint32_t r; asm("bfe.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "n"(P), "n"(N)); return r;
}
template <int M> __device__ __forceinline__ uint32_t mulw16(uint32_t x) {
    uint32_t r; asm("mul.wide.u16 %0, %1, %2;" : "=r"(r) : "h"((uint16_t)x), "n"(M)); return r;
}
__device__ __forceinline__ uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
template <int P, int N> __device__ __forceinline__ uint32_t bfi32(uint32_t f, uint32_t b) {
    uint32_t r; asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(f), "r"(b), "n"(P), "n"(N)); return r;
}
__device__ __forceinline__ int32_t trellis_dot4(uint32_t a, int32_t b, int32_t c) {
    int32_t d; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
#endif

// A block's copy of a codebook: 1,024 words with 128 added to every byte, then 64 native selectors for the 6 upper bits of a hash.
// Decoded weights keep the + 128, so a dot product with x is that of trellis_dot4 minus 128 * sum(x). No weight is -128: the bytes are 1..255, and
// 0x01010100 - w negates all four without borrows.
constexpr int N2_TRELLIS_LUT = 1024 + (POLARIS ? 128 : 32);
__device__ __forceinline__ uint32_t trellis_selector(int i) {       // i = 4 sign bits, 2 rotation bits. Bytes 0..3 = w, 4..7 = -w.
    uint32_t s = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) s |= (uint32_t)(((b + (i >> 4)) & 3) | (((i >> b) & 1) << 2)) << (TRELLIS_SEL_BITS * b);
    return s;
}
// Call from N threads. Pascal folds one bit of the final XOR into the order of the codebook.
#ifdef __HIP__
template <int N, bool NORMS = false>
#else
template <int N>
#endif
__device__ __forceinline__ void stage_trellis_lut(uint32_t* s_lut, const uint32_t* __restrict__ codebook) {
    const int tid = threadIdx.x;
#ifdef __HIP__
    static_assert(1024 % N == 0 && N >= 64);
    #pragma unroll
    for (int i = 0; i < 1024; i += N) {
        const uint32_t w = __ldg(codebook + (tid + i));
        s_lut[tid + i] = w ^ 0x80808080u;
        // Rotation and sign changes preserve this squared norm. Round up
        // so the sum of two entries bounds the total in the packer's units.
        if constexpr (NORMS) {
            const unsigned norm = __dp4a(w, w, 0);
            s_lut[N2_TRELLIS_LUT + tid + i] = (norm + TRELLIS_NORM_UNIT - 1) / TRELLIS_NORM_UNIT;
        }
    }
    // Duplicate each selector so one byte offset supplies both the final XOR and the selector load.
    #pragma unroll
    for (int i = tid; i < 128; i += N) s_lut[1024 + i] = trellis_selector(i >> 1);
#else
    #pragma unroll
    for (int i = tid; i < 1024; i += N) s_lut[i] = __ldg(codebook + (i ^ (i >> 9))) ^ 0x80808080u;
    if (tid < 32) s_lut[1024 + tid] = trellis_selector(2 * tid) | (trellis_selector(2 * tid + 1) << 16);
#endif
}
// h = state ^ (state >> 8) from a TrellisReader.
__device__ __forceinline__ uint32_t trellis_mix(uint32_t h) {
    h = mulw16<34997>(h);
    return h ^ bfe32<7, 9>(h);
}
#ifdef __HIP__
__device__ __forceinline__ uint2 trellis_indices(uint32_t h, bool high = false) {
    // Use both halves of one VGPR. The high-state multiply uses the
    // low half and the selector mask uses the high half.
    constexpr uint32_t masks = (0x1fcu << 16) | 34997u;
    if (high) {
        asm("v_mul_u32_u24_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_0"
            : "=v"(h) : "v"(h), "v"(masks));
        h ^= bfe32<7, 9>(h);
    } else h = trellis_mix(h);
    // -9427 equals 56109 modulo 65536. A signed 24-bit multiply
    // places the hash in bits 9..24. Extract bits 7..18 (two low
    // zeros) and 18..24, both aligned to the four-byte LDS stride.
    uint32_t hash, top, lo;
    asm("v_mul_i32_i24 %0, %2, %1" : "=v"(hash) : "v"(h), "s"(-9427 * 512));
    asm("v_and_b32_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_1"
        : "=v"(top) : "v"(hash), "v"(masks));
    asm("v_bfe_u32 %0, %1, 7, 12" : "=v"(lo) : "v"(hash));
    __builtin_assume(!(lo & 3));
    __builtin_assume(!(top & 3));
    return make_uint2((lo ^ top) >> 2, 1024 + (top >> 2));
}
__device__ __forceinline__ uint2 trellis_read(uint2 p, const uint32_t* __restrict__ lut) {
    return make_uint2(lut[p.x], lut[p.y]);
}
__device__ __forceinline__ uint32_t trellis_unpack(uint2 p) {
    return prmt32(p.x, 0x01010100u - p.x, p.y);
}
#endif
// Returns the 4 weights + 128.
template <bool Cached = false>
__device__ __forceinline__ uint32_t trellis_decode(uint32_t h, const uint32_t* __restrict__ s_lut,
                                                    const uint32_t* __restrict__ codebook = nullptr) {
#ifdef N2_BLACKWELL
    // Only bits 0..15 survive each multiply. A native 32-bit multiply
    // avoids narrowing the operands on SM120, even with garbage above bit 15.
    h *= 34997u;
    h ^= (h >> 7) & 511u;
    h *= 56109u;
    const uint32_t top = (h >> 9) & 0x7eu;
    const uint32_t w = s_lut[(h ^ top) & 1023u];
    return prmt32(w, 0x01010100u - w, reinterpret_cast<const uint16_t*>(s_lut + 1024)[top >> 1]);
#elif defined(__HIP__)
    return trellis_unpack(trellis_read(trellis_indices(h), s_lut));
#else
    h = mulw16<56109>(trellis_mix(h));
    const uint32_t top = (h >> 9) & 0x7Eu;      // bits 10..15, times 2
    // Direct reads undo the permutation in stage_trellis_lut. Bit 9 of h ^ top is bit 9 of h.
    const uint32_t w = Cached ? __ldg(codebook + ((h ^ ((h >> 9) & 127u)) & 1023u)) ^ 0x80808080u
                              : *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(s_lut) + bfi32<2, 10>(h ^ top, 0u));
    return prmt32(w, 0x01010100u - w, *reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(s_lut + 1024) + top));
#endif
}

#ifdef __HIP__
// A wave reads two sub-blocks. They are consecutive for streamed decode,
// and NSUB sub-blocks apart in grouped projections.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t trellis_buffer(
    const uint8_t* p, unsigned bytes, unsigned& origin
) {
    const uint64_t ptr = (uint64_t)p;
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)ptr);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(ptr >> 32));
    const uint64_t base = ((uint64_t)hi << 32) | lo;
    const auto buffer = __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, bytes, 0x00027000);
    origin = (uint32_t)ptr - lo;
    return buffer;
}
#endif

// Reads the states of one lane's sub-block of 576 weights: 9 chunks of 16 states. A state is 16 bits of a bit stream (first bit = highest
// bit of the first word) and ends RATE bits after the one before; the first ones begin in the last word of the sub-block. A chunk has
// RATE * 16 bits per lane: 32-bit words, then 16 bits if RATE is odd, each word stored for all 32 lanes (the first 2 or 4 as a vector).
template <int RATE, bool STREAM = false, bool FUSED = false>
struct TrellisReader {
    static constexpr int N = (RATE + 1) / 2;        // words per chunk. An odd rate's last word repeats 16 bits of the one before.
    const uint8_t* ch;
    int lane;
    uint32_t ahead[N];                              // the next chunk, loaded early: its latency hides behind the decoding of this one
    uint32_t w0, x0, p0;                            // last word of the chunk before, and its x and p (see next())

#ifdef __HIP__
    // Decode waves cover two consecutive sub-blocks. Keep their common
    // address in a scalar buffer descriptor and advance one scalar offset.
    __amdgpu_buffer_rsrc_t data;
    unsigned origin, step;  // byte offsets of the sub-block and current chunk
#endif
    template <class T> __device__ __forceinline__ T read(unsigned at = 0) const {
#ifdef __HIP__
        if constexpr (STREAM) {
            const unsigned pos = origin + at + lane * sizeof(T);
            if constexpr (sizeof(T) == 16) return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b128(data, pos, step, 0));
            if constexpr (sizeof(T) == 8) return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b64(data, pos, step, 0));
            if constexpr (sizeof(T) == 4) return __builtin_amdgcn_raw_buffer_load_b32(data, pos, step, 0);
            if constexpr (sizeof(T) == 2) return __builtin_amdgcn_raw_buffer_load_b16(data, pos, step, 0);
        }
#endif
        return __ldg(reinterpret_cast<const T*>(ch + at) + lane);
    }
    __device__ __forceinline__ void load(uint32_t* w, bool last_only) const {
        if (RATE == 8) {
            const uint4 v = read<uint4>();
            w[0] = v.x; w[1] = v.y; w[2] = v.z; w[N - 1] = v.w;
            return;
        }
        if (RATE == 4 || !last_only) { const uint2 v = read<uint2>(); w[0] = v.x; w[1] = v.y; }
        if (RATE == 6 || (RATE == 7 && !last_only)) w[2] = read<uint32_t>(256);
        if (RATE & 1) {
            const uint32_t v = read<uint16_t>((N - 1) * 128);
            // In the decode loop, defer the odd-rate merge until the next chunk starts.
            w[N - 1] = (STREAM || last_only) ? v : (w[N - 2] << 16) | v;
        }
    }
    __device__ __forceinline__ TrellisReader(const uint8_t* chunk, int lane_, bool first = true, uint32_t carry = 0)
        : ch(chunk), lane(lane_) {
#ifdef __HIP__
        if constexpr (STREAM) {
            data = trellis_buffer(chunk, 2 * 576 * RATE, origin);
            step = 8 * 64 * RATE;
        }
#endif
        if (first) {
            uint32_t w[N];
            ch += 8 * 64 * RATE;
            load(w, true);
            carry = w[N - 1];
            ch = chunk;
        }
        w0 = carry; p0 = w0 >> 8; x0 = w0 ^ p0;
#ifdef __HIP__
        if constexpr (STREAM) step = 0;
#endif
        load(ahead, false);
    }
#ifdef __HIP__
    // Grouped projections keep the buffer descriptor outside the rate
    // switch. Only the current chunk's vector width depends on RATE.
    __device__ __forceinline__ TrellisReader(__amdgpu_buffer_rsrc_t buffer, unsigned off, unsigned kbytes,
                                              int lane_, uint32_t carry)
        : ch(nullptr), lane(lane_), w0(carry), x0(carry ^ (carry >> 8)), p0(carry >> 8),
          data(buffer), origin(off), step(kbytes) {
        load(ahead, false);
    }
    // For fused decode, keep a compact window until each pair of LDS reads.
    __device__ __forceinline__ static uint2 indices(const uint32_t* h, int j) {
        if constexpr (!FUSED) return trellis_indices(h[j]);
        if constexpr (RATE == 4 || RATE == 8)
            return trellis_indices(h[j], j & (8 / RATE));
        const int i = word(j) + 1, r = shift(j);
        const uint32_t st = r > 16 ? __funnelshift_r(h[i], h[i - 1], r) : h[i] >> r;
        uint32_t v;
        asm("v_xor_b32_sdwa %0, %1, %1 dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:DWORD"
            : "=v"(v) : "v"(st));
        return trellis_indices(v);
    }
#endif
    // State j ends this many bits before the end of its word.
    __device__ static constexpr int word(int j) { return ((j + 1) * RATE - 1) / 32; }
    __device__ static constexpr int shift(int j) { return 32 * (word(j) + 1) - (j + 1) * RATE - ((RATE & 1) && word(j) == N - 1 ? 16 : 0); }
    __device__ static constexpr bool shared(int j) {           // is there a state in the same word that starts at the same bit of another byte?
        for (int i = 0; i < 16; ++i) if (i != j && word(i) == word(j) && (shift(i) & 7) == (shift(j) & 7)) return true;
        return false;
    }
    // h[j] = state ^ (state >> 8) in the low 16 bits (garbage above) for the 16 states of chunk k = 0, 1, ... 8.
    // With p = the stream shifted by 8 bits and x = stream ^ p, h is a byte of x and the same byte of p: one instruction for a state that
    // starts at a byte. For states that share another bit position, x and p are shifted once for all of them.
    __device__ __forceinline__ void next(int k, uint32_t* h, bool prefetch = true) {
        uint32_t w[N + 1], x[N + 1], p[N + 1];      // [0] = from the chunk before
        w[0] = w0; x[0] = x0; p[0] = p0;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            w[i + 1] = ahead[i];
            if (STREAM && (RATE & 1) && i == N - 1) w[i + 1] = prmt32(w[i + 1], w[i], 0x05040100u);
            p[i + 1] = __funnelshift_r(w[i + 1], w[i], 8);
            x[i + 1] = w[i + 1] ^ p[i + 1];
        }
#ifdef __HIP__
        if constexpr (STREAM) {
            // Keep a uniform loop, reusing the last valid address on the final iteration.
            if (prefetch) {
                step = min(k + 1, 8) * 64 * RATE;
                load(ahead, false);
            }
        } else
#endif
        if (prefetch && k < 8) { ch += 64 * RATE; load(ahead, false); }
        if constexpr (FUSED && RATE != 4 && RATE != 8) {
            #pragma unroll
            for (int i = 0; i <= N; ++i) h[i] = w[i];
            w0 = w[N];
            return;
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = word(j) + 1, r = shift(j);
            if (shared(j) || (r & 7) == 0) {
                const uint32_t xs = r & 7 ? __funnelshift_r(x[i], x[i - 1], r & 7) : x[i];
                const uint32_t ps = r & 7 ? __funnelshift_r(p[i], p[i - 1], r & 7) : p[i];
                // At rates 4 and 8 both halfwords feed the hash, so one permutation serves two states.
                if constexpr (FUSED) h[j] = prmt32(xs, ps, (r & 16) ? 0x06020703u : 0x04000501u);
                else h[j] = prmt32(xs, ps, (r >> 3) | ((4u + (r >> 3)) << TRELLIS_SEL_BITS));
            } else {
                const uint32_t st = r > 16 ? __funnelshift_r(w[i], w[i - 1], r) : w[i] >> r;
#ifdef __HIP__
                if constexpr (STREAM)
                    asm("v_xor_b32_sdwa %0, %1, %1 dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:DWORD"
                        : "=v"(h[j]) : "v"(st));
                else
#endif
                h[j] = st ^ bfe32<8, 8>(st);
            }
        }
        w0 = w[N]; x0 = x[N]; p0 = p[N];
    }
};

#ifdef __HIP__
// Interleave a signed byte from each half-word. A pair of activations uses the
// opposite order from the two corresponding weights for the cross products below.
__device__ __forceinline__ int2 trellis_x_pairs(int v) {
    return make_int2((int8_t)v * 65536 + (int8_t)(v >> 16), (int8_t)(v >> 8) * 65536 + (int8_t)(v >> 24));
}
__device__ __forceinline__ uint2 trellis_w_pairs(uint32_t w) {
    // Subtract the +128 bias on both bytes. Selector 0x0c supplies a zero byte.
    return make_uint2((w & 0x00ff00ffu) - 0x00800080u, prmt32(w, w, 0x0c030c01u) - 0x00800080u);
}

// The high half of (w2 * 65536 + w0) * (x0 * 65536 + x2) is w0*x0 + w2*x2
// modulo 65536, after seeding the low half with 32768. Even two low products
// together cannot borrow or carry (2 * 127 * 127 < 32768). Both operands fit signed 24 bits.
__device__ __forceinline__ int trellis_mad24(uint32_t w, int x, int acc) {
    int r;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(r) : "v"(w), "s"(x), "v"(acc));
    return r;
}
__device__ __forceinline__ int trellis_add_high(int dot, int acc) {
    int r;
    asm("v_add_u32_sdwa %0, vcc, sext(%1), %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:DWORD"
        : "=v"(r) : "v"(dot), "v"(acc) : "vcc");
    return r;
}

// Here the tokens are in vector registers. Each two-product sum fits in int16.
__device__ __forceinline__ int trellis_pair_dot(uint32_t w, int x, int acc) {
    int v;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(v) : "v"(w), "v"(x), "s"(32768));
    return trellis_add_high(v, acc);
}
__device__ __forceinline__ void trellis_short_pair(
    uint32_t w, int x0, int x1, int y0, int y1, int& dx, int& dy
) {
    const uint2 p = trellis_w_pairs(w);
    dx = trellis_pair_dot(p.x, x0, dx); dy = trellis_pair_dot(p.x, y0, dy);
    dx = trellis_pair_dot(p.y, x1, dx); dy = trellis_pair_dot(p.y, y1, dy);
}
#endif

#ifdef __HIP__
__device__ __forceinline__ uint2 trellis_abs_signs(uint2 p, int previous) {
    // XOR the four activation signs into the selector byte offset, bits 3..6.
    uint32_t offset;
    asm("v_xor_b32_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3"
        : "=v"(offset) : "v"((p.y - 1024) << 2), "v"(previous));
    __builtin_assume(!(offset & 3));
    return make_uint2(p.x, 1024 + (offset >> 2));
}
__device__ __forceinline__ uint32_t trellis_abs_product(uint32_t w, int x) {
    uint32_t p;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(p) : "v"(w), "v"(x));
    return p;
}
// For unsigned biased weights and |x|, each low product fits 16 bits and
// each high cross sum is at most 2*255*127. Add the two high halves in 32 bits.
__device__ __forceinline__ int trellis_abs_dot(uint2 pair, int x, int y, int acc) {
    uint32_t neg, lo;
    asm("v_sub_u32 %0, vcc, %2, %1" : "=v"(neg) : "v"(pair.x), "s"(0x01010100) : "vcc");
    const uint32_t w = prmt32(pair.x, neg, pair.y);
    asm("v_and_b32 %0, %2, %1" : "=v"(lo) : "v"(w), "s"(0x00ff00ff));
    const uint32_t p = trellis_abs_product(lo, x);
    const uint32_t q = trellis_abs_product(prmt32(w, w, 0x0c030c01u), y);
    int sum;
    asm("v_add_u32_sdwa %0, vcc, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_1"
        : "=v"(sum) : "v"(p), "v"(q) : "vcc");
    return acc + sum;
}
#endif

// Small groups share the same decoded weights. On Blackwell y_v4 holds
// the remaining NT - 1 inputs, each packed into 36 consecutive int4s.
// Only the Polaris two-token kernel uses signed pairs without the +128 weight bias.
template <int RATE, int NT, bool PACKED>
__device__ __forceinline__ auto trellis_subblock_dot(
    const uint8_t* __restrict__ sub_ptr, const int4* __restrict__ x_v4, const int4* __restrict__ y_v4,
    const uint32_t* __restrict__ s_lut, const uint32_t* __restrict__ codebook, int lane
) {
    TrellisReader<RATE, POLARIS, PACKED> reader(sub_ptr, lane);
#ifdef __HIP__
    int4 x;
    if constexpr (PACKED) x = x_v4[n2_launch::DecodeXQ - 2];  // Last int4 carries the first signs.
#endif
#ifdef N2_BLACKWELL
    int32_t more[3][4] = {};
#endif
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
        uint32_t h[16];
        reader.next(k, h);
#ifdef __HIP__
        // Overlap two random LUT lookups with the next pair of hashes.
        // Schedule barriers constrain the compiler only, with no device synchronization.
        uint2 words[2];
        int4 y;
        #pragma unroll
        for (int j = 0; j <= 16; j += 2) {
            uint2 p0, p1;
            if (j < 16) {
                p0 = reader.indices(h, j);
                p1 = reader.indices(h, j + 1);
            }
            __builtin_amdgcn_sched_barrier(0);
            if (j) {
                if constexpr (NT == 2) {
                    trellis_short_pair(trellis_unpack(words[0]), x.x, x.y, y.x, y.y, a0, a2);
                    trellis_short_pair(trellis_unpack(words[1]), x.z, x.w, y.z, y.w, a1, a3);
                } else if constexpr (PACKED) {
                    // Wait for the four random LDS words together.
                    asm("" : "+v"(words[0].x), "+v"(words[0].y), "+v"(words[1].x), "+v"(words[1].y));
                    a0 = trellis_abs_dot(words[0], x.x, x.y, a0);
                    a1 = trellis_abs_dot(words[1], x.z, x.w, a1);
                } else {
                    a0 = trellis_dot4(trellis_unpack(words[0]), (j & 2) ? x.x : x.z, a0);
                    a1 = trellis_dot4(trellis_unpack(words[1]), (j & 2) ? x.y : x.w, a1);
                }
                asm("" : "+v"(a0), "+v"(a1));   // Keep the compiler from reassociating all 16 dots.
            }
            if (j < 16) {
                if constexpr (NT == 2) {
                    x = x_v4[k * 8 + j / 2];
                    y = y_v4[k * 8 + j / 2];
                } else if constexpr (PACKED) {
                    p0 = trellis_abs_signs(p0, x.x);
                    p1 = trellis_abs_signs(p1, x.z);
                    x = x_v4[k * 8 + j / 2];
                } else if (!(j & 2)) x = x_v4[k * 4 + j / 4];
                words[0] = trellis_read(p0, s_lut);
                words[1] = trellis_read(p1, s_lut);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#else
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int4 xv = x_v4[k * 4 + q];
#ifdef N2_BLACKWELL
            const uint32_t w0 = trellis_decode(h[q * 4 + 0], s_lut);
            const uint32_t w1 = trellis_decode(h[q * 4 + 1], s_lut);
            const uint32_t w2 = trellis_decode(h[q * 4 + 2], s_lut);
            const uint32_t w3 = trellis_decode(h[q * 4 + 3], s_lut);
            a0 = trellis_dot4(w0, xv.x, a0);
            a1 = trellis_dot4(w1, xv.y, a1);
            a2 = trellis_dot4(w2, xv.z, a2);
            a3 = trellis_dot4(w3, xv.w, a3);
            #pragma unroll
            for (int t = 1; t < NT; ++t) {
                const int4 v = y_v4[(t - 1) * 36 + k * 4 + q];
                int32_t* d = more[t - 1];
                d[0] = trellis_dot4(w0, v.x, d[0]);
                d[1] = trellis_dot4(w1, v.y, d[1]);
                d[2] = trellis_dot4(w2, v.z, d[2]);
                d[3] = trellis_dot4(w3, v.w, d[3]);
            }
#else
            a0 = trellis_dot4(trellis_decode<true>(h[q * 4], s_lut, codebook), xv.x, a0);
            a1 = trellis_dot4(trellis_decode(h[q * 4 + 1], s_lut), xv.y, a1);
            a2 = trellis_dot4(trellis_decode(h[q * 4 + 2], s_lut), xv.z, a2);
            a3 = trellis_dot4(trellis_decode(h[q * 4 + 3], s_lut), xv.w, a3);
#endif
        }
#endif
    }
#ifdef N2_BLACKWELL
    static_assert(NT >= 1 && NT <= 4);
    return make_int4((a0 + a1) + (a2 + a3),
                     (more[0][0] + more[0][1]) + (more[0][2] + more[0][3]),
                     (more[1][0] + more[1][1]) + (more[1][2] + more[1][3]),
                     (more[2][0] + more[2][1]) + (more[2][2] + more[2][3]));
#else
    if constexpr (NT == 2) return make_int2(a0 + a1, a2 + a3);
    return make_int2((a0 + a1) + (a2 + a3), 0);
#endif
}
template <int NT, bool PACKED = false>
__device__ __forceinline__ auto trellis_short_rate(
    int rate, const uint8_t* sp, const int4* x, const int4* y, const uint32_t* s_lut, const uint32_t* codebook, int lane
) {
    switch (rate) {
        case 4:  return trellis_subblock_dot<4, NT, PACKED>(sp, x, y, s_lut, codebook, lane);
        case 5:  return trellis_subblock_dot<5, NT, PACKED>(sp, x, y, s_lut, codebook, lane);
        case 6:  return trellis_subblock_dot<6, NT, PACKED>(sp, x, y, s_lut, codebook, lane);
        case 7:  return trellis_subblock_dot<7, NT, PACKED>(sp, x, y, s_lut, codebook, lane);
        default: return trellis_subblock_dot<8, NT, PACKED>(sp, x, y, s_lut, codebook, lane);
    }
}
template <bool PACKED = false>
__device__ __forceinline__ float trellis_subblock_rate1(
    const uint8_t* __restrict__ sub_ptr, const int4* __restrict__ s_xq, int4 xe, const uint32_t* __restrict__ s_lut,
    const uint32_t* __restrict__ codebook, int lane, int rate
) {     // xe: what load_xq returned
    const int32_t acc = trellis_short_rate<1, PACKED>(rate, sub_ptr, s_xq, nullptr, s_lut, codebook, lane).x;
    return (float)(acc - xe.y) * __int_as_float(xe.x);
}

// ============================================================================
// 13. MoE Gate-Up Trellis Projection (__dp4a INT8, 2 tiles/block, 6.8 KB smem!)
//     Grid: (36, 8, n_tok), Block: (128, 1, 1) (4 warps = 4 sub-blocks of 576 = 2304!)
// ============================================================================
extern "C" __global__ void n2_moe_gu_trellis(
    const uint8_t* __restrict__ gu_pay,
    const uint16_t* __restrict__ gu_al,      // [128, 2304] fp16
    const uint4* __restrict__ moe_meta,      // [128] {gu_r, dn_r, gu_off, dn_off}
    const uint32_t* __restrict__ top8_ids,   // [n_tok, 8]
    const int4* __restrict__ x_rot,          // [n_tok, 4, N2_XQ], quantized
    const uint32_t* __restrict__ exp_lut_i8, // [1024] packed int8x4
    float* __restrict__ gu_out               // [n_tok, 8, 2304]
) {
    const int tile0 = blockIdx.x * 2; // 2 tiles (64 rows) per block -> 288 blocks!
    const int slot = blockIdx.y;      // 0..7
    const int tok  = blockIdx.z;
    const int tid  = threadIdx.x;
    const int sub  = tid >> 5;        // 0..3
    const int lane = tid & 31;

    __shared__ uint32_t s_lut[N2_TRELLIS_LUT];
    __shared__ int4 s_xq[4][36];
    __shared__ float s_red[128];

    stage_trellis_lut<128>(s_lut, exp_lut_i8);
    const int4 xe = load_xq(x_rot + ((size_t)tok * 4 + sub) * N2_XQ, s_xq[sub], lane);
    __syncthreads();

    uint32_t eid = top8_ids[(size_t)tok * 8 + slot];
    uint4 meta = __ldg(moe_meta + eid);
    int rate = (int)meta.x;
    size_t sub_bytes = (size_t)rate * 576ULL;
    const uint8_t* ebase = gu_pay + (size_t)meta.z;
    float* out_base = gu_out + ((size_t)tok * 8 + slot) * 2304;
    const uint16_t* al_base = gu_al + (size_t)eid * 2304;

    #pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        int tile = tile0 + t;
        const uint8_t* sub_ptr = ebase + ((size_t)tile * 4 + sub) * sub_bytes;
        float part = trellis_subblock_rate1(sub_ptr, s_xq[sub], xe, s_lut, exp_lut_i8, lane, rate);
        s_red[tid] = part;
        __syncthreads();

        if (tid < 32) {
            float sum = s_red[lane] + s_red[lane + 32] + s_red[lane + 64] + s_red[lane + 96];
            int row = (tile << 5) + lane;
            float al = h2f(__ldg(al_base + row));
            out_base[row] = sum * (al * (1.0f / 36.0f));
        }
        if (t == 0) __syncthreads();
    }
}

// ============================================================================
// Shared by the fused decode block and the batched SwiGLU kernel.
// Read gate/up through plain loads: the fused block consumes its own grid's writes.
template <int THREADS>
__device__ __forceinline__ void swiglu_rotate_dn(
    const float* gp, const float* dn_signs, const float* dn_Q9, float* s_Q, float (&s_buf)[9][128]
) {
    // Rotate nine 128-element rows. With two groups, each computes alternate
    // rows and shares its activations with the other before the 9x9 multiply.
    constexpr int GROUPS = THREADS / 128, ROWS = (9 + GROUPS - 1) / GROUPS;
    constexpr int UNROLL = GROUPS == 1 ? 9 : 2;
    const int tid = threadIdx.x, lane = tid & 31;
    const int group = GROUPS == 1 ? 0 : tid >> 7;
    const int col = GROUPS == 1 ? tid : tid & 127;
    if (tid < 81) s_Q[tid] = dn_Q9[tid];
    if constexpr (GROUPS == 1) __syncthreads();

    float v[9];
    #pragma unroll UNROLL
    for (int j = 0; j < ROWS; ++j) {
        const int b = j * GROUPS + group;
        if (b >= 9) continue;
        const int idx = b * 128 + col;
        const float g = gp[idx], u = gp[idx + 1152];
        const float act = (100.0f * tanhf(g * 0.25f) * tanhf(u * 0.04f)) / (1.0f + expf(-g));
        const float x = act * __ldg(dn_signs + idx);
        if constexpr (GROUPS == 1) v[j] = x;
        else s_buf[b][col] = x;
    }
    if constexpr (GROUPS > 1) {
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < 9; ++b) v[b] = s_buf[b][col];
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int blk = j * GROUPS + group;
        if (blk >= 9) continue;
        float u = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) u = __fmaf_rn(s_Q[blk * 9 + b], v[b], u);
        s_buf[blk][col] = warp_fwht32(u, lane);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int blk = j * GROUPS + group;
        if (blk < 9) v[j] = fwht_across_warps<4>(s_buf[blk], col >> 5, lane) * 0.08838834764831845f;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int blk = j * GROUPS + group;
        if (blk < 9) s_buf[blk][col] = v[j];
    }
    __syncthreads();
}

template <bool PACKED = false>
__device__ __forceinline__ void store_rotated_dn(float (&buf)[9][128], int4* dst, int wid, int lane) {
    const int4 e = quantize_576<PACKED>(reinterpret_cast<const float4*>(&buf[0][0]) + wid * 144, dst, lane);
    if (lane == 0) dst[(PACKED ? n2_launch::DecodeXQ : N2_XQ) - 1] = e;
}

// ============================================================================
// 13b. Fused 1-token MoE Gate-Up Trellis + SwiGLU + r51_dn Rotation!
//      Last-arriving CTA per expert slot runs SwiGLU+r51 from L2.
//      Eliminates 48 n2_swiglu_r51_dn launches/token & d_moe_gu global round-trip.
//      Each block shares a codebook and four input groups across two 32-row tiles.
// ============================================================================
extern "C" __global__ void n2_moe_gu_swiglu_1tok(
    const uint8_t* __restrict__ gu_pay,
    const uint16_t* __restrict__ gu_al,
    const uint4* __restrict__ moe_meta,
    const uint32_t* __restrict__ top8_ids,
    const int4* __restrict__ x_rot,
    const uint32_t* __restrict__ exp_lut_i8,
    float* __restrict__ gu_out,              // [8, 2304]
    const float* __restrict__ dn_signs,      // [1152]
    const float* __restrict__ dn_Q9,         // [9, 9]
    int4* __restrict__ dn_rot_out,           // [8, 2, DecodeXQ]
    uint32_t* __restrict__ done_cnt          // [8], zero-initialized (self-resets to 0!)
) {
    constexpr int THREADS = n2_launch::GateUpThreads;
    constexpr int TILES = n2_launch::GateUpTiles / (THREADS / 128);  // serial tiles per 128-thread group
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = POLARIS ? wid & 3 : wid;
    const int slot  = blockIdx.y;
    const int pair  = POLARIS ? blockIdx.z * n2_launch::GateUpRun + blockIdx.x : blockIdx.x;
    const int tile0 = pair * n2_launch::GateUpTiles + (POLARIS ? tid >> 7 : 0);

    // last_block synchronizes the projection before the last CTA reuses its scratch.
    union Scratch {
        struct { uint32_t lut[N2_TRELLIS_LUT]; int4 xq[4][n2_launch::DecodeXQ - 1]; float red[THREADS]; } dot;
        struct { float buf[9][128]; float q[81]; } rotation;
    };
    __shared__ Scratch scratch;
    auto& s_lut = scratch.dot.lut;
    auto& s_xq = scratch.dot.xq;
    auto& s_red = scratch.dot.red;

    stage_trellis_lut<THREADS>(s_lut, exp_lut_i8);
    const int4* xq = x_rot + (size_t)sub * n2_launch::DecodeXQ;
    const int4 xe = load_xq<POLARIS ? 64 : 32, n2_launch::DecodeXQ>(xq, s_xq[sub], POLARIS ? lane + (tid >> 7) * 32 : lane);
    __syncthreads();

    uint32_t eid = top8_ids[slot];
    uint4 meta = __ldg(moe_meta + eid);
    int rate = (int)meta.x;
    size_t sub_bytes = (size_t)rate * 576ULL;
    const uint8_t* ebase = gu_pay + (size_t)meta.z;
    float* out_base = gu_out + (size_t)slot * 2304;
    const uint16_t* al_base = gu_al + (size_t)eid * 2304;

    #pragma unroll 1
    for (int t = 0; t < TILES; ++t) {
        int tile = tile0 + t;
        const uint8_t* sub_ptr = ebase + ((size_t)tile * 4 + sub) * sub_bytes;
        float part = trellis_subblock_rate1<POLARIS>(sub_ptr, s_xq[sub], xe, s_lut, exp_lut_i8, lane, rate);
        s_red[tid] = part;
        __syncthreads();

        if (POLARIS ? sub == 0 : tid < 32) {
            const int i = POLARIS ? tid : lane;
            float sum = s_red[i] + s_red[i + 32] + s_red[i + 64] + s_red[i + 96];
            int row = (tile << 5) + lane;
            float al = h2f(__ldg(al_base + row));
            out_base[row] = sum * (al * (1.0f / 36.0f));
        }
        if (t + 1 < TILES) __syncthreads();
    }

    if (!last_block(done_cnt + slot, n2_launch::GateUpBlocks)) return;

    auto& s_buf = scratch.rotation.buf;
    swiglu_rotate_dn<THREADS>(out_base, dn_signs, dn_Q9, scratch.rotation.q, s_buf);
    if (wid < 2) store_rotated_dn<POLARIS>(s_buf, dn_rot_out + ((size_t)slot * 2 + wid) * n2_launch::DecodeXQ, wid, lane);
}

// ============================================================================
// 14. MoE SwiGLU (softcapped 4/25) + r51_dn Rotation (dim 1152 = 9 x 128)
//     Grid: (8, n_tok, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void n2_swiglu_r51_dn(
    const float* __restrict__ gu_in,    // [n_tok, 8, 2304]
    const float* __restrict__ dn_signs, // [1152]
    const float* __restrict__ dn_Q9,    // [9, 9]
    int4* __restrict__ dn_rot_out       // [n_tok, 8, 2, N2_XQ], quantized
) {
    const int slot = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const size_t row = (size_t)tok * 8 + slot;

    __shared__ float s_Q[81];
    __shared__ __align__(16) float s_buf[9][128];
    swiglu_rotate_dn<128>(gu_in + row * 2304, dn_signs, dn_Q9, s_Q, s_buf);
    if (wid < 2) store_rotated_dn(s_buf, dn_rot_out + (row * 2 + wid) * N2_XQ, wid, lane);
}

// ============================================================================
// 15. MoE Down Trellis Projection (2 tiles/block, 128 threads = 2 tiles in parallel -> high occupancy!)
//     Grid: (36, 8, n_tok), Block: (128, 1, 1) (4 warps: warps 0..1 -> tile0, warps 2..3 -> tile0+1!)
// ============================================================================
extern "C" __global__ void n2_moe_dn_trellis(
    const uint8_t* __restrict__ dn_pay,
    const uint16_t* __restrict__ dn_al,      // [128, 2304] fp16
    const uint4* __restrict__ moe_meta,      // [128]
    const uint32_t* __restrict__ top8_ids,   // [n_tok, 8]
    const int4* __restrict__ dn_rot,         // [n_tok, 8, 2, N2_XQ], quantized
    const uint32_t* __restrict__ exp_lut_i8, // [1024]
    float* __restrict__ dn_out               // [n_tok, 8, 2304]
) {
    const int tile_pair = blockIdx.x * 2; // 2 tiles in parallel per block!
    const int slot = blockIdx.y;          // 0..7
    const int tok  = blockIdx.z;
    const int tid  = threadIdx.x;         // 0..127
    const int wid  = tid >> 5;            // 0..3
    const int t_in = wid >> 1;            // 0 or 1 (which of the 2 tiles)
    const int sub  = wid & 1;             // 0 or 1 (which of the 2 subblocks of 576)
    const int lane = tid & 31;

    __shared__ uint32_t s_lut[N2_TRELLIS_LUT];
    __shared__ int4 s_xq[2][36];          // shared by warps 0..1 and 2..3
    __shared__ float s_red[128];

    stage_trellis_lut<128>(s_lut, exp_lut_i8);
    const int4* xq = dn_rot + (((size_t)tok * 8 + slot) * 2 + sub) * N2_XQ;
    if (t_in == 0) load_xq(xq, s_xq[sub], lane);
    const int4 xe = __ldg(xq + 36);
    __syncthreads();

    uint32_t eid = top8_ids[(size_t)tok * 8 + slot];
    uint4 meta = __ldg(moe_meta + eid);
    int rate = (int)meta.y;
    size_t sub_bytes = (size_t)rate * 576ULL;
    int tile = tile_pair + t_in;
    const uint8_t* sub_ptr = dn_pay + (size_t)meta.w + ((size_t)tile * 2 + sub) * sub_bytes;

    float part = trellis_subblock_rate1(sub_ptr, s_xq[sub], xe, s_lut, exp_lut_i8, lane, rate);
    s_red[tid] = part;
    __syncthreads();

    // Warp 0 reduces tile_pair+0 (lanes 0..31 + 32..63); Warp 2 reduces tile_pair+1 (lanes 64..95 + 96..127)
    if (sub == 0) {
        float sum = s_red[tid] + s_red[tid + 32];
        int row = (tile << 5) + lane;
        float al = h2f(__ldg(dn_al + (size_t)eid * 2304 + row));
        dn_out[((size_t)tok * 8 + slot) * 2304 + row] = sum * (al * (1.0f / 36.0f));
    }
}

// ============================================================================
// 16. MoE Reduce (weighted sum of 8 experts) + Post-MLP Short-Conv + Residual
//     Grid: (9, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void n2_moe_reduce_sconv_resid_1tok(
    const float* __restrict__ dn_out,        // [8, 2304]
    const float* __restrict__ top8_weights,  // [8]
    const float* __restrict__ sconv_w,       // [2304, 4]
    float* __restrict__ sconv_st,            // [2304, 3]
    const float* __restrict__ resid_in,      // [2304]
    float* __restrict__ hidden_out           // [2304]
) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= 2304) return;

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum = __fmaf_rn(top8_weights[k], dn_out[k * 2304 + row], sum);
    }

    float* st = sconv_st + row * 3;
    float h3 = st[0], h2 = st[1], h1 = st[2];
    st[0] = h2; st[1] = h1; st[2] = sum;

    hidden_out[row] = __fmaf_rn(short_conv(sum, h1, h2, h3, sconv_w + (row << 2)), N2_SCONV, resid_in[row]);
}

// Fused 1-token MoE Down Trellis + Weighted Sum + Post-MLP Short-Conv + Residual!
// Last-arriving expert CTA per 64-channel tile-pair (blockIdx.x) immediately reduces all 8 experts from L2.
// Eliminates 48 n2_moe_reduce launches/token. Grid: (36, 8, 1), Block: (128, 1, 1).
extern "C" __global__ void N2_LAUNCH_BOUNDS(128, 4) n2_moe_dn_reduce_1tok(
    const uint8_t* __restrict__ dn_pay,
    const uint16_t* __restrict__ dn_al,      // [128, 2304] fp16
    const uint4* __restrict__ moe_meta,      // [128]
    const uint32_t* __restrict__ top8_ids,   // [8]
    const float* __restrict__ top8_weights,  // [8]
    const int4* __restrict__ dn_rot,         // [8, 2, DecodeXQ], quantized
    const uint32_t* __restrict__ exp_lut_i8, // [1024]
    float* __restrict__ dn_out,              // [8, 2304]
    const float* __restrict__ sconv_w,       // [2304, 4]
    float* __restrict__ sconv_st,            // [2304, 3]
    const float* __restrict__ resid_in,      // [2304]
    float* __restrict__ hidden_out,          // [2304]
    uint32_t* __restrict__ done_cnt          // [36], zero-initialized (self-resets to 0!)
) {
    const int tile_pair = blockIdx.x * 2;
    const int slot = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int t_in = wid >> 1;
    const int sub  = wid & 1;
    const int lane = tid & 31;

    __shared__ uint32_t s_lut[N2_TRELLIS_LUT];
    __shared__ int4 s_xq[2][n2_launch::DecodeXQ - 1];
    __shared__ float s_red[128];

    stage_trellis_lut<128>(s_lut, exp_lut_i8);
    const int4* xq = dn_rot + ((size_t)slot * 2 + sub) * n2_launch::DecodeXQ;
    if (POLARIS || t_in == 0) load_xq<POLARIS ? 64 : 32, n2_launch::DecodeXQ>(xq, s_xq[sub], lane + t_in * 32);
    const int4 xe = __ldg(xq + n2_launch::DecodeXQ - 1);
    __syncthreads();

    const uint32_t eid = top8_ids[slot];
    const uint4 meta = __ldg(moe_meta + eid);
    const int rate = (int)meta.y;
    const size_t sub_bytes = (size_t)rate * 576ULL;
    const int tile = tile_pair + t_in;
    const uint8_t* sub_ptr = dn_pay + (size_t)meta.w + ((size_t)tile * 2 + sub) * sub_bytes;

    const float part = trellis_subblock_rate1<POLARIS>(sub_ptr, s_xq[sub], xe, s_lut, exp_lut_i8, lane, rate);
    s_red[tid] = part;
    __syncthreads();

    if (sub == 0) {
        const float sum = s_red[tid] + s_red[tid + 32];
        const int row = (tile << 5) + lane;
        const float al = h2f(__ldg(dn_al + (size_t)eid * 2304 + row));
        dn_out[(size_t)slot * 2304 + row] = sum * (al * (1.0f / 36.0f));
    }

    if (!last_block(done_cnt + blockIdx.x, 8) || tid >= 64) return;

    // Plain L2-coherent loads of dn_out (never __ldg on same-kernel writes!)
    const int row = (tile_pair << 5) + tid;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum = __fmaf_rn(top8_weights[k], dn_out[(size_t)k * 2304 + row], sum);
    }
    float* st = sconv_st + row * 3;
    const float h3 = st[0], h2 = st[1], h1 = st[2];
    st[0] = h2; st[1] = h1; st[2] = sum;
    hidden_out[row] = __fmaf_rn(short_conv(sum, h1, h2, h3, sconv_w + (row << 2)), N2_SCONV, resid_in[row]);
}

// ============================================================================
// 17. LM-Head Tier 1 (NF4 g128, 32768 rows), Tier 2 (NF3 g128, 65536 rows),
//     Tier 3 (Trellis r=8, 101696 rows), Tier 0 (FP16 unrotated, 58 rows)
//     Applies final softcap 30 * tanh(x / 30) and scatters via inv_perm!
//
//     Each kernel comes as _t1/_t2/_t4/_t8 for NT tokens: the weights are read once for all of them.
//     x: [NT, 2304], logits: [NT, vocab]. For 3 or 5..7 tokens, use the next size and ignore the rest.
//     (Rows of x that were never written are harmless: a token's logits depend on its own row only.)
// ============================================================================

template <int R, int NT, int COLS, int WPR, bool NF5, int GROUPS, bool PAIRS = false, bool I8 = false>
__device__ __forceinline__ void dense_rows_split(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0,
                                                 const float* __restrict__ x, size_t stride, float4 (*s_x)[NT][32], float (*s_red)[32],
                                                 float (*sum)[NT]);

// Tiers 1 and 2 give each warp 3 of a tile's 18 groups of 128 columns. The warp copies x of its group to shared memory first: reading
// x from global memory would compete with the weights for the texture units.
template <int NT>
__device__ __forceinline__ void head_stage_x(float4 (*s_x)[32], const float* __restrict__ x_rot, int g, int lane) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) s_x[t][lane] = __ldg(reinterpret_cast<const float4*>(x_rot + t * 2304 + (g << 7)) + lane);
    __syncwarp();
}

// Adds up the six warps' parts of 32 rows and writes the logits. All threads call it, after s_red is complete.
template <int NT>
__device__ __forceinline__ void head_write_192(const float (*s_red)[192], const uint32_t* __restrict__ inv_perm, int row,
                                               float* __restrict__ logits_out, int vocab, float softcap) {
    const int tid = threadIdx.x;
    __syncthreads();
    if (tid >= 32) return;
    const uint32_t tok_id = inv_perm ? __ldg(inv_perm + row) : (uint32_t)row;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = s_red[t][tid] + s_red[t][tid + 32] + s_red[t][tid + 64]
                      + s_red[t][tid + 96] + s_red[t][tid + 128] + s_red[t][tid + 160];
        logits_out[(size_t)t * vocab + tok_id] = tanhf(v / softcap) * softcap;
    }
}

// Grid: (1024, 1, 1), Block: (192, 1, 1)
template <int NT>
__device__ __forceinline__ void lmhead_t1_nf4(
    const uint4* __restrict__ pay,
    const uint16_t* __restrict__ sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits_out,
    int vocab,
    float softcap
) {
    __shared__ float4 s_x[6][NT][32];
    __shared__ float s_red[NT * 6][32];
    float sum[1][NT];
    dense_rows_split<1, NT, 2304, 6, false, 3>(pay, sc, blockIdx.x, x_rot, 2304, s_x, s_red, sum);
    if (threadIdx.x >= 32) return;
    const int row = blockIdx.x * 32 + threadIdx.x;
    const uint32_t tok_id = inv_perm ? __ldg(inv_perm + row) : (uint32_t)row;
    #pragma unroll
    for (int t = 0; t < NT; ++t) logits_out[(size_t)t * vocab + tok_id] = tanhf(sum[0][t] / softcap) * softcap;
}

// Grid: (2048, 1, 1), Block: (192, 1, 1)
template <int NT>
__device__ __forceinline__ void lmhead_t2_nf3(
    const uint8_t* __restrict__ pay,
    const uint16_t* __restrict__ sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits_out,
    int vocab,
    float softcap
) {
    const int tile = blockIdx.x; // 0..2047
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
#ifndef N2_BLACKWELL
    // Each pair's four low bits are contiguous in u and its two high bits in hb.
    // NF3 centroids fit in FP16 exactly, so one shared read gives two FP32 operands.
    __shared__ uint32_t table[64];
    if (tid < 64) {
        const int i0 = (tid & 3) | ((tid >> 2) & 4);
        const int i1 = ((tid >> 2) & 3) | ((tid >> 3) & 4);
        table[tid] = f2h(c_NF3[i0]) | ((uint32_t)f2h(c_NF3[i1]) << 16);
    }
    __syncthreads();
#else
    const float lut = c_NF3[lane & 7];
    auto centroid = [&](uint32_t code) { return __shfl_sync(0xFFFFFFFFu, lut, (int)code); };
#endif

    __shared__ float4 s_x[6][NT][32];
    __shared__ float s_red[NT][192];
    // On Pascal keep the three groups in registers until the final six-way reduction.
    constexpr bool local = !POLARIS && !BLACKWELL;
    float totals[NT];
    auto sum = [&](int t) -> float& {
        if constexpr (local) return totals[t];
        else return s_red[t][tid];
    };
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum(t) = 0.0f;

    #pragma unroll 1
    for (int g = wid * 3; g < wid * 3 + 3; ++g) {
        const size_t gg = (size_t)tile * 18 + g;
        const float scale = h2f(__ldg(sc + (gg << 5) + lane));
        const uint8_t* base = pay + gg * 1536ULL;
        head_stage_x<NT>(s_x[wid], x_rot, g, lane);
        float gsum[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) gsum[t] = 0.0f;

        // 16 weights: 2 low bits each in u, the high bits in hb; c4 = column / 4
        auto dot16 = [&](uint32_t u, uint32_t hb, int c4) {
#ifndef N2_BLACKWELL
            // Spread the four high nibbles of hb across bytes. Each byte of
            // a and b now indexes the first and second pair of a float4.
            const uint32_t high = prmt32(hb, hb >> 4, POLARIS ? 0x05010400u : 0x5140u);
            const uint32_t a = (u & 0x0f0f0f0fu) | ((high << 4) & 0x30303030u);
            const uint32_t b = ((u >> 4) & 0x0f0f0f0fu) | ((high << 2) & 0x30303030u);
#endif
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
#ifndef N2_BLACKWELL
                const uint32_t x = table[(a >> (p << 3)) & 63];
                const uint32_t y = table[(b >> (p << 3)) & 63];
                const float w0 = h2f(x), w1 = h2f(x >> 16), w2 = h2f(y), w3 = h2f(y >> 16);
#else
                const uint32_t u8 = u >> (p << 3);
                const uint32_t h4 = hb >> (p << 2);
                const float w0 = centroid(((u8)      & 3u) | (((h4)      & 1u) << 2));
                const float w1 = centroid(((u8 >> 2) & 3u) | (((h4 >> 1) & 1u) << 2));
                const float w2 = centroid(((u8 >> 4) & 3u) | (((h4 >> 2) & 1u) << 2));
                const float w3 = centroid(((u8 >> 6) & 3u) | (((h4 >> 3) & 1u) << 2));
#endif
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 xv = s_x[wid][t][c4 + p];
                    gsum[t] = native_mac(w0, xv.x, gsum[t]);
                    gsum[t] = native_mac(w1, xv.y, gsum[t]);
                    gsum[t] = native_mac(w2, xv.z, gsum[t]);
                    gsum[t] = native_mac(w3, xv.w, gsum[t]);
                }
            }
        };
        if constexpr (NT < 8 || local) {
            const uint4 lo0 = __ldg(reinterpret_cast<const uint4*>(base) + lane);
            const uint4 lo1 = __ldg(reinterpret_cast<const uint4*>(base + 512) + lane);
            const uint4 hi  = __ldg(reinterpret_cast<const uint4*>(base + 1024) + lane);
            const uint32_t lw[8] = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
            const uint32_t hw[4] = { hi.x, hi.y, hi.z, hi.w };
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot16(lw[w], hw[w >> 1] >> ((w & 1) << 4), w << 2);
        } else {    // in two halves: all at once needs more than 64 registers
            #pragma unroll 1
            for (int hf = 0; hf < 2; ++hf) {
                const uint4 lo = __ldg(reinterpret_cast<const uint4*>(base + hf * 512) + lane);
                const uint2 hi = __ldg(reinterpret_cast<const uint2*>(base + 1024) + lane * 2 + hf);
                const uint32_t lw[4] = { lo.x, lo.y, lo.z, lo.w };
                const uint32_t hw[2] = { hi.x, hi.y };
                #pragma unroll
                for (int w = 0; w < 4; ++w) dot16(lw[w], hw[w >> 1] >> ((w & 1) << 4), (hf * 4 + w) << 2);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) sum(t) = __fmaf_rn(gsum[t], scale, sum(t));
        __syncwarp();     // finish reading this group before head_stage_x reuses it
    }
    if constexpr (local) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) s_red[t][tid] = totals[t];
    }
    head_write_192<NT>(s_red, inv_perm, 32768 + (tile << 5) + lane, logits_out, vocab, softcap);
}

// Grid: (ceil(3178 / TILES), 1, 1), Block: (128, 1, 1), 32 rows per tile, one warp per 576 columns.
template <int NT, int TILES>
__device__ __forceinline__ void lmhead_t3_trellis_r8(
    const uint8_t* __restrict__ pay,
    const uint16_t* __restrict__ al,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ vocab_lut_i8, // [1024]
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits_out,
    int n_rows,                                // 101696
    int vocab,
    float softcap
) {
    const int tid = threadIdx.x;      // 0..127
    const int sub = tid >> 5;         // 0..3
    const int lane = tid & 31;

    __shared__ uint32_t s_lut[N2_TRELLIS_LUT];
    __shared__ int4 s_xq[4][NT][36];
    __shared__ int32_t s_x128[4][NT];
    __shared__ float s_red[128];      // one token at a time: more shared memory would mean fewer blocks at once
    stage_trellis_lut<128>(s_lut, vocab_lut_i8);
    float x_sc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4 e = quantize_576(reinterpret_cast<const float4*>(x_rot + t * 2304) + sub * 144, s_xq[sub][t], lane);
        x_sc[t] = __int_as_float(e.x);
        if (lane == 0) s_x128[sub][t] = e.y;
    }
    __syncthreads();

    #pragma unroll 1
    for (int i = 0; i < TILES; ++i) {
        const int tile = blockIdx.x * TILES + i;
        if ((tile << 5) >= n_rows) break;
        TrellisReader<8, POLARIS && NT == 1> reader(pay + ((size_t)tile * 4 + sub) * 4608ULL, lane);
        int32_t acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = -s_x128[sub][t];
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
            uint32_t h[16];
            reader.next(k, h);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t w[4];
                // The eight-token projection needs the registers for its dot products.
                constexpr bool cached = !POLARIS && !BLACKWELL && NT <= 4;
                w[0] = trellis_decode<cached>(h[q * 4], s_lut, vocab_lut_i8);
                #pragma unroll
                for (int j = 1; j < 4; ++j) w[j] = trellis_decode(h[q * 4 + j], s_lut);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int4 x = s_xq[sub][t][k * 4 + q];
                    acc[t] = trellis_dot4(w[3], x.w, trellis_dot4(w[2], x.z, trellis_dot4(w[1], x.y, trellis_dot4(w[0], x.x, acc[t]))));
                }
            }
        }

        const int row = (tile << 5) + lane;
        const bool writes = tid < 32 && row < n_rows;
        const float a = writes ? h2f(__ldg(al + row)) * (1.0f / 36.0f) : 0.0f;
        const uint32_t tok_id = writes ? __ldg(inv_perm + (98304u + row)) : 0u;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            s_red[tid] = __fmul_rn((float)acc[t], x_sc[t]);
            __syncthreads();
            if (writes) {
                const float sum = s_red[lane] + s_red[lane + 32] + s_red[lane + 64] + s_red[lane + 96];
                logits_out[(size_t)t * vocab + tok_id] = tanhf((sum * a) / softcap) * softcap;
            }
            __syncthreads();
        }
    }
}

// Grid: (58, 1, 1), Block: (128, 1, 1)
template <int NT>
__device__ __forceinline__ void lmhead_t0_ctrl(
    const uint16_t* __restrict__ t0_w,     // [58, 2304] fp16
    const float* __restrict__ x_norm,      // [NT, 2304] unrotated!
    const uint32_t* __restrict__ inv_perm, // offset 200000
    float* __restrict__ logits_out,
    int vocab,
    float softcap
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* wp = t0_w + (size_t)row * 2304;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int c = tid * 4; c < 2304; c += 512) {
        const uint2 w4 = *reinterpret_cast<const uint2*>(wp + c);
        const float w0 = h2f(w4.x & 0xFFFFu), w1 = h2f(w4.x >> 16), w2 = h2f(w4.y & 0xFFFFu), w3 = h2f(w4.y >> 16);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x_norm + t * 2304 + c);
            acc[t] = __fmaf_rn(w0, xv.x, acc[t]);
            acc[t] = __fmaf_rn(w1, xv.y, acc[t]);
            acc[t] = __fmaf_rn(w2, xv.z, acc[t]);
            acc[t] = __fmaf_rn(w3, xv.w, acc[t]);
        }
    }
    __shared__ float s_red[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float wsum = warp_sum(acc[t]);
        if (lane == 0) s_red[t][wid] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t tok_id = inv_perm ? __ldg(inv_perm + (200000u + row)) : (uint32_t)(32768 + row);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3];
            logits_out[(size_t)t * vocab + tok_id] = tanhf(v / softcap) * softcap;
        }
    }
}

#define N2_LMHEAD(NT, ...) \
extern "C" __global__ void __VA_ARGS__ n2_lmhead_t1_nf4_t##NT(const uint4* pay, const uint16_t* sc, const float* x_rot, const uint32_t* inv_perm, \
                                                  float* logits_out, int vocab, float softcap) { \
    lmhead_t1_nf4<NT>(pay, sc, x_rot, inv_perm, logits_out, vocab, softcap); \
} \
extern "C" __global__ void __VA_ARGS__ n2_lmhead_t2_nf3_t##NT(const uint8_t* pay, const uint16_t* sc, const float* x_rot, const uint32_t* inv_perm, \
                                                  float* logits_out, int vocab, float softcap) { \
    lmhead_t2_nf3<NT>(pay, sc, x_rot, inv_perm, logits_out, vocab, softcap); \
} \
extern "C" __global__ void n2_lmhead_t3_trellis_t##NT(const uint8_t* pay, const uint16_t* al, const float* x_rot, const uint32_t* vocab_lut_i8, \
                                                      const uint32_t* inv_perm, float* logits_out, int n_rows, int vocab, float softcap) { \
    lmhead_t3_trellis_r8<NT, NT == 8 ? n2_launch::HeadTiles8 : n2_launch::HeadTiles>(pay, al, x_rot, vocab_lut_i8, inv_perm, logits_out, n_rows, vocab, softcap); \
} \
extern "C" __global__ void n2_lmhead_t0_ctrl_t##NT(const uint16_t* t0_w, const float* x_norm, const uint32_t* inv_perm, \
                                                   float* logits_out, int vocab, float softcap) { \
    lmhead_t0_ctrl<NT>(t0_w, x_norm, inv_perm, logits_out, vocab, softcap); \
}
N2_LMHEAD(1)
N2_LMHEAD(2)
N2_LMHEAD(4)
#ifdef N2_BLACKWELL
N2_LMHEAD(8)
#elif !defined(__HIP__)
N2_LMHEAD(8, N2_LAUNCH_BOUNDS(192, 4))
#endif

// Fast GPU Argmax over 200,058 logits (returns argmax_id + top1 val without copying 800 KB to CPU!)
// Grid: (n_blks, n_tok, 1), then (1, n_tok, 1)
extern "C" __global__ void n2_argmax_stage1(
    const float* __restrict__ logits,      // [n_tok, vocab_size]
    float* __restrict__ blk_vals,          // [n_tok, n_blks]
    uint32_t* __restrict__ blk_ids,
    int vocab_size
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;
    const float* row = logits + (size_t)blockIdx.y * vocab_size;

    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = __ldg(row + i);
        if (v > best_v || (v == best_v && (uint32_t)i < best_i)) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, m);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; uint32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) { fv = sv[w]; fi = si[w]; }
        }
        blk_vals[blockIdx.y * gridDim.x + bid] = fv;
        blk_ids[blockIdx.y * gridDim.x + bid] = fi;
    }
}

extern "C" __global__ void n2_argmax_stage2(
    const float* __restrict__ blk_vals,
    const uint32_t* __restrict__ blk_ids,
    uint32_t* __restrict__ out_id,         // [n_tok]
    float* __restrict__ out_val,           // [n_tok]
    int* __restrict__ d_pos_inc,
    int n_blks
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float best_v = -1e30f;
    uint32_t best_i = 0;
    const int tok = blockIdx.y;
    for (int i = tid; i < n_blks; i += blockDim.x) {
        float v = blk_vals[tok * n_blks + i];
        uint32_t id = blk_ids[tok * n_blks + i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, m);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; uint32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) { fv = sv[w]; fi = si[w]; }
        }
        out_id[tok] = fi;
        out_val[tok] = fv;
        if (d_pos_inc) *d_pos_inc += 1;
    }
}

extern "C" __global__ void n2_inc_pos(int* __restrict__ d_pos_ptr) {
    if (threadIdx.x == 0) *d_pos_ptr += 1;
}

// ============================================================================
// 17b. On-GPU Top-K / Top-P / Temperature / Repetition-Penalty Sampler
//      Eliminates 800 KB/tok (and up to 6.4 MB/spec-round) PCIe DtoH copies + CPU 200K scans!
//      Same steps as sampler.h: rep_penalty once per unique recent token, 17.5*temp cutoff,
//      (logit desc, id asc) tie-breaking, top-k, top-p, and uniform u*cum draw.
//      If none or >4096 candidates survive the cutoff, sets out[1]=1 for CPU fallback.
// ============================================================================
#define N2_SAMPLE_MAX_CAND 4096

// Stage 1: Apply repetition penalty to deduplicated recent IDs (<=64) and check if argmax was penalized.
// Grid: (1, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void n2_sample_rep_init(
    float* __restrict__ logits,
    const uint32_t* __restrict__ recent,    // deduplicated recent IDs (host-mapped or device)
    int n_recent,
    float rep_penalty,
    int vocab,
    const uint32_t* __restrict__ d_arg_id,
    const float* __restrict__ d_arg_val,
    uint32_t* __restrict__ d_cand_cnt,
    float* __restrict__ d_sample_max,
    int* __restrict__ d_need_max
) {
    __shared__ int s_hit;
    const int tid = threadIdx.x;
    if (tid == 0) s_hit = 0;
    __syncthreads();
    if (rep_penalty > 1.0f && tid < n_recent) {
        const uint32_t t = recent[tid];
        if (t < (uint32_t)vocab) {
            const float v = logits[t];
            logits[t] = v > 0.0f ? __fdiv_rn(v, rep_penalty) : (v * rep_penalty);
            if (t == *d_arg_id) s_hit = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        *d_cand_cnt = 0u;
        *d_sample_max = s_hit ? -1e30f : *d_arg_val;
        *d_need_max = s_hit;
    }
}

// Stage 2: Recompute exact max ONLY if argmax was penalized (~1-2% of tokens; otherwise exits in 10 ns!).
// Grid: (128, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void n2_sample_find_max(
    const float* __restrict__ logits,
    int vocab,
    const int* __restrict__ d_need_max,
    float* __restrict__ blk_max
) {
    if (!(*d_need_max)) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int stride = gridDim.x * 256;
    float mx = -1e30f;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += stride) mx = fmaxf(mx, __ldg(logits + i));
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, m));
    __shared__ float sv[8];
    if (lane == 0) sv[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = sv[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, sv[w]);
        blk_max[blockIdx.x] = fm;
    }
}

// Stage 3: Compact all tokens with logit > max - 17.5 * temp using warp-aggregated atomics.
// Grid: (128, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void n2_sample_compact(
    const float* __restrict__ logits,
    int vocab,
    float temp,
    const int* __restrict__ d_need_max,
    const float* __restrict__ d_sample_max,
    const float* __restrict__ blk_max,
    uint32_t* __restrict__ d_cand_cnt,
    float* __restrict__ d_cand_val,
    uint32_t* __restrict__ d_cand_id
) {
    __shared__ float s_mx;
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid < 32) {
        float mx;
        if (*d_need_max) {
            mx = fmaxf(fmaxf(blk_max[lane], blk_max[lane + 32]), fmaxf(blk_max[lane + 64], blk_max[lane + 96]));
            #pragma unroll
            for (int m = 16; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
        } else {
            mx = *d_sample_max;
        }
        if (lane == 0) s_mx = mx;
    }
    __syncthreads();
    const float limit = s_mx - 17.5f * temp;
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += stride) {
        const float v = __ldg(logits + i);
        const bool keep = (v > limit);
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            const int cnt = __popc(mask);
            const int first = __ffs(mask) - 1;
            uint32_t base = 0u;
            if (lane == first) base = atomicAdd(d_cand_cnt, (uint32_t)cnt);
            base = __shfl_sync(0xFFFFFFFFu, base, first);
            if (keep) {
                const uint32_t pos = base + (uint32_t)__popc(mask & ((1u << lane) - 1u));
                if (pos < N2_SAMPLE_MAX_CAND) {
                    d_cand_val[pos] = v;
                    d_cand_id[pos] = (uint32_t)i;
                }
            }
        }
    }
}

// Stage 4: Bitonic sort <=4096 surviving candidates in shared memory, apply top-k & top-p, sample with uniform u.
// Grid: (1, 1, 1), Block: (256, 1, 1). Writes out[0]=token_id, out[1]=1 if the CPU has to choose.
extern "C" __global__ void n2_sample_select(
    const uint32_t* __restrict__ d_cand_cnt,
    const float* __restrict__ d_cand_val,
    const uint32_t* __restrict__ d_cand_id,
    float temp,
    float top_p,
    int top_k,
    float u,
    uint32_t* __restrict__ out
) {
    const int tid = threadIdx.x;
    const uint32_t cnt = *d_cand_cnt;
    if (cnt == 0u || cnt > N2_SAMPLE_MAX_CAND) {
        if (tid == 0) { out[0] = 0u; out[1] = 1u; }
        return;
    }
    int N = 2;
    while (N < (int)cnt) N <<= 1;

    __shared__ float s_v[N2_SAMPLE_MAX_CAND];
    __shared__ uint32_t s_i[N2_SAMPLE_MAX_CAND];

    for (int i = tid; i < N; i += 256) {
        if (i < (int)cnt) { s_v[i] = d_cand_val[i]; s_i[i] = d_cand_id[i]; }
        else { s_v[i] = -1e38f; s_i[i] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    // Parallel bitonic sort: descending by logit, ascending by token id on ties (exact sampler::better!)
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < N; idx += 256) {
                const int ixj = idx ^ j;
                if (ixj > idx) {
                    const bool desc = ((idx & k) == 0);
                    const float va = s_v[idx], vb = s_v[ixj];
                    const uint32_t ia = s_i[idx], ib = s_i[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (desc ? !a_better : a_better) {
                        s_v[idx] = vb; s_v[ixj] = va;
                        s_i[idx] = ib; s_i[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n_use = (top_k > 0 && top_k < (int)cnt) ? top_k : (int)cnt;
    const float mx = s_v[0];
    __syncthreads();  // All warps must read the maximum before thread 0 overwrites it with exp(0).
    // --use_fast_math makes expf and ordinary division approximate. Round the exponential back to FP32.
    for (int i = tid; i < n_use; i += 256)
        s_v[i] = __double2float_rn(exp((double)__fdiv_rn(s_v[i] - mx, temp)));
    __syncthreads();

    // Accumulate in the same order as sampler::sample. A different order can move the top-p boundary.
    __shared__ float s_sum;
    if (tid == 0) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < n_use; ++i) sum += s_v[i];
        s_sum = sum;
    }
    __syncthreads();
    for (int i = tid; i < n_use; i += 256) s_v[i] = __fdiv_rn(s_v[i], s_sum);
    __syncthreads();

    if (tid == 0) {
        float cum = 0.0f;
        int keep = 0;
        while (keep < n_use && !(keep && cum >= top_p)) cum += s_v[keep++];
        const float r = u * cum;
        float acc = 0.0f;
        uint32_t pick = s_i[0];
        for (int i = 0; i < keep; ++i) {
            acc += s_v[i];
            if (r <= acc) { pick = s_i[i]; break; }
        }
        out[0] = pick;
        out[1] = 0u;
    }
}

// ============================================================================
// CHUNKED PREFILL KERNELS
// A chunk of T prompt tokens at positions pos_base .. pos_base+T-1 goes through each pass together.
// Tensors are [T, ...] with the token index in blockIdx.y (or .z). Every token does exactly the same
// arithmetic as the single-token kernels above, so a chunked prefill matches token-by-token prefill.
//
// Cross-token state:
//  - Short convs (k/v/o/mlp) read the previous 3 conv INPUTS: inside the chunk from the [T, C] input
//    tensor, before it from the sconv state. n2_sconv_state_commit then stores the chunk's last 3 inputs.
//  - The chunk's own K/V go to a staging buffer [T, 8, 128] that the chunk attention reads for
//    t >= pos_base. n2_kv_commit_chunk copies them into the cache afterwards, so writing the chunk can
//    never overwrite sliding-window ring entries that an earlier query of the same chunk still needs.
// ============================================================================

// Conv input at chunk index i (may be negative: then it comes from the 3-entry history state).
__device__ __forceinline__ float sconv_hist(const float* __restrict__ x, size_t tok_stride,
                                            const float* __restrict__ st, int ch, int i) {
    return (i >= 0) ? x[(size_t)i * tok_stride + ch] : st[ch * 3 + (3 + i)];
}

// The batch kernel would quantize each query in all 16 splits. Pack it here once: q_ready gets [24, 128] bytes and
// [24] float scales per token. Each projection load feeds a group of heads.
#define N2_Q_PACK (24 * 32 + 24)       // words per token (engine: Q_PACK)
__device__ __forceinline__ void prep_prompt_queries(
    const float* q_raw, const float* rel_raw, const float* xn, const float* q_scale, const float* rel_scale,
    const float* rel_proj_T, const float* sink_w, float* q_ready, float* rel_bias_out, float* sink_out,
    float qk_clip, float rel_clip, float log_scale, float eps, int tok, int block, int pos
) {
    constexpr int NH = 8;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h0 = block * NH, row0 = tok * 24 + h0;
    __shared__ float red[NH][4], mx[NH][4], rel[NH][16];

    float qv[NH];
    #pragma unroll
    for (int i = 0; i < NH; ++i) {
        const int d = (h0 + i) * 128 + tid;
        qv[i] = __ldg(q_raw + tok * 3072 + d) * __ldg(q_scale + d);
        float am = fabsf(qv[i]);
        #pragma unroll
        for (int k = 16; k > 0; k >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, k));
        const float sq = warp_sum(qv[i] * qv[i]);
        if (lane == 0) { red[i][wid] = sq; mx[i][wid] = am; }
    }
    const int d = h0 * 16 + tid;
    const float rv = __ldg(rel_raw + tok * 384 + d) * __ldg(rel_scale + d);
    float rsq = rv * rv;
    #pragma unroll
    for (int k = 8; k > 0; k >>= 1) rsq += __shfl_xor_sync(0xFFFFFFFFu, rsq, k);
    const float rf = fminf(1.0f, rel_clip / (sqrtf(rsq) + eps)) * log_scale;
    rel[tid / 16][tid % 16] = rv * rf;
    __syncthreads();

#if defined(__HIP__) || (!defined(N2_BLACKWELL) && __CUDA_ARCH__ == 610)
    // Evaluate all eight prompt-head factors together, then broadcast by lane.
    // Preserve the original order and both FP32 products before rounding.
    {
        const int i = lane & 7;
        const float norm = sqrtf(red[i][0] + red[i][1] + red[i][2] + red[i][3]);
        const float f = fminf(1.0f, qk_clip / (norm + eps)) * log_scale;
        const float am = fmaxf(fmaxf(mx[i][0], mx[i][1]), fmaxf(mx[i][2], mx[i][3])) * f;
        const float inv = am > 1e-12f ? 127.0f / am : 0.0f;
        float* pack = q_ready + tok * N2_Q_PACK;
        if (tid < NH) pack[24 * 32 + h0 + i] = am > 1e-12f ? am * (1.0f / 127.0f) : 1.0f;
        #pragma unroll
        for (int j = 0; j < NH; ++j) {
            const float q = qv[j] * __shfl_sync(0xffffffffu, f, j);
            const float z = q * __shfl_sync(0xffffffffu, inv, j);
            reinterpret_cast<int8_t*>(pack)[(h0 + j) * 128 + tid] = (int8_t)max(-127, min(127, __float2int_rn(z)));
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < NH; ++i) {
        const float norm = sqrtf(red[i][0] + red[i][1] + red[i][2] + red[i][3]);
        const float f = fminf(1.0f, qk_clip / (norm + eps)) * log_scale;
        const float q = qv[i] * f;
        // f is nonnegative and common to all dimensions. Scaling the maximum gives the same rounded maximum.
        const float am = fmaxf(fmaxf(mx[i][0], mx[i][1]), fmaxf(mx[i][2], mx[i][3])) * f;
        const float inv = am > 1e-12f ? 127.0f / am : 0.0f;
        float* pack = q_ready + tok * N2_Q_PACK;
        reinterpret_cast<int8_t*>(pack)[(h0 + i) * 128 + tid] = (int8_t)max(-127, min(127, __float2int_rn(q * inv)));
        if (tid == 0) pack[24 * 32 + h0 + i] = am > 1e-12f ? am * (1.0f / 127.0f) : 1.0f;
    }
#endif
    // On Polaris a query can only use distances 0..pos. Round up to a wave of
    // adjacent pairs and keep just two heads live to limit register pressure.
    constexpr int heads = POLARIS ? 2 : NH;
    const int pairs = POLARIS ? min(512, (pos / 128 + 1) * 64) : 512;
    #pragma unroll 1
    for (int col = tid; col < pairs; col += 128) {
        // On Blackwell, consecutive lanes read consecutive rows in each half of the table.
        const int ca = BLACKWELL ? col : 2 * col;
        const int cb = BLACKWELL ? col + 512 : 2 * col + 1;
        #pragma unroll 1
        for (int first = 0; first < NH; first += heads) {
            float2 acc[heads] = {};
            #pragma unroll
            for (int k = 0; k < 16; k += 4) {       // rel_proj_T: [1024, 16]
                const float4 a = __ldg(reinterpret_cast<const float4*>(rel_proj_T) + ca * 4 + k / 4);
                const float4 b = __ldg(reinterpret_cast<const float4*>(rel_proj_T) + cb * 4 + k / 4);
                const float x[4] = { a.x, a.y, a.z, a.w }, y[4] = { b.x, b.y, b.z, b.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int i = 0; i < heads; ++i) {
                        acc[i].x = __fmaf_rn(rel[first + i][k + j], x[j], acc[i].x);
                        acc[i].y = __fmaf_rn(rel[first + i][k + j], y[j], acc[i].y);
                    }
            }
            #pragma unroll
            for (int i = 0; i < heads; ++i) {
                if constexpr (BLACKWELL) {
                    rel_bias_out[(row0 + first + i) * 1024 + ca] = acc[i].x;
                    rel_bias_out[(row0 + first + i) * 1024 + cb] = acc[i].y;
                } else {
                    reinterpret_cast<float2*>(rel_bias_out)[(row0 + first + i) * 512 + col] = acc[i];
                }
            }
        }
    }
    __syncthreads();      // reuse red for sink sums
    float sum[NH] = {};
    #pragma unroll 1
    for (int c = tid * 4; c < 2304; c += 512) {
        const float4 x = *reinterpret_cast<const float4*>(xn + c);
        #pragma unroll
        for (int i = 0; i < NH; ++i) {
            const float4 w = *reinterpret_cast<const float4*>(sink_w + (h0 + i) * 2304 + c);
            sum[i] = __fmaf_rn(x.x, w.x, sum[i]);
            sum[i] = __fmaf_rn(x.y, w.y, sum[i]);
            sum[i] = __fmaf_rn(x.z, w.z, sum[i]);
            sum[i] = __fmaf_rn(x.w, w.w, sum[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < NH; ++i) {
        const float x = warp_sum(sum[i]);
        if (lane == 0) red[i][wid] = x;
    }
    __syncthreads();
    if (tid < NH) sink_out[row0 + tid] = red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3];
}

// Q/REL/SINK prep + K/V short conv + clip/norm + KV quantization into the chunk staging buffer.
// Grid: (3 or 24 query blocks + 16 K/V blocks, T, 1), Block: (128, 1, 1).
template <bool PACKED>
__device__ __forceinline__ void kv_qkv_prep_chunk(
    const float* __restrict__ q_raw,         // [T, 3072]
    const float* __restrict__ rel_raw,       // [T, 384]
    const float* __restrict__ k_raw,         // [T, 1024]
    const float* __restrict__ v_raw,         // [T, 1024]
    const float* __restrict__ x_norm,        // [T, x_stride]
    const float* __restrict__ q_scale,
    const float* __restrict__ rel_scale,
    const float* __restrict__ rel_proj_T,    // [1024, 16]
    const float* __restrict__ sink_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ k_dyn_wp,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ v_dyn_wp,
    const float* __restrict__ k_sconv_st,    // [1024, 3] (read only)
    const float* __restrict__ v_sconv_st,
    float* __restrict__ q_ready,             // [T, 3072] or packed bytes and scales
    float* __restrict__ rel_bias_out,        // packed: the bias [T, 24, 1024], otherwise the state it is computed from [T, 24, 16]
    float* __restrict__ sink_out,            // [T, 24]
    void* __restrict__ k_stage,              // [T, 8, 128|64]
    void* __restrict__ v_stage,
    float* __restrict__ k_stage_sc,          // [T, 8] (q8) or [T, 8, 4] 8-bit codes (q4)
    float* __restrict__ v_stage_sc,
    int is_sliding,
    int kv_mode,
    int pos_base,
    int x_stride,
    float qk_clip,
    float rel_clip,
    float eps,
    const int* __restrict__ d_pos_ptr
) {
    int tok = blockIdx.y, block = blockIdx.x;
    if constexpr (PACKED && BLACKWELL) {
        // Process adjacent tokens for each head group to reuse cached weights.
        const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
        tok = linear % gridDim.y;
        block = linear / gridDim.y;
    }
    const int pos = (d_pos_ptr ? *d_pos_ptr : pos_base) + tok;
    float log_scale = 1.0f;
    if (!is_sliding) {
        float ratio = (float)(pos + 1) * (1.0f / 8192.0f);
        if (ratio > 1.0f) log_scale = __fmaf_rn(0.1f, logf(ratio), 1.0f);
    }
    const int bid = block + (PACKED ? 24 - 3 : 0);   // K and V always use IDs 24..39
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xn = x_norm + (size_t)tok * x_stride;

    __shared__ float s_red[4];

    if (bid < 24) {
        if constexpr (PACKED) {
            prep_prompt_queries(q_raw, rel_raw, xn, q_scale, rel_scale, rel_proj_T, sink_w, q_ready, rel_bias_out, sink_out,
                                qk_clip, rel_clip, log_scale, eps, tok, block, pos);
            return;
        }
        int h = bid;
        int idx = (h << 7) + tid;
        float qv = q_raw[(size_t)tok * 3072 + idx] * __ldg(q_scale + idx);
        float qsq = warp_sum(qv * qv);
        if (lane == 0) s_red[wid] = qsq;
        __syncthreads();
        float qnorm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        float qf = fminf(1.0f, qk_clip / (qnorm + eps)) * log_scale;
        q_ready[(size_t)tok * 3072 + idx] = qv * qf;

        if (tid < 16) {
            float rv = rel_raw[(size_t)tok * 384 + (h << 4) + tid] * __ldg(rel_scale + (h << 4) + tid);
            float rsq = rv * rv;
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 8);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 4);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 2);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 1);
            float rf = fminf(1.0f, rel_clip / (sqrtf(rsq) + eps)) * log_scale;
            rel_bias_out[((size_t)tok * 24 + h) * 16 + tid] = rv * rf;
        }
        __syncthreads();

        const float* sw = sink_w + (size_t)h * 2304;
        float sacc = 0.0f;
        for (int c = tid * 4; c < 2304; c += 512) {
            float4 xv = *reinterpret_cast<const float4*>(xn + c);
            float4 wv = *reinterpret_cast<const float4*>(sw + c);
            sacc = __fmaf_rn(xv.x, wv.x, sacc);
            sacc = __fmaf_rn(xv.y, wv.y, sacc);
            sacc = __fmaf_rn(xv.z, wv.z, sacc);
            sacc = __fmaf_rn(xv.w, wv.w, sacc);
        }
        float swsum = warp_sum(sacc);
        __syncthreads();
        if (lane == 0) s_red[wid] = swsum;
        __syncthreads();
        if (tid == 0) sink_out[(size_t)tok * 24 + h] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        return;
    }

    const int is_v = (bid >= 32) ? 1 : 0;
    const int kh = is_v ? (bid - 32) : (bid - 24);
    const int ch = (kh << 7) + tid;
    const float* raw = is_v ? v_raw : k_raw;
    const float* st = is_v ? v_sconv_st : k_sconv_st;
    float x0 = raw[(size_t)tok * 1024 + ch];
    float h1 = sconv_hist(raw, 1024, st, ch, tok - 1);
    float h2 = sconv_hist(raw, 1024, st, ch, tok - 2);
    float h3 = sconv_hist(raw, 1024, st, ch, tok - 3);

    float conv_val = 0.0f;
    if (is_sliding) {
        conv_val = __fmul_rn(short_conv(x0, h1, h2, h3, (is_v ? v_conv_w : k_conv_w) + (ch << 2)), N2_SCONV);
    } else {
        const float* xn_kv = xn + (is_v ? 4608 : 2304);
        const float* wp = (is_v ? v_dyn_wp : k_dyn_wp) + (size_t)(kh * 4) * 2304;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int c = tid * 4; c < 2304; c += 512) {
            float4 xv = *reinterpret_cast<const float4*>(xn_kv + c);
            float4 w0 = *reinterpret_cast<const float4*>(wp + c);
            float4 w1 = *reinterpret_cast<const float4*>(wp + 2304 + c);
            float4 w2 = *reinterpret_cast<const float4*>(wp + 4608 + c);
            float4 w3 = *reinterpret_cast<const float4*>(wp + 6912 + c);
            d0 = __fmaf_rn(xv.x, w0.x, __fmaf_rn(xv.y, w0.y, __fmaf_rn(xv.z, w0.z, __fmaf_rn(xv.w, w0.w, d0))));
            d1 = __fmaf_rn(xv.x, w1.x, __fmaf_rn(xv.y, w1.y, __fmaf_rn(xv.z, w1.z, __fmaf_rn(xv.w, w1.w, d1))));
            d2 = __fmaf_rn(xv.x, w2.x, __fmaf_rn(xv.y, w2.y, __fmaf_rn(xv.z, w2.z, __fmaf_rn(xv.w, w2.w, d2))));
            d3 = __fmaf_rn(xv.x, w3.x, __fmaf_rn(xv.y, w3.y, __fmaf_rn(xv.z, w3.z, __fmaf_rn(xv.w, w3.w, d3))));
        }
        __shared__ float s_dp[4][4];
        float wd0 = warp_sum(d0), wd1 = warp_sum(d1), wd2 = warp_sum(d2), wd3 = warp_sum(d3);
        if (lane == 0) { s_dp[wid][0] = wd0; s_dp[wid][1] = wd1; s_dp[wid][2] = wd2; s_dp[wid][3] = wd3; }
        __syncthreads();
        float dyn0 = s_dp[0][0] + s_dp[1][0] + s_dp[2][0] + s_dp[3][0];
        float dyn1 = s_dp[0][1] + s_dp[1][1] + s_dp[2][1] + s_dp[3][1];
        float dyn2 = s_dp[0][2] + s_dp[1][2] + s_dp[2][2] + s_dp[3][2];
        float dyn3 = s_dp[0][3] + s_dp[1][3] + s_dp[2][3] + s_dp[3][3];
        const float* sw = (is_v ? v_conv_w : k_conv_w);
        float t0 = sw[ch] + dyn0;
        float t1 = sw[ch + 1024] + dyn1;
        float t2 = sw[ch + 2048] + dyn2;
        float t3 = sw[ch + 3072] + dyn3;
        float acc = __fmaf_rn(h3, t3, x0);
        acc = __fmaf_rn(h2, t2, acc);
        acc = __fmaf_rn(h1, t1, acc);
        acc = __fmaf_rn(x0, t0, acc);
        conv_val = acc * (1.0f / 3.0f);
    }

    float sq = warp_sum(conv_val * conv_val);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    float tot_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float final_v;
    if (!is_v) final_v = conv_val * fminf(1.0f, qk_clip / (sqrtf(tot_sq) + eps));
    else final_v = conv_val * rsqrtf(__fmaf_rn(tot_sq, 1.0f / 128.0f, eps));
    __syncthreads();

    size_t row_idx = (size_t)tok * 8 + kh;
    if (kv_mode == 0) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(is_v ? v_stage : k_stage) + row_idx * 128;
        dst[tid] = f2h(final_v);
    } else if (kv_mode == 1) {
        float amax = fabsf(final_v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (lane == 0) s_red[wid] = amax;
        __syncthreads();
        float gmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        float scale = (gmax > 1e-12f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
        float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(final_v * inv_s)));
        int8_t* dst = reinterpret_cast<int8_t*>(is_v ? v_stage : k_stage) + row_idx * 128;
        dst[tid] = (int8_t)q;
        if (tid == 0) (is_v ? v_stage_sc : k_stage_sc)[row_idx] = scale;
    } else {
        float amax = fabsf(final_v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint32_t sc = sc8_encode(amax * (1.0f / 7.0f));
        const float inv_s = 1.0f / sc8_decode(sc);
        int q = max(-7, min(7, __float2int_rn(final_v * inv_s))) + 8;
        __shared__ uint8_t s_q4[128];
        s_q4[tid] = (uint8_t)q;
        __syncthreads();
        if (tid < 64) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? v_stage : k_stage) + row_idx * 64;
            dst[tid] = (uint8_t)((s_q4[tid * 2] & 15u) | ((s_q4[tid * 2 + 1] & 15u) << 4));
        }
        if (lane == 0) reinterpret_cast<uint8_t*>(is_v ? v_stage_sc : k_stage_sc)[row_idx * 4 + wid] = (uint8_t)sc;
    }
}

// Keep the small-batch and FP16 paths free of the prompt kernel's extra instructions and shared memory.
#define N2_KV_PREP(NAME, PACKED) \
extern "C" __global__ void NAME( \
    const float* __restrict__ q_raw, const float* __restrict__ rel_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw, \
    const float* __restrict__ x_norm, const float* __restrict__ q_scale, const float* __restrict__ rel_scale, \
    const float* __restrict__ rel_proj_T, const float* __restrict__ sink_w, \
    const float* __restrict__ k_conv_w, const float* __restrict__ k_dyn_wp, const float* __restrict__ v_conv_w, \
    const float* __restrict__ v_dyn_wp, const float* __restrict__ k_sconv_st, const float* __restrict__ v_sconv_st, \
    float* __restrict__ q_ready, float* __restrict__ rel_bias_out, float* __restrict__ sink_out, \
    void* __restrict__ k_stage, void* __restrict__ v_stage, float* __restrict__ k_stage_sc, float* __restrict__ v_stage_sc, \
    int is_sliding, int kv_mode, int pos_base, int x_stride, float qk_clip, float rel_clip, float eps, \
    const int* __restrict__ d_pos_ptr \
) { \
    kv_qkv_prep_chunk<PACKED>(q_raw, rel_raw, k_raw, v_raw, x_norm, q_scale, rel_scale, rel_proj_T, sink_w, \
                              k_conv_w, k_dyn_wp, v_conv_w, v_dyn_wp, k_sconv_st, v_sconv_st, q_ready, rel_bias_out, sink_out, \
                              k_stage, v_stage, k_stage_sc, v_stage_sc, is_sliding, kv_mode, pos_base, x_stride, qk_clip, rel_clip, eps, d_pos_ptr); \
}
N2_KV_PREP(n2_kv_qkv_prep_chunk, false)
N2_KV_PREP(n2_kv_qkv_prep_prompt, true)
#undef N2_KV_PREP

// Copy n floats (also from mapped host memory). Grid: ceil(n / 256), Block: 256.
extern "C" __global__ void n2_copy_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Copy the chunk's staged K/V into the cache. Grid: (8, T, 1), Block: (128, 1, 1).
extern "C" __global__ void n2_kv_commit_chunk(
    const void* __restrict__ k_stage, const void* __restrict__ v_stage,
    const float* __restrict__ k_stage_sc, const float* __restrict__ v_stage_sc,
    void* __restrict__ k_cache, void* __restrict__ v_cache,
    float* __restrict__ k_cache_sc, float* __restrict__ v_cache_sc,
    int is_sliding, int kv_cap, int kv_mode, int pos_base
) {
    const int kh = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos_base + tok;
    const int slot = is_sliding ? (pos & (kv_cap - 1)) : pos;
    const size_t src = (size_t)tok * 8 + kh, dst = (size_t)slot * 8 + kh;
    if (kv_mode == 0) {
        reinterpret_cast<uint16_t*>(k_cache)[dst * 128 + tid] = reinterpret_cast<const uint16_t*>(k_stage)[src * 128 + tid];
        reinterpret_cast<uint16_t*>(v_cache)[dst * 128 + tid] = reinterpret_cast<const uint16_t*>(v_stage)[src * 128 + tid];
    } else if (kv_mode == 1) {
        reinterpret_cast<int8_t*>(k_cache)[dst * 128 + tid] = reinterpret_cast<const int8_t*>(k_stage)[src * 128 + tid];
        reinterpret_cast<int8_t*>(v_cache)[dst * 128 + tid] = reinterpret_cast<const int8_t*>(v_stage)[src * 128 + tid];
    } else {
        if (tid < 64) {
            reinterpret_cast<uint8_t*>(k_cache)[dst * 64 + tid] = reinterpret_cast<const uint8_t*>(k_stage)[src * 64 + tid];
            reinterpret_cast<uint8_t*>(v_cache)[dst * 64 + tid] = reinterpret_cast<const uint8_t*>(v_stage)[src * 64 + tid];
        }
    }
    if (kv_mode != 0 && tid == 0) { k_cache_sc[dst] = k_stage_sc[src]; v_cache_sc[dst] = v_stage_sc[src]; }
}

// After a chunk: the conv history becomes the chunk's last 3 inputs. Grid: (ceil(C/256)), Block: 256.
extern "C" __global__ void n2_sconv_state_commit(
    const float* __restrict__ x, int tok_stride, float* __restrict__ st, int C, int T
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= C) return;
    float v0 = sconv_hist(x, (size_t)tok_stride, st, ch, T - 3);
    float v1 = sconv_hist(x, (size_t)tok_stride, st, ch, T - 2);
    float v2 = sconv_hist(x, (size_t)tok_stride, st, ch, T - 1);
    st[ch * 3 + 0] = v0;
    st[ch * 3 + 1] = v1;
    st[ch * 3 + 2] = v2;
}

// Post-attn / post-MLP short conv + residual for a chunk. Grid: (9, T, 1), Block: (256, 1, 1).
//   out = conv(x) / sqrt(5); replace ? (push = base, dst = out) : (dst = base + out)
extern "C" __global__ void n2_sconv_resid_chunk_inplace(
    const float* __restrict__ x,           // [T, 2304] conv input
    const float* __restrict__ sconv_w,     // [2304, 4]
    const float* __restrict__ sconv_st,    // [2304, 3] (read only)
    float* __restrict__ dst,               // [T, 2304], updated in place
    float* __restrict__ push_dst,          // [T, 2304] or nullptr
    int replace,
    int fused_add                          // 1: post-MLP form (base + cacc * k in one expression)
) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (row >= 2304) return;
    float sum = x[(size_t)tok * 2304 + row];
    float h1 = sconv_hist(x, 2304, sconv_st, row, tok - 1);
    float h2 = sconv_hist(x, 2304, sconv_st, row, tok - 2);
    float h3 = sconv_hist(x, 2304, sconv_st, row, tok - 3);
    const float c = short_conv(sum, h1, h2, h3, sconv_w + (row << 2));
    const size_t i = (size_t)tok * 2304 + row;
    const float b = dst[i];
    if (fused_add) { dst[i] = __fmaf_rn(c, N2_SCONV, b); return; }
    const float out = __fmul_rn(c, N2_SCONV);
    if (replace && push_dst) push_dst[i] = b;
    dst[i] = replace ? out : __fadd_rn(b, out);
}

// Weighted sum of the 8 routed expert outputs per token. Grid: (9, T, 1), Block: (256, 1, 1).
extern "C" __global__ void n2_moe_wsum_chunk(
    const float* __restrict__ dn_out,        // [T, 8, 2304]
    const float* __restrict__ top8_weights,  // [T, 8]
    float* __restrict__ out                  // [T, 2304]
) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (row >= 2304) return;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        sum = __fmaf_rn(top8_weights[(size_t)tok * 8 + k], dn_out[((size_t)tok * 8 + k) * 2304 + row], sum);
    out[(size_t)tok * 2304 + row] = sum;
}

__device__ __forceinline__ float kv_load_v(const void* __restrict__ vc, const float* __restrict__ vsc,
                                           size_t row, int tid, int kv_mode) {
    if (kv_mode == 0) return h2f(__ldg(reinterpret_cast<const uint16_t*>(vc) + row * 128 + tid));
    if (kv_mode == 1) return (float)__ldg(reinterpret_cast<const int8_t*>(vc) + row * 128 + tid) * __ldg(vsc + row);
    uint8_t b = __ldg(reinterpret_cast<const uint8_t*>(vc) + row * 64 + (tid >> 1));
    int q = (tid & 1) ? ((b >> 4) & 15) : (b & 15);
    return (float)(q - 8) * sc8_load(vsc, row, tid >> 5);
}

#ifdef __HIP__
// Two adjacent FP16 queries share a strip of keys and values. A moving
// window shifts the second query by one row. Use the single-query kernel
// for partial splits, the start of a wrap or a cache/staging boundary.
__device__ __forceinline__ bool gqa_fp16_pair(
    const float* q, const void* kc, const void* vc, const void* ks, const void* vs,
    const float* rel, const float* proj, float* out, float* mx, float* den,
    int base, int window, int cap
) {
    const int tok = blockIdx.z & ~1, kh = blockIdx.x, sp = blockIdx.y;
    const int pos = base + tok;
    const bool shift = window && pos + 1 >= window;
    const int len = window ? 64 : max(64, pos / 16 + 1);
    const int first = (shift ? pos + 1 - window : 0) + sp * len;
    const int end = first + len + shift;
    const bool staged = first >= base;
    const int slot = staged ? first - base : window ? first & (cap - 1) : first;
    if (tok + 1 >= gridDim.z || (!window && (pos + 1) / 16 >= len) || first + len > pos + 1 ||
        (!staged && (end > base || slot + len + shift > cap))) return false;
    if (blockIdx.z != tok) return true;  // the even block owns both outputs

    const int tid = threadIdx.x, wid = tid / 32, lane = tid % 32;
    auto head = [&](int h) { return (tok + h / 3) * 24 + kh * 3 + h % 3; };
    auto strip = [&](const void* p) {
        const auto* row = static_cast<const uint16_t*>(p) + (slot * 8 + kh) * 128;
        return __builtin_amdgcn_make_buffer_rsrc((void*)row, 0, (len + shift - 1) * 2048 + 256, 0x00027000);
    };
    const auto k = strip(staged ? ks : kc), v = strip(staged ? vs : vc);
    __shared__ float4 sq[6][32];
    __shared__ float p[6][65], m[6], l[6], scale[6];
    if (tid < 6) { m[tid] = -1e30f; l[tid] = 0.0f; }
    for (int h = wid; h < 6; h += 4)
        sq[h][lane] = __ldg(reinterpret_cast<const float4*>(q) + head(h) * 32 + lane);
    __syncthreads();

    float acc[6] = {};
    for (int off = 0; off < len; off += 64) {
        const int n = min(64, len - off), rows = n + shift;
        // A group of 16 lanes folds the first warp reduction locally.
        // Issue four rows of keys before consuming the first one.
        const int d = tid % 16;
        #pragma unroll 1
        for (int batch = 0; batch < rows; batch += 32) {
            const int first_row = batch + tid / 16;
            uint2 keys[4][2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = min(first_row + i * 8, rows - 1);
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    keys[i][j] = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(
                        k, row * 2048 + (d + 16 * j) * 8, off * 2048, 0));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (first_row + i * 8 >= rows) break;
                float s[2][6];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint2 w = keys[i][j];
                    const float x = h2f(w.x & 0xffffu), y = h2f(w.x >> 16);
                    const float z = h2f(w.y & 0xffffu), a = h2f(w.y >> 16);
                    #pragma unroll
                    for (int h = 0; h < 6; ++h) {
                        const float4 u = sq[h][d + 16 * j];
                        s[j][h] = __fmaf_rn(x, u.x, __fmaf_rn(y, u.y, __fmaf_rn(z, u.z, a * u.w)));
                    }
                }
                #pragma unroll
                for (int h = 0; h < 6; ++h) {
                    const float a = gqa_add_down<8>(s[0][h] + s[1][h]);
                    const float dot = gqa_add_down<1>(gqa_add_down<2>(gqa_add_down<4>(a)));
                    if (d == 0) p[h][first_row + i * 8] = dot * 0.08838834764831845f;
                }
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int h = wid; h < 6; h += 4) {
            const int j = shift && h >= 3;
            float hi = m[h], sum = l[h];
            const float r = gqa_softmax(p[h] + j, lane, n, hi, sum, rel, proj, head(h),
                                        pos + h / 3 - first - off - j, true);
            if (!lane) { m[h] = hi; l[h] = sum; scale[h] = r; }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 6; ++h) acc[h] *= scale[h];
        auto value = [&](int i) { return h2f(__builtin_amdgcn_raw_buffer_load_b16(v, tid * 2, (off + i) * 2048, 0)); };
        float prev = shift ? value(0) : 0.0f;
        #pragma unroll 8
        for (int i = 0; i < n; ++i) {
            const float next = value(i + shift);
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                acc[h] = __fmaf_rn(p[h][i], shift ? prev : next, acc[h]);
                acc[h + 3] = __fmaf_rn(p[h + 3][i + shift], next, acc[h + 3]);
            }
            prev = next;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 6; ++h) {
        const int r = head(h) * 16 + sp;
        if (!tid) { mx[r] = m[h]; den[r] = l[h]; }
        out[r * 128 + tid] = acc[h];
    }
    return true;
}
#endif

// Chunk attention, stage 1: same math as n2_gqa_splitk_stage1 for each query token of the chunk.
// Keys at t >= pos_base come from the chunk staging buffer, earlier ones from the cache.
// Grid: (8 KV heads, 16 splits, T), Block: (128, 1, 1).
extern "C" __global__ void n2_gqa_chunk_stage1(
    const float* __restrict__ q_ready,      // [T, 24, 128]
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc,
    const void* __restrict__ k_stage, const void* __restrict__ v_stage,
    const float* __restrict__ k_stage_sc, const float* __restrict__ v_stage_sc,
    const float* __restrict__ rel_states,   // [T, 24, 16]
    const float* __restrict__ rel_proj_T,   // [1024, 16]
    float* __restrict__ part_out,           // [T, 24, 16, 128]
    float* __restrict__ part_m,             // [T, 24, 16]
    float* __restrict__ part_l,             // [T, 24, 16]
    int pos_base,
    int window,
    int kv_cap,
    int kv_mode
) {
#ifdef __HIP__
    if (!kv_mode) {
        if ((!window || window == 1024) &&
            gqa_fp16_pair(q_ready, k_cache, v_cache, k_stage, v_stage, rel_states, rel_proj_T,
                          part_out, part_m, part_l, pos_base, window, kv_cap)) return;
        const int tok = blockIdx.z, pos = pos_base + tok;
        gqa_splitk_stage1<false, false, true>(
            q_ready + tok * 3072, k_cache, v_cache, nullptr, nullptr, rel_states + tok * 384,
            rel_proj_T, part_out + tok * (384 * 128), part_m + tok * 384, part_l + tok * 384,
            &pos, window, kv_cap, 0, k_stage, v_stage, nullptr, nullptr, pos_base);
        return;
    }
#endif
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = pos_base + tok;
    const int first_t = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    const int total_len = pos - first_t + 1;
    const int chunk = max(64, (total_len + 15) >> 4);
    const int s_beg = first_t + sp * chunk;
    const int s_end = min(pos + 1, s_beg + chunk);
    const size_t hbase = (size_t)tok * 24;

    if (s_beg >= s_end) {
        if (tid < 3) {
            size_t h = hbase + kh * 3 + tid;
            part_m[h * 16 + sp] = -1e30f;
            part_l[h * 16 + sp] = 0.0f;
        }
        return;
    }

    __shared__ float s_q[3][128];
    __shared__ int8_t s_q_i8[3][128];
    __shared__ float s_qsc[3];
    __shared__ float s_red[4];
    __shared__ float s_scores[3][64];
    __shared__ float s_probs[3][64];

    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        int h = kh * 3 + qg;
        float qv = q_ready[(size_t)tok * 3072 + (h << 7) + tid];
        s_q[qg][tid] = qv;
        if (kv_mode != 0) {
            float am = fabsf(qv);
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            if (lane == 0) s_red[wid] = am;
            __syncthreads();
            float gmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            float qsc = (gmax > 1e-12f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
            float inv_q = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
            s_q_i8[qg][tid] = (int8_t)max(-127, min(127, __float2int_rn(qv * inv_q)));
            if (tid == 0) s_qsc[qg] = qsc;
            __syncthreads();
        }
    }
    if (kv_mode == 0) __syncthreads();

    const float inv_sqrt_d = 0.08838834764831845f;
    const float4* rs0 = reinterpret_cast<const float4*>(rel_states) + (hbase + kh * 3 + 0) * 4;
    const float4* rs1 = reinterpret_cast<const float4*>(rel_states) + (hbase + kh * 3 + 1) * 4;
    const float4* rs2 = reinterpret_cast<const float4*>(rel_states) + (hbase + kh * 3 + 2) * 4;
    const float4* rp_T = reinterpret_cast<const float4*>(rel_proj_T);
    const int32_t* sq0_i32 = reinterpret_cast<const int32_t*>(s_q_i8[0]);
    const int32_t* sq1_i32 = reinterpret_cast<const int32_t*>(s_q_i8[1]);
    const int32_t* sq2_i32 = reinterpret_cast<const int32_t*>(s_q_i8[2]);
    const float4* sq0_f4 = reinterpret_cast<const float4*>(s_q[0]);
    const float4* sq1_f4 = reinterpret_cast<const float4*>(s_q[1]);
    const float4* sq2_f4 = reinterpret_cast<const float4*>(s_q[2]);

    float r_max[3] = { -1e30f, -1e30f, -1e30f };
    float r_den[3] = { 0.0f, 0.0f, 0.0f };
    float r_out[3] = { 0.0f, 0.0f, 0.0f };

    for (int t0 = s_beg; t0 < s_end; t0 += 64) {
        int tile_n = min(64, s_end - t0);
        for (int k_off = wid; k_off < tile_n; k_off += 4) {
            int t = t0 + k_off;
            const bool stg = t >= pos_base;
            size_t row = stg ? ((size_t)(t - pos_base) * 8 + kh)
                             : ((size_t)((window > 0) ? (t & (kv_cap - 1)) : t) * 8 + kh);
            const void* kc = stg ? k_stage : k_cache;
            const float* kcs = stg ? k_stage_sc : k_cache_sc;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            if (kv_mode == 0) {
                uint2 kv4 = __ldg(reinterpret_cast<const uint2*>(kc) + row * 32 + lane);
                float k0 = h2f(kv4.x & 0xFFFFu), k1 = h2f(kv4.x >> 16);
                float k2 = h2f(kv4.y & 0xFFFFu), k3 = h2f(kv4.y >> 16);
                float4 q0 = sq0_f4[lane], q1 = sq1_f4[lane], q2 = sq2_f4[lane];
                d0 = warp_sum(__fmaf_rn(k0, q0.x, __fmaf_rn(k1, q0.y, __fmaf_rn(k2, q0.z, k3 * q0.w)))) * inv_sqrt_d;
                d1 = warp_sum(__fmaf_rn(k0, q1.x, __fmaf_rn(k1, q1.y, __fmaf_rn(k2, q1.z, k3 * q1.w)))) * inv_sqrt_d;
                d2 = warp_sum(__fmaf_rn(k0, q2.x, __fmaf_rn(k1, q2.y, __fmaf_rn(k2, q2.z, k3 * q2.w)))) * inv_sqrt_d;
            } else if (kv_mode == 1) {
                int32_t k4 = __ldg(reinterpret_cast<const int32_t*>(kc) + row * 32 + lane);
                int i0 = __dp4a(k4, sq0_i32[lane], 0);
                int i1 = __dp4a(k4, sq1_i32[lane], 0);
                int i2 = __dp4a(k4, sq2_i32[lane], 0);
                #pragma unroll
                for (int m = 16; m >= 1; m >>= 1) {
                    i0 += __shfl_down_sync(0xFFFFFFFFu, i0, m);
                    i1 += __shfl_down_sync(0xFFFFFFFFu, i1, m);
                    i2 += __shfl_down_sync(0xFFFFFFFFu, i2, m);
                }
                float ksc = __ldg(kcs + row) * inv_sqrt_d;
                d0 = (float)i0 * (s_qsc[0] * ksc);
                d1 = (float)i1 * (s_qsc[1] * ksc);
                d2 = (float)i2 * (s_qsc[2] * ksc);
            } else {
                uint32_t p = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(kc) + row * 32 + lane);
                int32_t k4 = ((uint8_t)(int8_t)((p & 15u) - 8))
                           | (((uint32_t)(uint8_t)(int8_t)(((p >> 4) & 15u) - 8)) << 8)
                           | (((uint32_t)(uint8_t)(int8_t)(((p >> 8) & 15u) - 8)) << 16)
                           | (((uint32_t)(uint8_t)(int8_t)(((p >> 12) & 15u) - 8)) << 24);
                int i0 = __dp4a(k4, sq0_i32[lane], 0);
                int i1 = __dp4a(k4, sq1_i32[lane], 0);
                int i2 = __dp4a(k4, sq2_i32[lane], 0);
                #pragma unroll
                for (int m = 4; m >= 1; m >>= 1) {
                    i0 += __shfl_down_sync(0xFFFFFFFFu, i0, m);
                    i1 += __shfl_down_sync(0xFFFFFFFFu, i1, m);
                    i2 += __shfl_down_sync(0xFFFFFFFFu, i2, m);
                }
                float gsc = ((lane & 7) == 0) ? sc8_load(kcs, row, lane >> 3) : 0.0f;
                float g0 = (float)i0 * gsc, g1 = (float)i1 * gsc, g2 = (float)i2 * gsc;
                g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 16); g0 += __shfl_down_sync(0xFFFFFFFFu, g0, 8);
                g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 16); g1 += __shfl_down_sync(0xFFFFFFFFu, g1, 8);
                g2 += __shfl_down_sync(0xFFFFFFFFu, g2, 16); g2 += __shfl_down_sync(0xFFFFFFFFu, g2, 8);
                d0 = g0 * (s_qsc[0] * inv_sqrt_d);
                d1 = g1 * (s_qsc[1] * inv_sqrt_d);
                d2 = g2 * (s_qsc[2] * inv_sqrt_d);
            }
            if (lane == 0) {
                int dist = pos - t;
                float b0 = (dist < 1024) ? rel_dot16(rs0, rp_T, dist) : 0.0f;
                float b1 = (dist < 1024) ? rel_dot16(rs1, rp_T, dist) : 0.0f;
                float b2 = (dist < 1024) ? rel_dot16(rs2, rp_T, dist) : 0.0f;
                s_scores[0][k_off] = d0 + b0;
                s_scores[1][k_off] = d1 + b1;
                s_scores[2][k_off] = d2 + b2;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            if (tid < 64) {
                float sv = (tid < tile_n) ? s_scores[qg][tid] : -1e30f;
                float wm = sv;
                wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 16));
                wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 8));
                wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 4));
                wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 2));
                wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 1));
                if (lane == 0) s_red[wid] = wm;
            }
            __syncthreads();
            float tile_max = fmaxf(r_max[qg], fmaxf(s_red[0], s_red[1]));
            float rescale = (r_den[qg] > 0.0f) ? expf(r_max[qg] - tile_max) : 0.0f;
            if (tid < 64) {
                float e = (tid < tile_n) ? expf(s_scores[qg][tid] - tile_max) : 0.0f;
                s_probs[qg][tid] = e;
                float ws = warp_sum(e);
                if (lane == 0) s_red[wid + 2] = ws;
            }
            __syncthreads();
            r_den[qg] = __fmaf_rn(r_den[qg], rescale, s_red[2] + s_red[3]);
            r_max[qg] = tile_max;
            r_out[qg] *= rescale;
        }

        for (int i = 0; i < tile_n; ++i) {
            int t = t0 + i;
            const bool stg = t >= pos_base;
            size_t row = stg ? ((size_t)(t - pos_base) * 8 + kh)
                             : ((size_t)((window > 0) ? (t & (kv_cap - 1)) : t) * 8 + kh);
            float vv = stg ? kv_load_v(v_stage, v_stage_sc, row, tid, kv_mode)
                           : kv_load_v(v_cache, v_cache_sc, row, tid, kv_mode);
            r_out[0] = __fmaf_rn(s_probs[0][i], vv, r_out[0]);
            r_out[1] = __fmaf_rn(s_probs[1][i], vv, r_out[1]);
            r_out[2] = __fmaf_rn(s_probs[2][i], vv, r_out[2]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        size_t h = hbase + kh * 3 + qg;
        part_out[(h * 16 + sp) * 128 + tid] = r_out[qg];
        if (tid == 0) {
            part_m[h * 16 + sp] = r_max[qg];
            part_l[h * 16 + sp] = r_den[qg];
        }
    }
}

// ============================================================================
// WEIGHT-REUSE KERNELS FOR CHUNKED PREFILL
// Each block decodes its weights once and applies them to up to NT tokens. For every token the
// floating-point operations happen in the same order as in the single-token kernels, so outputs are
// bit-identical; only the weight decoding is shared.
// ============================================================================

// ============================================================================
// Batched dense projections: R rows x NT tokens per thread, inputs staged in shared memory
//     A uniform 128-bit global load costs ~10 SM cycles per warp, an FMA ~1/3. One row per thread spends
//     nearly all its time re-loading x, so each load here feeds R rows and each decoded weight NT tokens.
//     FMA order per (row, token), the same in all projection kernels: 128 (NF5: 64) columns per group sum, 384 columns per partial,
//     partials added in order.
// ============================================================================
#define N2_XCH 384   // input columns staged per step (3 NF4 groups / 6 NF5 groups)

// Each warp copies all three 128-column groups for one token at a time. Pad the last block by repeating its final token.
template <int NT>
__device__ __forceinline__ void stage_x_chunk(float4 (*s_x)[N2_XCH / 4], const float* __restrict__ x, size_t stride,
                                              int tok0, int nt, int c0) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int i = 0; i < NT; i += n2_launch::DenseWarps) {
        const int t = i + wid;
        if (t >= NT) break;
        const float4* p = reinterpret_cast<const float4*>(x + (size_t)(tok0 + min(t, nt - 1)) * stride + c0) + lane;
        #pragma unroll
        for (int j = 0; j < 3; ++j) s_x[t][j * 32 + lane] = __ldg(p + j * 32);
    }
}

// gsum[r][t] += w[r][0..3] * columns 4c .. 4c + 3 of token t.
template <int R, int NT, int XC, int STEP = 1>
__device__ __forceinline__ void fma_rows_tokens(const float (*w)[4], const float4 (*s_x)[XC], int c, float (*gsum)[NT]) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4 x = s_x[t * STEP][c];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = gsum[r][t];
            a = native_mac(w[r][0], x.x, a); a = native_mac(w[r][1], x.y, a);
            a = native_mac(w[r][2], x.z, a); a = native_mac(w[r][3], x.w, a);
            gsum[r][t] = a;
        }
    }
}

// NF4 matrices: tiles of 32 rows x n_groups groups of 128 columns. pay[tile][group][ch = 0..3][lane] is a uint4 with the 4-bit codes of 32
// columns, sc[(tile * n_groups + group) * 32 + lane] the fp16 scale.
// Unscaled dot products for rows (tile0 + r) * 32 + lane. Columns are staged from s_x[t][c0] on.
// The table repeats every 16 lanes and a shuffle reads the low 5 bits of the lane index, so the weights' bits need no masking.
template <int R, int NT, int XC, int ENTRIES = 0, bool OUTPUT = false>
__device__ __forceinline__ void nf4_dots(const uint4* __restrict__ pay, int tile0, int n_groups, int g, int lane, float lut,
                                         const float4 (*s_x)[XC], int c0, float (*gsum)[NT], const uint32_t* table = nullptr) {
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) gsum[r][t] = 0.0f;
    // Split Blackwell projections can overlap packet loads. Leave the wide
    // prompt tiles alone and limit live packets for the larger QKV kernels.
    constexpr bool split = BLACKWELL && R == 1 && XC == 32;
    constexpr bool head = !BLACKWELL && !POLARIS && R == 1 && XC == 32;
    constexpr int CH = OUTPUT ? (NT == 1 ? 4 : 2) :
                       split ? (NT == 4 || NT >= 7 ? 1 : 2) :
                       ENTRIES == 256 || (head && NT <= 4) ? 4 : POLARIS && NT <= 3 ? 2 : 1;
    #pragma unroll CH
    for (int ch = 0; ch < 4; ++ch) {
        uint4 p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) p[r] = __ldg(pay + (((size_t)(tile0 + r) * n_groups + g) << 7) + (ch << 5) + lane);
        constexpr int UNROLL = split ? (NT == 4 && !OUTPUT ? 4 : 8) :
                               POLARIS || R == 2 || head ? 8 : R == 1 ? 2 : 4;
        #pragma unroll UNROLL
        for (int h = 0; h < 8; ++h) {
            float w[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t u = (h >> 1) == 0 ? p[r].x : (h >> 1) == 1 ? p[r].y : (h >> 1) == 2 ? p[r].z : p[r].w;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int shift = (h & 1) * 16 + j * 4;
                    if constexpr (ENTRIES == 256) {
                        const uint32_t pair = table[(u >> (shift & ~7)) & 255];
                        w[r][j] = h2f(pair >> ((j & 1) * 16));
                    } else if constexpr (ENTRIES == 16) w[r][j] = __int_as_float(table[(u >> shift) & 15]);
                    else w[r][j] = __shfl_sync(0xFFFFFFFFu, lut, (int)(u >> shift));
                }
            }
            fma_rows_tokens<R, NT, XC>(w, s_x, c0 + ch * 8 + h, gsum);
        }
    }
}
template <int R, int NT, int XC, int ENTRIES = 0, bool I8 = false>
__device__ __forceinline__ void nf4_group(const uint4* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0, int n_groups, int g,
                                          int lane, float lut, const float4 (*s_x)[XC], int c0, float (*part)[NT], const uint32_t* table = nullptr, const float* sx = nullptr) {
    // Overlap the scale load with the first weight packet.
    const bool early = (POLARIS && NT == 1 && R == 1 && n_groups == 24) ||
                       (BLACKWELL && R == 1 && XC == 32);
    auto read_scale = [&](int r) { return h2f(__ldg(sc + (((size_t)(tile0 + r) * n_groups + g) << 5) + lane)); };
    const float first_scale = early ? read_scale(0) : 0.0f;
    float gsum[R][NT];
    nf4_dots<R, NT, XC, ENTRIES>(pay, tile0, n_groups, g, lane, lut, s_x, c0, gsum, table);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float scale = early ? first_scale : read_scale(r);
        if constexpr (I8) scale *= 1.0f / 38.16f;
        #pragma unroll
        for (int t = 0; t < NT; ++t) part[r][t] = __fmaf_rn(I8 ? gsum[r][t] * sx[t] : gsum[r][t], scale, part[r][t]);
    }
}

// The same for NF5: tiles of 32 rows x 36 groups of 64 columns, 1280 bytes per group: uint4[32] with the low 4 bits of columns 0..31, uint4[32]
// for columns 32..63, uint2[32] with bit 4 of columns 0..31 in .x and 32..63 in .y. sc[(tile * 36 + group) * 32 + lane] is the fp16 scale.
template <int R, int NT, int XC, bool PAIRS = false, bool SMALL_QKV = false, bool I8 = false>
__device__ __forceinline__ void nf5_group(const uint8_t* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0, int g,
                                          int lane, float lut, const float4 (*s_x)[XC], int c0, float (*part)[NT], const uint32_t* table = nullptr, const float* sx = nullptr) {
    float gsum[R][NT];
    uint2 hi[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) gsum[r][t] = 0.0f;
        hi[r] = __ldg(reinterpret_cast<const uint2*>(pay + ((size_t)(tile0 + r) * 36 + g) * 1280ULL + 1024) + lane);
    }
    constexpr int HF = PAIRS || SMALL_QKV || (BLACKWELL && R == 1 && XC == 32) ? 2 : 1;
    #pragma unroll HF
    for (int hf = 0; hf < 2; ++hf) {
        uint4 p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            p[r] = __ldg(reinterpret_cast<const uint4*>(pay + ((size_t)(tile0 + r) * 36 + g) * 1280ULL + hf * 512) + lane);
        constexpr int UNROLL = NT > 8 ? 4 : 8;
        #pragma unroll UNROLL
        for (int h = 0; h < 8; ++h) {
            float w[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t u = (h >> 1) == 0 ? p[r].x : (h >> 1) == 1 ? p[r].y : (h >> 1) == 2 ? p[r].z : p[r].w;
                const uint32_t hb = (hf ? hi[r].y : hi[r].x) >> (h * 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int shift = (h & 1) * 16 + j * 4;
                    if constexpr (PAIRS) {
                        const unsigned code = ((u >> (shift & ~7)) & 255) | (((hb >> (j & ~1)) & 3) << 8);
                        w[r][j] = h2f(table[code] >> ((j & 1) * 16));
                    } else w[r][j] = __shfl_sync(0xFFFFFFFFu, lut, (int)bfi32<4, 1>(hb >> j, u >> shift));
                }
            }
            fma_rows_tokens<R, NT, XC>(w, s_x, c0 + hf * 8 + h, gsum);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float scale = h2f(__ldg(sc + (((size_t)(tile0 + r) * 36 + g) << 5) + lane));
        if constexpr (I8) scale *= 1.0f / 36.139f;
        #pragma unroll
        for (int t = 0; t < NT; ++t) part[r][t] = __fmaf_rn(I8 ? gsum[r][t] * sx[t] : gsum[r][t], scale, part[r][t]);
    }
}

template <bool VECTOR_U = false>
__device__ __forceinline__ float eora_add(float sum, const uint16_t* __restrict__ A, int tile, int lane, const float* __restrict__ up) {
    const uint2* ap = reinterpret_cast<const uint2*>(A) + ((size_t)tile << 8) + lane;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint2 a4 = __ldg(ap + (c << 5));
        const float4* u = reinterpret_cast<const float4*>(up + 4 * c);
        const float4 u4 = VECTOR_U ? __ldg(u) : *u;
        sum = __fmaf_rn(h2f(a4.x & 0xFFFFu), u4.x, sum);
        sum = __fmaf_rn(h2f(a4.x >> 16),     u4.y, sum);
        sum = __fmaf_rn(h2f(a4.y & 0xFFFFu), u4.z, sum);
        sum = __fmaf_rn(h2f(a4.y >> 16),     u4.w, sum);
    }
    return sum;
}

#ifdef N2_BLACKWELL
// One block per 32-row by 64-column NF5 group. Each warp writes eight
// columns per row. All 32 centroids are exactly representable as halves.
// Keep their scale separate so the FP32 dots retain their rounding order.
extern "C" __global__ void n2_expand_kv_nf5(const uint4* k_pay, const uint4* v_pay, uint4* dst) {
    const int g = blockIdx.x, lane = threadIdx.x & 31, packet = threadIdx.x >> 5;
    const uint4* p = (blockIdx.y ? v_pay : k_pay) + 80 * g;
    const uint4 codes = __ldg(p + 32 * (packet / 4) + lane);
    const int word = packet % 4;
    const uint32_t lo = word == 0 ? codes.x : word == 1 ? codes.y : word == 2 ? codes.z : codes.w;
    const uint32_t hi = __ldg(reinterpret_cast<const uint8_t*>(p + 64) + 8 * lane + packet);
    const uint32_t lut = f2h(c_NF5[lane]);
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t a = __shfl_sync(0xFFFFFFFFu, lut, bfi32<4, 1>(hi >> (2 * i), lo >> (8 * i)));
        const uint32_t b = __shfl_sync(0xFFFFFFFFu, lut, bfi32<4, 1>(hi >> (2 * i + 1), lo >> (8 * i + 4)));
        w[i] = a | (b << 16);
    }
    dst[((blockIdx.y * n2_launch::KV5Groups + g) * 8 + packet) * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
}

template <int R, int NT, int XC>
__device__ __forceinline__ void nf5_expanded_group(const uint4* __restrict__ pay, const uint16_t* __restrict__ sc,
                                                   int tile0, int g, int lane, const float4 (*s_x)[XC], int c0, float (*part)[NT]) {
    float sum[R][NT] = {}, scale[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) scale[r] = h2f(__ldg(sc + ((tile0 + r) * 36 + g) * 32 + lane));
    #pragma unroll 4
    for (int packet = 0; packet < 8; ++packet) {
        uint4 data[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) data[r] = __ldg(pay + (((tile0 + r) * 36 + g) * 8 + packet) * 32 + lane);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float w[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 d = data[r];
                const uint32_t a = j ? d.z : d.x, b = j ? d.w : d.y;
                w[r][0] = h2f(a); w[r][1] = h2f(a >> 16);
                w[r][2] = h2f(b); w[r][3] = h2f(b >> 16);
            }
            fma_rows_tokens<R, NT, XC>(w, s_x, c0 + 2 * packet + j, sum);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) part[r][t] = __fmaf_rn(sum[r][t], scale[r], part[r][t]);
}
#endif

#if !defined(__HIP__) && !defined(N2_BLACKWELL)
// One slot per thread, row and token. Intermediate totals never leave this CTA.
// Every thread reads only its own slots. As in dense_rows, start with the first
// partial and round each addition in the original 384-column order.
template <int R, int NT, int COLS>
__device__ __forceinline__ void dense_shared_step(const float (*part)[NT], int s, int nt, int tile0,
                                                 int tok0, float* __restrict__ out, int width) {
    static_assert(n2_launch::DenseThreads == 128 && COLS / N2_XCH > 1);
    __shared__ volatile float carry[NT][R][128];
    const int tid = threadIdx.x;
    if (s + 1 < COLS / N2_XCH) {
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            #pragma unroll
            for (int r = 0; r < R; ++r)
                carry[t][r][tid] = s == 0 ? part[r][t] : carry[t][r][tid] + part[r][t];
    } else {
        #pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nt) {
            float* o = out + (size_t)(tok0 + t) * width + (tile0 << 5) + (tid & 31);
            #pragma unroll
            for (int r = 0; r < R; ++r) o[r << 5] = carry[t][r][tid] + part[r][t];
        }
    }
}
#endif

// All rows of all tokens of one matrix: COLS / 384 staged steps, partials summed in order.
enum class DensePath { Standard, ExpandedNF5, SmallQKV };
template <int R, int NT, int COLS, bool NF5, DensePath PATH = DensePath::Standard>
__device__ __forceinline__ void dense_rows(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0,
                                           const float* __restrict__ x, size_t stride, int tok0, int nt, bool active,
                                           float4 (*s_x)[N2_XCH / 4], float* __restrict__ out, int width) {
    const int lane = threadIdx.x & 31;
    const float lut = NF5 ? c_NF5[lane] : c_NF4[lane & 15];
    // The small Pascal QKV tile can keep the totals in registers across all six chunks.
    constexpr bool SMALL_QKV = PATH == DensePath::SmallQKV;
    static_assert(!SMALL_QKV || (!BLACKWELL && !POLARIS && COLS == 2304));
    static_assert(PATH != DensePath::ExpandedNF5 || (BLACKWELL && NF5 && COLS == 2304));
    constexpr bool keep = BLACKWELL || SMALL_QKV;
    float total[R][NT] = {};
    #pragma unroll 1
    for (int s = 0; s < COLS / N2_XCH; ++s) {
        __syncthreads();
        stage_x_chunk<NT>(s_x, x, stride, tok0, nt, s * N2_XCH);
        __syncthreads();
        if (!active) continue;
        float part[R][NT];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[r][t] = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < (NF5 ? 6 : 3); ++g) {
#ifdef N2_BLACKWELL
            if constexpr (PATH == DensePath::ExpandedNF5) {
                nf5_expanded_group<R, NT, N2_XCH / 4>(static_cast<const uint4*>(pay), sc, tile0, s * 6 + g, lane, s_x, g * 16, part);
                continue;
            }
#endif
            if (NF5) nf5_group<R, NT, N2_XCH / 4, false, SMALL_QKV>(static_cast<const uint8_t*>(pay), sc, tile0, s * 6 + g, lane, lut, s_x, g * 16, part);
            else     nf4_group<R, NT, N2_XCH / 4>(static_cast<const uint4*>(pay), sc, tile0, COLS / 128, s * 3 + g, lane, lut, s_x, g * 32, part);
        }
        if constexpr (keep) {
            // Preserve every 384-column rounding point, including the initial signed zero.
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int t = 0; t < NT; ++t) total[r][t] = s == 0 ? part[r][t] : total[r][t] + part[r][t];
#if !defined(__HIP__) && !defined(N2_BLACKWELL)
        } else if constexpr (R == 3 && NT == 8 && COLS == 2304 && !NF5) {
            dense_shared_step<R, NT, COLS>(part, s, nt, tile0, tok0, out, width);
#endif
        } else {
            // Wider tiles keep more warps resident with the running totals in the output rows.
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt) break;
                float* o = out + (size_t)(tok0 + t) * width + (tile0 << 5) + lane;
                #pragma unroll
                for (int r = 0; r < R; ++r) o[r << 5] = (s == 0) ? part[r][t] : o[r << 5] + part[r][t];
            }
        }
    }
    if constexpr (keep) {
        if (!active) return;
        #pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nt)
            #pragma unroll
            for (int r = 0; r < R; ++r) out[(size_t)(tok0 + t) * width + ((tile0 + r) << 5) + lane] = total[r][t];
    }
}

// Add the EoRA update to finished rows (tile0 + r) * 32 + lane of nt tokens.
template <int R, int NT>
__device__ __forceinline__ void eora_rows(float* __restrict__ out, int width, const uint16_t* __restrict__ A,
                                          const float* __restrict__ u, int tile0, int tok0, int nt) {
    const int lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int t = 0; t < nt; ++t)
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float* o = out + (size_t)(tok0 + t) * width + ((tile0 + r) << 5) + lane;
            // Scalarizing the shared adapter input can spill the Pascal Q projection.
            *o = eora_add<!BLACKWELL && !POLARIS>(*o, A, tile0 + r, lane, u + (size_t)(tok0 + t) * 32);
        }
}

#ifdef __HIP__
// Each lane supplies one row's weights to its quad. DPP broadcasts each
// weight in the MAC, preserving native_mac's FP32 order and rounding.
// On gfx803, source the broadcast weights directly from LDS. Recheck DPP
// wait states with a new compiler or if a VALU instruction produces them.
template <int R>
__device__ __forceinline__ float quad_dot4(float a, float4 w, float4 x) {
    auto mac = [&](float weight, float input) {
        asm("v_mac_f32_dpp %0, %1, %2 quad_perm:[%3,%3,%3,%3]"
            : "+v"(a) : "v"(weight), "v"(input), "n"(R));
    };
    mac(w.x, x.x); mac(w.y, x.y); mac(w.z, x.z); mac(w.w, x.w);
    return a;
}

// Decode each NF4/NF5 group once per 32 or 64 tokens. Preserve the
// scale groups and 384-column partials of dense_rows_split.
template <int K, int NT, bool NF5, int R, bool I8 = false>
__device__ __forceinline__ void dense_tiled(
    const void* __restrict__ pay, const uint16_t* __restrict__ sc,
    const float* __restrict__ x, int stride, int tile, int T,
    float* __restrict__ out, int width, const uint16_t* __restrict__ A, const float* __restrict__ u) {
    static_assert(NT == 32 || NT == 64);
    static_assert(R == 2 || (R == (I8 ? 3 : 4) && NT == 64 && !NF5));
    constexpr bool wide = R > 2;                    // Wide Q/O
    constexpr bool kv = R == 2 && NT == 64 && !I8;  // Wide FP32 K/V
    constexpr bool transposed = kv || R == 4;
    // Each quad shares four rows. Wide FP32 Q/O computes eight rows
    // on four tokens per lane. INT8 keeps twelve rows on two tokens.
    constexpr int Lanes = R == 3 ? 32 : 64, Rows = 4 * (32 * R / Lanes);
    constexpr int Step = 4 * (n2_launch::DenseThreads / Lanes), N = NT / Step;
    int tid = threadIdx.x;
    const int lane = tid % Lanes;
    int row = lane & ~3, tok = tid / Lanes * 4 + lane % 4;
    const int t0 = (blockIdx.x + (wide ? 2 * blockIdx.z : 0)) * NT;
    constexpr int Readers = R == 4 ? 2 : 4;  // lanes loading each 32-column weight row
    const int rx = tid / Readers, wc = (tid % Readers) * (8 / Readers);
    auto index = [&](int r) { return Lanes * (r / 4) + row + r % 4; };
    constexpr int group = NF5 ? 64 : 128, groups = 384 / group, per_tile = K / group;
    // Signed INT8 products and every group partial fit exactly in FP32.
    // Even 128 * 127 * 118 is below 2^24. Scale only after the full dot.
    constexpr float units = NF5 ? 36.139f : 38.16f;
    const float centroid = NF5 ? c_NF5[tid & 31] : c_NF4[tid & 15];
    const float lut = I8 ? float(__float2int_rn(centroid * units)) : centroid;
    // Keep uniform group and column offsets in scalar registers on gfx803.
    constexpr int bytes = NF5 ? 1280 : 2048;  // one group of 32 rows
    auto buffer = [](const void* base, unsigned size) {
        return __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, size, 0x00027000);
    };
    auto codes = buffer(pay, width * per_tile * (bytes / 32));
    auto inputs = buffer(x, T * stride * 4u);
    auto scales = buffer(sc, width * per_tile * 2);

    // Four consecutive columns per LDS read, in fma_rows_tokens order.
    // Transpose the inputs when each lane reads four groups of FP32
    // tokens. Keep adjacent tokens together and pad each column.
    __shared__ float4 w[8][32 * R + 1], in[transposed ? 8 : NT][transposed ? NT + 1 : 9];
    struct Stage { uint32_t bits, extra; float4 v[NT / 32]; } next;
    auto fetch = [&](int col) {
        const unsigned g = col / group, ch = col % group / 32;
        const unsigned offset = (tid % (32 * Readers)) * (16 / Readers) + (rx / 32) * per_tile * bytes;
        const unsigned step = (tile * per_tile + g) * bytes;
        if constexpr (R == 4) {
            const auto pair = __builtin_amdgcn_raw_buffer_load_b64(codes, offset, step + ch * 512, 0);
            next.bits = pair[0]; next.extra = pair[1];
        } else next.bits = __builtin_amdgcn_raw_buffer_load_b32(codes, offset, step + ch * 512, 0);
        if constexpr (R == 3) {
            // Another four NF4 codes per lane cover the third 32-row tile.
            next.extra = __builtin_amdgcn_raw_buffer_load_b16(codes, tid * 2, step + 2 * per_tile * bytes + ch * 512, 0);
        } else if constexpr (NF5) {
            const unsigned hioff = (rx & 31) * 8 + (tid & 3) + (rx / 32) * per_tile * bytes;
            next.extra = __builtin_amdgcn_raw_buffer_load_b8(codes, hioff, step + 1024 + ch * 4, 0);
        }
        #pragma unroll
        for (int i = 0; i < NT / 32; ++i) {
            const int t = min(t0 + tid / 8 + 32 * i, T - 1);
            if constexpr (I8) {
                // n2_dense_quant packs the 128 signed bytes at the start of each group.
                const unsigned pos = t * stride * 4u + (tid & 7) * 4;
                const unsigned off = (col / 128) * 512 + col % 128;
                const unsigned q = __builtin_amdgcn_raw_buffer_load_b32(inputs, pos, off, 0);
                next.v[i] = make_float4(int8_t(q), int8_t(q >> 8), int8_t(q >> 16), int8_t(q >> 24));
            } else {
                const unsigned pos = t * stride * 4u + (tid & 7) * 16;
                next.v[i] = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(inputs, pos, col * 4, 0));
            }
        }
    };
    auto stage_input = [&]() {
        #pragma unroll
        for (int i = 0; i < NT / 32; ++i) {
            if constexpr (transposed) in[tid & 7][tid / 8 + i * 32] = next.v[i];
            else in[tid / 8 + i * 32][tid & 7] = next.v[i];
        }
    };
    auto decode = [&](uint32_t& bits, int first) {
        // Keep shifts close to their uses on the 128-row tile.
        if (R == 4 && first == 0) asm("" : "+v"(bits));
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = first + j;
            const uint32_t lo = bits >> (4 * i);
            const uint32_t idx = NF5 ? bfi32<4, 1>(next.extra >> i, lo) : lo;
            // ds_bpermute ignores the two low address bits.
            const uint32_t addr = (wide || kv) && !NF5 && i ? bits >> (4 * i - 2) : idx << 2;
            v[j] = __int_as_float(__builtin_amdgcn_ds_bpermute(addr, __float_as_int(lut)));
        }
        return make_float4(v[0], v[1], v[2], v[3]);
    };
    auto stage = [&]() {
        stage_input();
        w[wc][rx] = decode(next.bits, 0);
        w[wc + 1][rx] = decode(next.bits, 4);
        if constexpr (R == 3) w[tid & 7][64 + tid / 8] = decode(next.extra, 0);
        if constexpr (R == 4) {
            w[wc + 2][rx] = decode(next.extra, 0);
            w[wc + 3][rx] = decode(next.extra, 4);
        }
    };
    fetch(0);
    if constexpr (wide || kv) stage();

    // Wide FP32 Q/O needs 32 totals per lane. Keeping five in LDS
    // between partials leaves room for two workgroups per CU.
    constexpr int Saved = 5;
    __shared__ float carry[Saved][n2_launch::DenseThreads];
    float sum[Rows][N] = {};
    #pragma unroll 1
    for (int s = 0; s < K / 384; ++s) {
        float part[Rows][N] = {};
        #pragma unroll 1
        for (int g = groups * s; g < groups * s + groups; ++g) {
            float a[Rows][N] = {};
            float xs[N];
            if constexpr (I8) {
                #pragma unroll
                for (int n = 0; n < N; ++n) {
                    const unsigned pos = min(t0 + tok + Step * n, T - 1) * stride * 4u;
                    const unsigned off = (g * group / 128) * 512 + 128;
                    xs[n] = __int_as_float(__builtin_amdgcn_raw_buffer_load_b32(inputs, pos, off, 0));
                }
            }
            #pragma unroll 1
            for (int ch = 0; ch < group / 32; ++ch) {
                auto dot = [&](int b, int n, float4 v, float4 x4) {
                    if constexpr (wide || kv) __builtin_amdgcn_sched_barrier(0);
                    a[4 * b + 0][n] = quad_dot4<0>(a[4 * b + 0][n], v, x4);
                    a[4 * b + 1][n] = quad_dot4<1>(a[4 * b + 1][n], v, x4);
                    a[4 * b + 2][n] = quad_dot4<2>(a[4 * b + 2][n], v, x4);
                    a[4 * b + 3][n] = quad_dot4<3>(a[4 * b + 3][n], v, x4);
                    if constexpr (wide || kv) __builtin_amdgcn_sched_barrier(0);
                };
                const unsigned col = g * group + ch * 32;
                __syncthreads();
                // Repeat the final in-bounds load to keep prefetch unconditional.
                if constexpr (wide || kv) fetch(min(col + 32, K - 32u));
                if constexpr (R == 4) {
                    // Keep two inputs and two weights live. After the last LDS
                    // reads, overlap the next tile's decode with the final MACs.
                    float4 x0 = in[0][tok], w0 = w[0][lane];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const bool last = c == 7;
                        const float4 w1 = w[c][lane + 64];
                        float4 x1 = in[c][tok + Step];
                        dot(0, 0, w0, x0); dot(1, 0, w1, x0);
                        x0 = in[c][tok + 2 * Step];
                        dot(0, 1, w0, x1); dot(1, 1, w1, x1);
                        x1 = in[c][tok + 3 * Step];
                        dot(0, 2, w0, x0);
                        float4 lo, hi;
                        if (last) {
                            __syncthreads();
                            stage_input();
                            lo = decode(next.bits, 0);
                            hi = decode(next.bits, 4);
                        }
                        dot(1, 2, w1, x0);
                        if (last) { w[wc][rx] = lo; lo = decode(next.extra, 0); }
                        else x0 = in[c + 1][tok];
                        dot(0, 3, w0, x1);
                        if (last) { w[wc + 1][rx] = hi; hi = decode(next.extra, 4); }
                        else w0 = w[c + 1][lane];
                        dot(1, 3, w1, x1);
                        if (last) {
                            w[wc + 2][rx] = lo;
                            w[wc + 3][rx] = hi;
                        }
                    }
                } else if constexpr (R == 3) {
                    float4 w0 = w[0][lane], w1 = w[0][lane + 32], x0 = in[tok][0];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float4 x1 = in[tok + Step][c], w2 = w[c][lane + 64];
                        // Refill each vector after its last use. Once all LDS reads
                        // are complete, overlap the next tile's decode and stores
                        // with the final MACs. The empty asm keeps the shifts
                        // next to their uses, limiting live vector registers.
                        const bool last = c == 7;
                        float4 lo, hi, extra;
                        if (last) {
                            __syncthreads();
                            stage_input();
                        }
                        dot(0, 0, w0, x0);
                        if (last) {
                            asm("" : "+v"(next.bits));
                            lo = decode(next.bits, 0);
                        }
                        dot(1, 0, w1, x0);
                        if (last) hi = decode(next.bits, 4);
                        dot(0, 1, w0, x1);
                        if (last) {
                            asm("" : "+v"(next.extra));
                            extra = decode(next.extra, 0);
                            w[wc][rx] = lo;
                        } else w0 = w[c + 1][lane];
                        dot(2, 0, w2, x0);
                        if (last) {
                            w[wc + 1][rx] = hi;
                            w[tid & 7][64 + tid / 8] = extra;
                        } else x0 = in[tok][c + 1];
                        dot(1, 1, w1, x1);
                        if (!last) w1 = w[c + 1][lane + 32];
                        dot(2, 1, w2, x1);
                    }
                } else if constexpr (kv) {
                    // Keep two of the four token vectors live. Once every
                    // lane has read the last column, stage the next tile
                    // while finishing the remaining two dot products.
                    float4 x0 = in[0][tok], x1 = in[0][tok + Step];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const bool last = c == 7;
                        const float4 weights = w[c][lane];
                        dot(0, 0, weights, x0);
                        x0 = in[c][tok + Step * 2];
                        dot(0, 1, weights, x1);
                        x1 = in[c][tok + Step * 3];
                        if (last) { __syncthreads(); stage_input(); }
                        dot(0, 2, weights, x0);
                        if (last) {
                            asm("" : "+v"(next.bits));
                            if constexpr (NF5) asm("" : "+v"(next.extra));
                            w[wc][rx] = decode(next.bits, 0);
                        } else x0 = in[c + 1][tok];
                        dot(0, 3, weights, x1);
                        if (last) w[wc + 1][rx] = decode(next.bits, 4);
                        else x1 = in[c + 1][tok + Step];
                    }
                } else {
                    stage();
                    __syncthreads();
                    if (col + 32 < K) fetch(col + 32);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float4 weights = w[c][lane];
                        float4 input[N];
                        #pragma unroll
                        for (int n = 0; n < N; ++n) input[n] = in[tok + Step * n][c];
                        #pragma unroll
                        for (int n = 0; n < N; ++n) dot(0, n, weights, input[n]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const unsigned step = ((tile + r / 4 * (Lanes / 32)) * per_tile + g) * 64;
                float scale;
                const unsigned pos = (row / 32) * per_tile * 64 + (row % 32) * 2;
                if constexpr (wide || kv) {
                    const auto packed = __builtin_amdgcn_raw_buffer_load_b64(scales, pos, step, 0);
                    scale = h2f(packed[r / 2 % 2] >> (16 * (r % 2)));
                } else {
                    scale = h2f(__builtin_amdgcn_raw_buffer_load_b16(scales, pos, step + r * 2, 0));
                }
                if constexpr (I8) {
                    scale *= 1.0f / units;
                    #pragma unroll
                    for (int n = 0; n < N; ++n) a[r][n] *= xs[n];
                }
                #pragma unroll
                for (int n = 0; n < N; ++n) part[r][n] = __fmaf_rn(a[r][n], scale, part[r][n]);
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            #pragma unroll
            for (int n = 0; n < N; ++n) {
                if (R == 4 && r * N + n < Saved) {
                    float& z = carry[r * N + n][tid];
                    z = s == 0 ? part[r][n] : z + part[r][n];
                } else sum[r][n] = s == 0 ? part[r][n] : sum[r][n] + part[r][n];
            }
    }
    if constexpr (R == 4) {
        #pragma unroll
        for (int i = 0; i < Saved; ++i) sum[i / N][i % N] = carry[i][tid];
    }
    if constexpr (transposed) {
        // Recompute store indices to shorten their register lifetimes.
        asm volatile("" : "+v"(tid));
        row = tid % Lanes & ~3;
        tok = tid / Lanes * 4 + tid % 4;
    }
    // Apply the same 32 FMAs as eora_add before writing the wide tile.
    // Reuse both LDS buffers for the adapter factors.
    if (wide && A && u) {
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < NT / 32; ++n) {
            const int t = min(t0 + tid / 8 + 32 * n, T - 1);
            const float4 v = __ldg(reinterpret_cast<const float4*>(u) + t * 8 + tid % 8);
            if constexpr (transposed) in[tid % 8][tid / 8 + 32 * n] = v;
            else in[tid / 8 + 32 * n][tid % 8] = v;
        }
        #pragma unroll
        for (int b = 0; b < R; ++b) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(A) + (tile + b) * 256 + tid);
            w[tid / 32][b * 32 + tid % 32] = make_float4(h2f(v.x), h2f(v.x >> 16), h2f(v.y), h2f(v.y >> 16));
        }
        __syncthreads();
        #pragma unroll 1
        for (int c = 0; c < 8; ++c) {
            float4 input[N];
            if constexpr (transposed) {
                #pragma unroll
                for (int n = 0; n < N; ++n) input[n] = in[c][tok + n * Step];
            } else {
                input[0] = in[tok][c];
                input[1] = in[tok + Step][c];
            }
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float4 v = w[c][index(r)];
                #pragma unroll
                for (int n = 0; n < N; ++n) {
                    float& z = sum[r][n];
                    z = __fmaf_rn(v.x, input[n].x, z);
                    z = __fmaf_rn(v.y, input[n].y, z);
                    z = __fmaf_rn(v.z, input[n].z, z);
                    z = __fmaf_rn(v.w, input[n].w, z);
                }
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        const int t = t0 + tok + Step * n;
        if (t < T)
            #pragma unroll
            for (int r = 0; r < Rows; ++r) out[t * width + tile * 32 + index(r)] = sum[r][n];
    }
    if (!wide && A && u) {
        __syncthreads();
        // Each pair of logical warps adds the update to one quarter of the tokens.
        const int first = t0 + (tid / 64) * (NT / 4);
        eora_rows<1, NT / 4>(out, width, A, u, tile + (tid / 32) % 2, first, min(T - first, NT / 4));
    }
}
#endif

// Run adjacent blocks over different tokens of the same rows so their weight loads hit L2.
// Batched q (96 row tiles), o_gate (96) and rel (12) projections of n2_attn_qkv_uber.
// A block handles NT tokens, with R row tiles per group.
template <int R, int NT, bool I8 = false>
__device__ __forceinline__ void attn_q_batch(
    const uint4* __restrict__ q_pay,   const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay,  const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
#ifdef __HIP__
    const int tile = blockIdx.y * R;
    const bool rel = tile >= 192, gate = tile >= 96;
    dense_tiled<2304, NT, false, R, I8>(rel ? rel_pay : gate ? og_pay : q_pay, rel ? rel_sc : gate ? og_sc : q_sc,
        x_rot, x_stride, tile - (rel ? 192 : gate ? 96 : 0), T, rel ? rel_out : gate ? og_out : q_out, rel ? 384 : 3072,
        gate ? nullptr : q_eora_A, gate ? nullptr : q_eora_u);
#else
    __shared__ float4 s_x[NT][N2_XCH / 4];
    const int tok0 = blockIdx.x * NT;
    const int nt = min(NT, T - tok0);
    static_assert(12 % R == 0);  // No warp may straddle a projection boundary.
    const int gt = (blockIdx.y * n2_launch::DenseWarps + (threadIdx.x >> 5)) * R;
    const uint4* p = q_pay; const uint16_t* s = q_sc; float* out = q_out;
    int tile = gt, width = 3072;
    if (gt >= 192)     { p = rel_pay; s = rel_sc; tile = gt - 192; out = rel_out; width = 384; }
    else if (gt >= 96) { p = og_pay; s = og_sc; tile = gt - 96; out = og_out; }
    // On SM120 the last two warps still participate in staging x and all block barriers.
    const bool active = 204 % (n2_launch::DenseWarps * R) == 0 || gt < 204;
    dense_rows<R, NT, 2304, false>(p, s, tile, x_rot, x_stride, tok0, nt, active, s_x, out, width);
    if (gt < 96 && q_eora_A && q_eora_u) eora_rows<R, NT>(out, width, q_eora_A, q_eora_u, tile, tok0, nt);
#endif
}

// Batched k (32 row tiles) and v (32) projections.
// Global layers read k and v inputs from streams 1 and 2 of x_rot.
template <int R, int NT, bool NF5, bool EXPANDED, bool I8 = false>
__device__ __forceinline__ void attn_kv_batch(
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc,
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc,
    const float* __restrict__ x_rot, float* __restrict__ k_out, float* __restrict__ v_out,
    int is_sliding, int x_stride, int T
) {
    const int tok0 = blockIdx.x * NT;
    [[maybe_unused]] const int nt = min(NT, T - tok0);
    constexpr int groups = n2_launch::DenseGroups;
    static_assert(32 % (groups * R) == 0);
    const int gt = (blockIdx.y * groups + (POLARIS ? 0 : threadIdx.x >> 5)) * R;
    const bool is_v = gt >= 32;
    const float* x = x_rot + (is_sliding ? 0 : (is_v ? 4608 : 2304));
    const void* pay = is_v ? v_pay : k_pay;
    auto sc = is_v ? v_sc : k_sc;
    auto out = is_v ? v_out : k_out;
#ifdef __HIP__
    dense_tiled<2304, NT, NF5, R, I8>(pay, sc, x, x_stride, gt & 31, T, out, 1024, nullptr, nullptr);
#else
    __shared__ float4 s_x[NT][N2_XCH / 4];
    dense_rows<R, NT, 2304, NF5, EXPANDED ? DensePath::ExpandedNF5 : DensePath::Standard>(
        pay, sc, gt & 31, x, x_stride, tok0, nt, true, s_x, out, 1024);
#endif
}

// Batched O projection (3072 -> 2304) with EoRA.
template <int R, int NT, bool I8 = false>
__device__ __forceinline__ void oproj_batch(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
#ifdef __HIP__
    dense_tiled<3072, NT, false, R, I8>(o_pay, o_sc, o_rot, 3072, blockIdx.y * R, T, out, 2304, o_eora_A, o_eora_u);
#else
    __shared__ float4 s_x[NT][N2_XCH / 4];
    const int tok0 = blockIdx.x * NT;
    const int nt = min(NT, T - tok0);
    static_assert(72 % (n2_launch::DenseWarps * R) == 0);
    const int tile = (blockIdx.y * n2_launch::DenseWarps + (threadIdx.x >> 5)) * R;
    dense_rows<R, NT, 3072, false>(o_pay, o_sc, tile, o_rot, 3072, tok0, nt, true, s_x, out, 2304);
    if (o_eora_A && o_eora_u) eora_rows<R, NT>(out, 2304, o_eora_A, o_eora_u, tile, tok0, nt);
#endif
}

#define N2_DENSE_NT n2_launch::QTokens        // Q tokens per block (engine: DENSE_NT)
#define N2_O_NT n2_launch::OTokens           // O tokens per block (engine: O_NT)
#define N2_DENSE_ROWS n2_launch::DenseRows
#ifdef __HIP__
extern "C" __global__ void __launch_bounds__(256) n2_attn_q_batch_wide(
    const uint4* __restrict__ q_pay, const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
    attn_q_batch<n2_launch::WideRows, n2_launch::WideQKV>(q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, x_rot, q_eora_A, q_eora_u,
                                                       q_out, og_out, rel_out, x_stride, T);
}
#endif
extern "C" __global__ void N2_LAUNCH_BOUNDS(n2_launch::DenseThreads, n2_launch::DenseMinBlocks) n2_attn_q_batch(
    const uint4* __restrict__ q_pay, const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
    attn_q_batch<N2_DENSE_ROWS, N2_DENSE_NT>(q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, x_rot, q_eora_A, q_eora_u,
                                             q_out, og_out, rel_out, x_stride, T);
}
#define N2_KV_BATCH(NAME, NF5, R, NT, EXPANDED) \
extern "C" __global__ void N2_LAUNCH_BOUNDS(n2_launch::DenseThreads, n2_launch::DenseMinBlocks) NAME( \
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc, \
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc, \
    const float* __restrict__ x_rot, float* __restrict__ k_out, float* __restrict__ v_out, \
    int is_sliding, int x_stride, int T \
) { \
    attn_kv_batch<R, NT, NF5, EXPANDED>(k_pay, k_sc, v_pay, v_sc, x_rot, k_out, v_out, is_sliding, x_stride, T); \
}
// NF5 spends more instructions decoding a weight. 13 tokens give 160 blocks for T = 256, four waves on GP106.
N2_KV_BATCH(n2_attn_kv_batch_nf4, false, n2_launch::KV4Rows, n2_launch::KV4Tokens, false)
N2_KV_BATCH(n2_attn_kv_batch_nf5, true, n2_launch::KV5Rows, n2_launch::KV5Tokens, false)
#ifdef N2_BLACKWELL
N2_KV_BATCH(n2_attn_kv_batch_nf5_expanded, true, n2_launch::KV5ExpandedRows, n2_launch::KV5ExpandedTokens, true)
#endif
#ifdef __HIP__
N2_KV_BATCH(n2_attn_kv_batch_nf4_wide, false, n2_launch::KV4Rows, n2_launch::WideQKV, false)
N2_KV_BATCH(n2_attn_kv_batch_nf5_wide, true,  n2_launch::KV5Rows, n2_launch::WideQKV, false)
extern "C" __global__ void __launch_bounds__(256) n2_oproj_batch_wide(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
    oproj_batch<n2_launch::WideRows, n2_launch::WideO>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, out, T);
}
#endif
extern "C" __global__ void N2_LAUNCH_BOUNDS(n2_launch::DenseThreads, n2_launch::DenseMinBlocks) n2_oproj_batch(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
    oproj_batch<N2_DENSE_ROWS, N2_O_NT>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, out, T);
}

// ============================================================================
// One token, or a few (T <= 8, e.g. checking drafted tokens): same math as the batched kernels above, cut into many
// more, smaller blocks. The prefill shapes put a whole matrix into a handful of blocks, which leaves most SMs idle
// when there are only a few tokens.
// ============================================================================

// dense_rows with partials spread over WPR warps instead of done in turn. Each warp stages 128 columns at a time,
// so only the final sum needs a block barrier. A partial spans 384 columns (1152 for the draft down projection).
// sum[r][t] is valid in warp 0. Block: 32 * WPR threads.
template <int R, int NT, int COLS, int WPR, bool NF5, int GROUPS = N2_XCH / 128, bool PAIRS, bool I8>
__device__ __forceinline__ void dense_rows_split(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0,
                                                 const float* __restrict__ x, size_t stride, float4 (*s_x)[NT][32], float (*s_red)[32],
                                                 float (*sum)[NT]) {
    // Both entries in a pair are exact FP16 centroids. The dot stays FP32.
    constexpr int entries = POLARIS ? (NF5 ? 1024 : PAIRS ? 256 : 16) : 0;
    __shared__ uint32_t table[entries ? entries : 1];
    if constexpr (entries) {
        for (int i = threadIdx.x; i < entries; i += WPR * 32) {
            auto centroid = [](int code) {
                const float w = NF5 ? c_NF5[code] : c_NF4[code];
                return I8 ? float(__float2int_rn(w * (NF5 ? 36.139f : 38.16f))) : w;
            };
            if constexpr (entries == 16) table[i] = __float_as_int(centroid(i));
            else {
                // Two low nibbles, followed by the two high bits for NF5.
                const int a = (i & 15) | ((i >> 4) & 16), b = ((i >> 4) & 15) | ((i >> 5) & 16);
                table[i] = f2h(centroid(a)) | ((uint32_t)f2h(centroid(b)) << 16);
            }
        }
        __syncthreads();
    }
    static_assert(COLS % (128 * GROUPS * WPR) == 0);
    constexpr int NP = COLS / (128 * GROUPS);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float lut = NF5 ? c_NF5[lane] : c_NF4[lane & 15];
    // With one partial per warp, its own input tile is free after the
    // final __syncwarp(). Reuse it until warp 0 reads the sums.
    auto partial = [&](int r, int t, int p) -> float& {
        constexpr bool reuse = POLARIS || (!BLACKWELL && COLS == 2304 && R == 2);
        if constexpr (reuse && NT > 1 && NP == WPR && R <= 2)
            return r ? s_x[p][t][lane].y : s_x[p][t][lane].x;
        else
            return s_red[(r * NT + t) * NP + p][lane];
    };
    #pragma unroll
    for (int p = wid * (NP / WPR), i = 0; i < NP / WPR; ++i, ++p) {
        float part[R][NT];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[r][t] = 0.0f;
        #pragma unroll 1
        for (int g = p * GROUPS, gi = 0; gi < GROUPS; ++gi, ++g) {
            float sx[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* a = x + (size_t)t * stride + g * 128;
                if constexpr (I8) {
                    const unsigned v = __ldg(reinterpret_cast<const unsigned*>(a) + lane);
                    s_x[wid][t][lane] = make_float4(int8_t(v), int8_t(v >> 8), int8_t(v >> 16), int8_t(v >> 24));
                    sx[t] = __ldg(a + 32);
                } else s_x[wid][t][lane] = __ldg(reinterpret_cast<const float4*>(a) + lane);
            }
            __syncwarp();
            if (NF5) {
                #pragma unroll 1
                for (int k = 0; k < 2; ++k) nf5_group<R, NT, 32, entries == 1024, false, I8>(static_cast<const uint8_t*>(pay), sc, tile0, g * 2 + k, lane, lut, s_x[wid], k * 16, part, table, sx);
            }
            else nf4_group<R, NT, 32, entries, I8>(static_cast<const uint4*>(pay), sc, tile0, COLS / 128, g, lane, lut, s_x[wid], 0, part, table, sx);
            __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) partial(r, t, p) = part[r][t];
    }
    __syncthreads();
    if (wid != 0) return;
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float a = partial(r, t, 0);
            #pragma unroll
            for (int p = 1; p < NP; ++p) a += partial(r, t, p);
            sum[r][t] = a;
        }
}

// All five attention projections in one launch. Row tiles: q 0..95, o_gate 96..191, rel 192..203, idle ..207, k 208..239, v 240..271.
// Global layers read k and v inputs from streams 1 and 2 of x_rot.
#define N2_QKV_PARAMS \
    const uint4* __restrict__ q_pay, const uint16_t* __restrict__ q_sc, \
    const uint4* __restrict__ og_pay, const uint16_t* __restrict__ og_sc, \
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc, \
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc, \
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc, \
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u, \
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, \
    float* __restrict__ k_out, float* __restrict__ v_out, int is_sliding, int x_stride, int T
#define N2_QKV_ARGS q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, k_pay, k_sc, v_pay, v_sc, x_rot, q_eora_A, q_eora_u, \
    q_out, og_out, rel_out, k_out, v_out, is_sliding, x_stride, T
struct QkvTile { const void* pay; const uint16_t* sc; const float* x; float* out; int tile, width; };
__device__ __forceinline__ QkvTile qkv_tile(int gt, N2_QKV_PARAMS) {
    if (gt >= 240) return { v_pay, v_sc, x_rot + (is_sliding ? 0 : 4608), v_out, gt - 240, 1024 };
    if (gt >= 208) return { k_pay, k_sc, x_rot + (is_sliding ? 0 : 2304), k_out, gt - 208, 1024 };
    if (gt >= 192) return { rel_pay, rel_sc, x_rot, rel_out, gt - 192, 384 };
    if (gt >= 96)  return { og_pay, og_sc, x_rot, og_out, gt - 96, 3072 };
    return { q_pay, q_sc, x_rot, q_out, gt, 3072 };
}

// Project NT tokens in parallel, with 32 * WPR threads per block.
template <int NT, bool NF5, bool I8 = false>
__device__ __forceinline__ void attn_qkv_split(N2_QKV_PARAMS) {
    constexpr int R = n2_launch::q_rows(NT), WPR = n2_launch::q_warps(NT);
    __shared__ float4 s_x[WPR][NT][32];
    __shared__ float s_red[R * NT * 6][32];
    // Start the costlier K/V tiles early so the NF4 tiles can overlap them.
    // Polaris rotates 96 tiles. Both CUDA paths rotate just the 64 K/V tiles.
    const unsigned tile = blockIdx.x * R;
    const int gt = POLARIS ? (tile < 96 ? tile + 176 : tile - 96) :
                   NF5 && (BLACKWELL ? NT >= 7 : NT > 1) ? (tile < 64 ? tile + 208 : tile - 64) : tile;
    const int lane = threadIdx.x & 31;
    if (gt >= 204 && gt < 208) return;
    const QkvTile m = qkv_tile(gt, N2_QKV_ARGS);
    float sum[R][NT];
    const int stride = NT == 1 ? 0 : x_stride;
    // Only the mixed NF4/NF5 projection benefits from paired NF4 lookups on Polaris.
    constexpr bool pairs = POLARIS && NF5;
    if (NF5 && gt >= 208) dense_rows_split<R, NT, 2304, WPR, true, 3, true, I8>(m.pay, m.sc, m.tile, m.x, stride, s_x, s_red, sum);
    else                  dense_rows_split<R, NT, 2304, WPR, false, 3, pairs, I8>(m.pay, m.sc, m.tile, m.x, stride, s_x, s_red, sum);
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (gt < 96 && q_eora_A && q_eora_u) sum[r][t] = eora_add(sum[r][t], q_eora_A, m.tile + r, lane, q_eora_u + t * 32);
            m.out[t * m.width + ((m.tile + r) << 5) + lane] = sum[r][t];
        }
}

// Pascal T=7 or 8. Grid: (272 / 4R, 1, 1), block: (128, 1, 1).
template <int R, int NT, bool NF5>
__device__ __forceinline__ void attn_qkv_small(N2_QKV_PARAMS) {
    __shared__ float4 s_x[NT][N2_XCH / 4];
    const int tok0 = blockIdx.y * NT, nt = min(NT, T - tok0);
    const int gt = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const bool active = gt < 204 || gt >= 208;
    const QkvTile m = qkv_tile(gt, N2_QKV_ARGS);
    if (NF5 && blockIdx.x * 4 * R >= 208) dense_rows<R, NT, 2304, true, DensePath::SmallQKV>(m.pay, m.sc, m.tile, m.x, x_stride, tok0, nt, active, s_x, m.out, m.width);
    else                                  dense_rows<R, NT, 2304, false, DensePath::SmallQKV>(m.pay, m.sc, m.tile, m.x, x_stride, tok0, nt, active, s_x, m.out, m.width);
    if (gt < 96 && q_eora_A && q_eora_u) eora_rows<R, NT>(m.out, m.width, q_eora_A, q_eora_u, m.tile, tok0, nt);
}
#if defined(__HIP__) || defined(N2_BLACKWELL)
#define N2_QKV_BOUNDS
#else
#define N2_QKV_BOUNDS N2_LAUNCH_BOUNDS(192, 4)
#endif
#define N2_QKV_SMALL(NT) \
extern "C" __global__ void N2_QKV_BOUNDS n2_attn_qkv_nf4_t##NT(N2_QKV_PARAMS) { attn_qkv_split<NT, false>(N2_QKV_ARGS); } \
extern "C" __global__ void N2_QKV_BOUNDS n2_attn_qkv_nf5_t##NT(N2_QKV_PARAMS) { attn_qkv_split<NT, true>(N2_QKV_ARGS); }
extern "C" __global__ void n2_attn_qkv_nf4_t1(N2_QKV_PARAMS) { attn_qkv_split<1, false>(N2_QKV_ARGS); }
extern "C" __global__ void n2_attn_qkv_nf5_t1(N2_QKV_PARAMS) { attn_qkv_split<1, true>(N2_QKV_ARGS); }
N2_QKV_SMALL(2)
N2_QKV_SMALL(3)
N2_QKV_SMALL(4)
N2_QKV_SMALL(5)
N2_QKV_SMALL(6)
#if defined(__HIP__) || defined(N2_BLACKWELL)
N2_QKV_SMALL(7)
N2_QKV_SMALL(8)
#else
extern "C" __global__ void N2_LAUNCH_BOUNDS(128, 4) n2_attn_qkv_nf4_t8(N2_QKV_PARAMS) { attn_qkv_small<2, 8, false>(N2_QKV_ARGS); }
extern "C" __global__ void N2_LAUNCH_BOUNDS(128, 4) n2_attn_qkv_nf5_t8(N2_QKV_PARAMS) { attn_qkv_small<2, 8, true>(N2_QKV_ARGS); }
#endif

#define N2_OPROJ_R n2_launch::ORows
#ifdef N2_BLACKWELL
// Only 72 output tiles. Give each warp one or two 128-column groups per
// token, then one warp per token to reconstruct the eight 384-column sums.
template <int NT>
__device__ __forceinline__ float oproj_decode(const uint4* pay, const uint16_t* sc, const float* x) {
    constexpr int groups = 3072 / 128, warps = n2_launch::o_warps(NT), count = groups / warps;
    static_assert(N2_OPROJ_R == 1 && count * warps == groups && NT <= warps);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, tile = blockIdx.x;
    union Scratch {
        float4 x[warps][NT][32];
        struct { float dot[groups][NT][32], scale[groups][32]; } reduce;
    };
    static_assert(sizeof(Scratch) <= 48 * 1024);
    __shared__ Scratch s;
    float dot[count][NT], scale[count];
    const float lut = c_NF4[lane & 15];
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const int g = wid + i * warps;
        scale[i] = h2f(__ldg(sc + (tile * groups + g) * 32 + lane));
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            s.x[wid][t][lane] = __ldg(reinterpret_cast<const float4*>(x + t * 3072 + g * 128) + lane);
        __syncwarp();
        nf4_dots<1, NT, 32, 0, true>(pay, tile, groups, g, lane, lut, s.x[wid], 0, dot + i);
        if constexpr (count > 1) __syncwarp();
    }
    __syncthreads();   // finished reading x, reuse its space for the reduction
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const int g = wid + i * warps;
        s.reduce.scale[g][lane] = scale[i];
        #pragma unroll
        for (int t = 0; t < NT; ++t) s.reduce.dot[g][t][lane] = dot[i][t];
    }
    __syncthreads();
    if (wid >= NT) return 0.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float part = 0.0f;
        #pragma unroll
        for (int g = 3 * i; g < 3 * i + 3; ++g)
            part = __fmaf_rn(s.reduce.dot[g][wid][lane], s.reduce.scale[g][lane], part);
        sum = i ? sum + part : part;
    }
    return sum;
}

template <int NT>
__device__ __forceinline__ void oproj_small(const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
                                            const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out) {
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float sum = oproj_decode<NT>(o_pay, o_sc, o_rot);
    if (t >= NT) return;
    if (o_eora_A && o_eora_u) sum = eora_add(sum, o_eora_A, blockIdx.x, lane, o_eora_u + t * 32);
    out[t * 2304 + blockIdx.x * 32 + lane] = sum;
}
#else
// O projection with EoRA of N2_OPROJ_R row tiles and NT tokens: sum[r][t] in warp 0.
template <int NT, bool I8 = false>
__device__ __forceinline__ void oproj_split(const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
                                            const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float (*sum)[NT]) {
    __shared__ float4 s_x[8][NT][32];
    __shared__ float s_red[N2_OPROJ_R * NT * 8][32];
    const int tile0 = blockIdx.x * N2_OPROJ_R;
    constexpr bool pairs = POLARIS && NT >= 3;
    dense_rows_split<N2_OPROJ_R, NT, 3072, 8, false, 3, pairs, I8>(o_pay, o_sc, tile0, o_rot, 3072, s_x, s_red, sum);
    if (threadIdx.x < 32 && o_eora_A && o_eora_u)
        #pragma unroll
        for (int r = 0; r < N2_OPROJ_R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) sum[r][t] = eora_add(sum[r][t], o_eora_A, tile0 + r, threadIdx.x, o_eora_u + t * 32);
}
// Grid: (72 / N2_OPROJ_R, 1, 1), Block: (256, 1, 1).
template <int NT>
__device__ __forceinline__ void oproj_small(const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
                                            const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out) {
    float sum[N2_OPROJ_R][NT];
    oproj_split<NT>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, sum);
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int r = 0; r < N2_OPROJ_R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) out[(size_t)t * 2304 + ((blockIdx.x * N2_OPROJ_R + r) << 5) + threadIdx.x] = sum[r][t];
}
#endif
#define N2_OPROJ_SMALL(NT, ...) \
extern "C" __global__ void __VA_ARGS__ n2_oproj_t##NT(const uint4* o_pay, const uint16_t* o_sc, const float* o_rot, const uint16_t* o_eora_A, const float* o_eora_u, float* out) { \
    oproj_small<NT>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, out); \
}
N2_OPROJ_SMALL(1)
N2_OPROJ_SMALL(2)
N2_OPROJ_SMALL(3)
N2_OPROJ_SMALL(4)

#if defined(__HIP__) || defined(N2_BLACKWELL)
N2_OPROJ_SMALL(5)
N2_OPROJ_SMALL(6)
N2_OPROJ_SMALL(7)
#ifdef N2_BLACKWELL
N2_OPROJ_SMALL(8)
#endif
#else
// One Pascal block reads both row tiles once for the entire verification batch.
N2_OPROJ_SMALL(5, N2_LAUNCH_BOUNDS(256, 2))
N2_OPROJ_SMALL(6, N2_LAUNCH_BOUNDS(256, 2))
N2_OPROJ_SMALL(7, N2_LAUNCH_BOUNDS(256, 2))
N2_OPROJ_SMALL(8, N2_LAUNCH_BOUNDS(256, 2))
#endif

// One token: O projection, EoRA, short conv and residual in one launch.
extern "C" __global__ void n2_oproj_sconv_resid_1tok(
    const uint4* __restrict__ o_pay,
    const uint16_t* __restrict__ o_sc,
    const float* __restrict__ o_rot,       // [3072]
    const uint16_t* __restrict__ o_eora_A, // [72, 8, 32, 4] fp16 or nullptr
    const float* __restrict__ o_eora_u,    // [32] or nullptr
    const float* __restrict__ sconv_w,     // [2304, 4]
    float* __restrict__ sconv_st,          // [2304, 3]
    const float* __restrict__ hidden_in,   // [2304]
    float* __restrict__ resid_out,         // [2304]
    float* __restrict__ stack_push_dst,    // [2304] if layer % 6 == 0, else nullptr
    int replace_resid                      // 1 if layer % 6 == 0 else 0
) {
    float sums[N2_OPROJ_R][1];
#ifdef N2_BLACKWELL
    sums[0][0] = oproj_decode<1>(o_pay, o_sc, o_rot);
    if (threadIdx.x < 32 && o_eora_A && o_eora_u)
        sums[0][0] = eora_add(sums[0][0], o_eora_A, blockIdx.x, threadIdx.x, o_eora_u);
#else
    oproj_split<1>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, sums);
#endif
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int r = 0; r < N2_OPROJ_R; ++r) {
        const float sum = sums[r][0];
        const int row = ((blockIdx.x * N2_OPROJ_R + r) << 5) + threadIdx.x;
        float* st = sconv_st + row * 3;
        const float h3 = st[0], h2 = st[1], h1 = st[2];
        st[0] = h2; st[1] = h1; st[2] = sum;
        const float out = __fmul_rn(short_conv(sum, h1, h2, h3, sconv_w + (row << 2)), N2_SCONV), hin = hidden_in[row];
        if (replace_resid && stack_push_dst) stack_push_dst[row] = hin;
        resid_out[row] = replace_resid ? out : __fadd_rn(hin, out);
    }
}

// ============================================================================
// Grouped MoE projections: each expert row decoded once for up to NT tokens that picked the expert
//     For long prompts, shuffle the decoded weights so that one shared input load serves two or four rows.
// ============================================================================

constexpr int N2_MOE_NT = n2_launch::MoETokens, N2_MOE_MID = n2_launch::MoEMid;

// Group the T * 8 assignments by expert and split long runs into segments. Keep the short tails in separate lists
// so they can use the same kernels as decode. seg_info[128 * list + i] = { expert, count, entry offset, tag }.
// On Polaris tag 1 owns two complete segments and tag 2 marks its partner. All other tags are zero.
// For T > 8 the first two lists hold at most one segment per expert. For T <= 8
// even one segment per assignment fits in the first list (8 * 8 <= 128).
extern "C" __global__ void n2_moe_group(
    const uint32_t* __restrict__ top8_ids, int T, int nt_max,
    int* __restrict__ n_segs, int4* __restrict__ seg_info, int* __restrict__ seg_entries
) {
    __shared__ int s_cnt[128], s_off[128], s_fill[128], s_wcnt[4], s_n[3];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (tid < 128) { s_cnt[tid] = 0; s_fill[tid] = 0; }
    if (tid < 3) s_n[tid] = 0;
    __syncthreads();
    const int n = T * 8;
    for (int i = tid; i < n; i += blockDim.x) atomicAdd(&s_cnt[top8_ids[i] & 127u], 1);
    __syncthreads();
    // Thread = expert. Sum entry counts first inside the warp, then across the four warps.
    int c = 0, c_end = 0;
    if (tid < 128) {
        c_end = c = s_cnt[tid];
        #pragma unroll
        for (int k = 1; k < 32; k <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, c_end, k);
            if (lane >= k) c_end += v;
        }
        if (lane == 31) s_wcnt[wid] = c_end;
    }
    __syncthreads();
    if (tid < 128) {
        for (int w = 0; w < wid; ++w) c_end += s_wcnt[w];
        const int c0 = c_end - c;
        s_off[tid] = c0;
        const int tail_max = T <= 8 ? 8 : n2_launch::SmallMoE;
#ifdef __HIP__
        // Reserve adjacent descriptors for pairs of complete segments.
        // Each retains the original entry count and a separate packed row.
        const int pairs = nt_max == N2_MOE_NT && T > 8 ? c / (2 * N2_MOE_NT) : 0;
        if (pairs) {
            const int start = atomicAdd(&s_n[2], 2 * pairs);
            for (int j = 0; j < 2 * pairs; ++j) {
                seg_info[256 + start + j] = make_int4(tid, N2_MOE_NT, c0 + j * N2_MOE_NT, 1 + (j & 1));
            }
        }
        for (int j = 2 * pairs * N2_MOE_NT; j < c; j += nt_max) {
#else
        for (int j = 0; j < c; j += nt_max) {
#endif
            const int cnt = min(nt_max, c - j);
            const int list = cnt <= tail_max ? 0 : cnt <= N2_MOE_MID ? 1 : 2;
            const int i = atomicAdd(&s_n[list], 1);
            seg_info[128 * list + i] = make_int4(tid, cnt, c0 + j, 0);
        }
    }
    __syncthreads();
    if (tid < 3) n_segs[tid] = s_n[tid];
    for (int i = tid; i < n; i += blockDim.x) {
        int e = (int)(top8_ids[i] & 127u);
        int j = atomicAdd(&s_fill[e], 1);
        seg_entries[s_off[e] + j] = i;
    }
}

// Within each set of R tokens, lane group g holds token g for row group g ^ r in slot r. Exchange dots with group g ^ r,
// then undo the XOR on the token index one bit at a time.
template <int R, int NT>
__device__ __forceinline__ void moe_restore_rows(int32_t* v, int lane) {
    constexpr int STRIDE = 32 / R;
    #pragma unroll
    for (int t = 0; t < NT; t += R) {
        #pragma unroll
        for (int r = 1; r < R; ++r) v[t + r] = __shfl_xor_sync(0xFFFFFFFFu, v[t + r], r * STRIDE);
        #pragma unroll
        for (int bit = 1; bit < R; bit *= 2) {
            #pragma unroll
            for (int r = 0; r < R; ++r) if (!(r & bit) && (lane & (STRIDE * bit))) {
                const auto tmp = v[t + r];
                v[t + r] = v[t + r + bit];
                v[t + r + bit] = tmp;
            }
        }
    }
}

// iacc[t] = dot product of a 576-weight sub-block with token t, for cnt <= NT tokens.
template <int RATE, int NT>
__device__ __forceinline__ void trellis_subblock_tokens(
    const uint8_t* __restrict__ sub_ptr, const int4 (*s_xq)[36], const int32_t* __restrict__ s_x128, int cnt,
    const uint32_t* __restrict__ s_lut, const uint32_t* __restrict__ codebook, int lane, int32_t* iacc
) {
    // Each of the R lane groups handles every R-th token, reusing its input for R rows. A lane still decodes just one row.
    constexpr int R = NT <= n2_launch::SmallMoE ? 1 : NT == N2_MOE_NT ? 4 : 2;
    constexpr int STRIDE = 32 / R;
    constexpr int TB = NT <= n2_launch::SmallMoE ? NT : 4;
    static_assert(NT % TB == 0 && TB % R == 0);
    const int group = (lane / STRIDE) & (R - 1);
    TrellisReader<RATE> reader(sub_ptr, lane);
    #pragma unroll
    for (int t = 0; t < NT; ++t) iacc[t] = 0;
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
        uint32_t h[16];
        reader.next(k, h);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t w[R][4];
            // On Pascal, move one of the four random shared loads to the read-only cache for small batches.
            constexpr bool cached = !POLARIS && !BLACKWELL && NT <= n2_launch::SmallMoE;
            w[0][0] = trellis_decode<cached>(h[q * 4], s_lut, codebook);
            #pragma unroll
            for (int j = 1; j < 4; ++j) w[0][j] = trellis_decode(h[q * 4 + j], s_lut);
            #pragma unroll
            for (int r = 1; r < R; ++r) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) w[r][j] = __shfl_xor_sync(0xFFFFFFFFu, w[0][j], r * STRIDE);
            }
            #pragma unroll
            for (int tb = 0; tb < NT; tb += TB) {
                if (NT != N2_MOE_NT && cnt <= tb) break;   // most long segments are full
                #pragma unroll
                for (int t = tb; t < tb + TB; t += R) {
                    const int4 x = s_xq[t + group][k * 4 + q];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto a = trellis_dot4(w[r][1], x.y, trellis_dot4(w[r][0], x.x, iacc[t + r]));
                        iacc[t + r] = trellis_dot4(w[r][3], x.w, trellis_dot4(w[r][2], x.z, a));
                    }
                }
            }
        }
    }
    if constexpr (R > 1) moe_restore_rows<R, NT>(iacc, lane);
    #pragma unroll
    for (int t = 0; t < NT; ++t) iacc[t] -= s_x128[t];
}

// One segment (expert, <= NT tokens) per blockIdx.y; 8 warps = 8 row tiles sharing the LUT and the inputs.
// NSUB sub-blocks of 576 inputs: 4 for gate-up (2304), 2 for down (1152). Grid: (9, max_segments, 1), Block: (256, 1, 1).
// Per-token math is that of n2_moe_gu_trellis / n2_moe_dn_trellis. x_by_entry: x row = entry (tok * 8 + slot), else tok.
template <int NT>
__device__ __forceinline__ void trellis_subblock_rate(
    int rate, const uint8_t* __restrict__ sp, const int4 (*s_xq)[36], const int32_t* __restrict__ s_x128, int cnt,
    const uint32_t* __restrict__ s_lut, const uint32_t* __restrict__ codebook, int lane, int32_t* iacc
) {
    switch (rate) {
        case 4:  trellis_subblock_tokens<4, NT>(sp, s_xq, s_x128, cnt, s_lut, codebook, lane, iacc); break;
        case 5:  trellis_subblock_tokens<5, NT>(sp, s_xq, s_x128, cnt, s_lut, codebook, lane, iacc); break;
        case 6:  trellis_subblock_tokens<6, NT>(sp, s_xq, s_x128, cnt, s_lut, codebook, lane, iacc); break;
        case 7:  trellis_subblock_tokens<7, NT>(sp, s_xq, s_x128, cnt, s_lut, codebook, lane, iacc); break;
        default: trellis_subblock_tokens<8, NT>(sp, s_xq, s_x128, cnt, s_lut, codebook, lane, iacc); break;
    }
}

#ifdef __HIP__
// Transpose 8 or 16 tokens x 64 activations. Each scalar load supplies one signed pair per token
// to all 64 lanes. Rows 288 and 289 hold nine split flags per sub-block, row 290 holds scales.
extern "C" __global__ void __launch_bounds__(256) n2_moe_pack(
    int nsub, const int* __restrict__ n_segs, const int4* __restrict__ seg_info, const int* __restrict__ seg_entries,
    const int4* __restrict__ x, float* __restrict__ out, int max_x_norm2
) {
    static_assert(N2_MOE_MID == 8 && N2_MOE_NT == 16);
    const int nt = blockDim.x / 16;
    if ((int)blockIdx.y >= *n_segs) return;
    const int4 si = seg_info[blockIdx.y];
    const int sub = blockIdx.x / 9, k = blockIdx.x % 9;
    const int src_t = threadIdx.x / 16, src_q = threadIdx.x % 16;
    const int e = seg_entries[si.z + (src_t < si.y ? src_t : 0)];
    const int4* src = x + ((nsub == 4 ? e >> 3 : e) * nsub + sub) * N2_XQ;
    float* dst = out + (blockIdx.y * nsub + sub) * nt * n2_launch::MoEPack;
    __shared__ int words[N2_MOE_NT][17];
    words[src_t][src_q] = reinterpret_cast<const int*>(src)[k * 16 + src_q];
    if (k == 0 && src_q == 0) dst[n2_launch::MoEScales * nt + src_t] = __int_as_float(src[36].x);
    __syncthreads();
    const int t = threadIdx.x & (nt - 1), q = nt == 8 ? threadIdx.x / 8 : threadIdx.x / 16;
    const int v = words[t][q];
    int* rows = reinterpret_cast<int*>(dst);
    const int2 p = trellis_x_pairs(v);
    const int norm = __dp4a(v, v, 0);
    int even = p.x;
    if (nt == N2_MOE_NT) {
        // Adjacent groups of 16 lanes hold successive codewords. Find the
        // largest squared norm of these eight inputs across all tokens.
        const int other = __shfl_xor_sync(0xffffffffu, norm, 16);
        // Reserve zero for a pair that needs two-product extraction.
        // Every real sum of eight squares is smaller than the budget.
        constexpr int budget = 32767u * 32767u / TRELLIS_NORM_UNIT;
        int total = max(norm, other) > max_x_norm2 ? budget + 1 : norm + other;
        #pragma unroll
        for (int m = 1; m <= 8; m *= 2) total = max(total, __shfl_xor_sync(0xffffffffu, total, m));
        // Signed 24-bit MADs ignore the top byte. Use it for the largest
        // safe sum of two rounded weight norms. Keep the sign bit clear.
        const int limit = min(127u, budget / (unsigned)max(1, total));
        even = (even & 0x00ffffff) | (limit << 24);
    }
    rows[((k * 16 + q) * 2 + 0) * nt + t] = even;
    rows[((k * 16 + q) * 2 + 1) * nt + t] = p.y;
    // Cauchy-Schwarz bounds the signed dot for every codebook entry and sign/rotation.
    // A single outlier sends the whole 64-value chunk through the split path.
    const int split = __syncthreads_or(norm > max_x_norm2);
    if (threadIdx.x == 0) rows[n2_launch::MoEFlags * nt + k] = split;
}

struct TrellisCodeword {
    uint2 raw;  // Biased weights and the sign/rotation selector.
    int norm;
};

__device__ __forceinline__ TrellisCodeword trellis_read_with_norm(uint32_t h, const uint32_t* lut, bool hi = false) {
    const uint2 p = trellis_indices(h, hi);
    return {trellis_read(p, lut), (int)lut[N2_TRELLIS_LUT + p.x]};
}

// Flush a partial dot before the next packed multiply. A split chunk
// needs one extraction per two terms, otherwise the norm test decides
// between one extraction per four terms and one per eight.
__device__ __forceinline__ void trellis_flush(int* out, int* part) {
    #pragma unroll
    for (int t = 0; t < N2_MOE_NT; ++t) {
        out[t] = trellis_add_high(part[t], out[t]);
        part[t] = 32768;
    }
}

// For 13 to 16 tokens, try one signed extraction per eight products.
template <int NT, int ACTIVE, bool SPLIT>
__device__ __forceinline__ void trellis_chunk_dot(
    const uint32_t* h, const uint32_t* lut, const int* rows, int* dots
) {
    if constexpr (NT == N2_MOE_NT && ACTIVE == NT && !SPLIT) {
        using Row = int __attribute__((ext_vector_type(NT)));
        const Row* src = reinterpret_cast<const Row*>(rows);
        Row next_x = src[0];
        TrellisCodeword next_a = trellis_read_with_norm(h[0], lut);
        #pragma unroll
        for (int q = 0; q < 16; q += 2) {
            const TrellisCodeword a = next_a;
            const TrellisCodeword b = trellis_read_with_norm(h[q + 1], lut);
            const Row x = next_x, y = src[2 * q + 1];
            const Row u = src[2 * q + 2];
            const uint2 wa = trellis_w_pairs(trellis_unpack(a.raw));
            int part[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int p = trellis_mad24(wa.x, x[t], 32768);
                part[t] = trellis_mad24(wa.y, y[t], p);
            }
            __builtin_amdgcn_sched_barrier(0);  // Limit the number of live scalar rows.
            const Row v = src[2 * q + 3];
            // On every lane, Cauchy-Schwarz must bound the eight-product
            // dot by 32767. The same bound holds for the sum of the four
            // low products, which use subsets of both vectors. Otherwise
            // extract the first four now and seed the next four separately.
            const int limit = x[0] >> 24;
            if (__builtin_expect(__ballot(a.norm + b.norm > limit) != 0, 0)) trellis_flush(dots, part);
            // Start the next scalar and LDS reads before the second dot.
            if (q < 14) {
                next_x = src[2 * q + 4];
                next_a = trellis_read_with_norm(h[q + 2], lut);
            }
            __builtin_amdgcn_sched_barrier(0);
            const uint2 wb = trellis_w_pairs(trellis_unpack(b.raw));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int p = trellis_mad24(wb.x, u[t], part[t]);
                const int ab = trellis_mad24(wb.y, v[t], p);
                dots[t] = trellis_add_high(ab, dots[t]);
            }
        }
        return;
    }
    // Fully unroll ordinary medium chunks. The scheduler barrier lets the
    // next pair of LUT reads overlap the current dot without synchronizing lanes.
    constexpr bool medium = NT == N2_MOE_MID;
    constexpr int UNROLL = medium ? (SPLIT ? 2 : 16) : (SPLIT ? 1 : 2);
    #pragma unroll UNROLL
    for (int q = 0; q < 16; ++q) {
        uint2 words, w;
        if constexpr (medium) {
            words = trellis_read(trellis_indices(h[q]), lut);
            __builtin_amdgcn_sched_barrier(0);
        } else w = trellis_w_pairs(trellis_decode(h[q], lut));
        using Row = int __attribute__((ext_vector_type(ACTIVE)));
        const int* v = rows + q * 2 * NT;
        const Row even = *reinterpret_cast<const Row*>(v), odd = *reinterpret_cast<const Row*>(v + NT);
        if constexpr (medium) w = trellis_w_pairs(trellis_unpack(words));
        #pragma unroll
        for (int t = 0; t < ACTIVE; ++t) {
            const int a = trellis_mad24(w.x, even[t], 32768);
            if constexpr (SPLIT) {
                const int b = trellis_mad24(w.y, odd[t], 32768);
                dots[t] = trellis_add_high(a, trellis_add_high(b, dots[t]));
            } else {
                const int ab = trellis_mad24(w.y, odd[t], a);
                dots[t] = trellis_add_high(ab, dots[t]);
            }
        }
    }
}

// Specialize ordinary medium dots for each width from 3 to 8. With
// small-batch kernels disabled, counts 1 and 2 use the padded width 3.
// Larger groups keep widths 10, 12 and the guarded 16-token dot.
template <int NT, int ACTIVE = NT == N2_MOE_MID ? 3 : N2_MOE_MID + 2>
__device__ __forceinline__ void trellis_chunk_width(
    int cnt, const uint32_t* h, const uint32_t* lut, const int* rows, int* dots
) {
    constexpr int next = NT == N2_MOE_MID ? ACTIVE + 1 : (ACTIVE == 12 ? NT : ACTIVE + 2);
    if constexpr (ACTIVE < NT) if (cnt > ACTIVE) return trellis_chunk_width<NT, next>(cnt, h, lut, rows, dots);
    trellis_chunk_dot<NT, ACTIVE, false>(h, lut, rows, dots);
}

// Only the bitstream read depends on rate. Share the unrolled dot loop across all rates.
template <int RATE>
__device__ __forceinline__ void trellis_chunk(
    __amdgpu_buffer_rsrc_t buffer, unsigned off, int step, int lane, int k, uint32_t& carry, uint32_t* h
) {
    TrellisReader<RATE, true> r(buffer, off, step, lane, carry);
    r.next(k, h, false);   // the next chunk uses a fresh reader
    carry = r.w0;
}

// Read and decode each weight once for two full segments. Keep the
// per-segment norm tests independent. An outlier splits only its
// own pair of codewords, leaving the other segment unaffected.
template <int NSUB>
__device__ __forceinline__ void trellis_chunk_dual(
    const uint32_t* h, const uint32_t* lut, const int* data, int* dots
) {
    constexpr int NT = N2_MOE_NT, stride = NSUB * NT * n2_launch::MoEPack;
    using Row = int __attribute__((ext_vector_type(NT)));
    // Store two states per register. The hash uses the low 16 bits of
    // its first product, so each half can be read directly.
    uint32_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) packed[i] = prmt32(h[2 * i], h[2 * i + 1], 0x05040100u);
    const Row* src = reinterpret_cast<const Row*>(data);
    Row next_x = src[0];
    TrellisCodeword next_a = trellis_read_with_norm(packed[0], lut);
    #pragma unroll
    for (int q = 0; q < 16; q += 2) {
        const TrellisCodeword a = next_a;
        const TrellisCodeword b = trellis_read_with_norm(packed[q / 2], lut, true);
        const uint2 wa = trellis_w_pairs(trellis_unpack(a.raw));
        const uint2 wb = trellis_w_pairs(trellis_unpack(b.raw));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const Row* cur = src + j * (stride / NT) + 2 * q;
            int* out = dots + NT * j;
            // Keep at most three scalar rows live. Schedule a row of
            // independent MADs after each load to hide scalar latency.
            const Row x = next_x, y = cur[1], u = cur[2];
            const int bound = x[0] >> 24;
            int part[NT];
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[t] = trellis_mad24(wa.x, x[t], 32768);
            if (__builtin_expect(!bound, 0)) trellis_flush(out, part);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[t] = trellis_mad24(wa.y, y[t], part[t]);
            __builtin_amdgcn_sched_barrier(0);
            const Row v = cur[3];
            // Same bound as the 16-token path, independently for each segment.
            if (__builtin_expect(__ballot(a.norm + b.norm > bound) != 0, 0)) trellis_flush(out, part);
            if (!j) next_x = src[stride / NT + 2 * q];
            else if (q < 14) {
                next_x = src[2 * q + 4];
                next_a = trellis_read_with_norm(packed[q / 2 + 1], lut);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[t] = trellis_mad24(wb.x, u[t], part[t]);
            if (__builtin_expect(!bound, 0)) trellis_flush(out, part);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int ab = trellis_mad24(wb.y, v[t], part[t]);
                out[t] = trellis_add_high(ab, out[t]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <int NT, int NSUB, bool DUAL = false>
__device__ __forceinline__ void trellis_subblock_packed(
    int rate, int cnt, const uint8_t* __restrict__ sp, const float* __restrict__ x,
    const uint32_t* __restrict__ lut, int lane, int* dots
) {
    const int* rows = reinterpret_cast<const int*>(x);
    unsigned off;
    const auto buffer = trellis_buffer(sp, (NSUB + 1) * 576 * rate, off);
    // The last word's low 16 bits contain all the wraparound bits.
    // The last stripe has lane strides 8, 2, 4, 2, 16 for rates 4..8.
    const int stride = 2 * (rate & -rate);
    const int tail = rate * 576 - (31 - lane) * stride - (rate & 1 ? 2 : 4);
    uint32_t carry = __builtin_amdgcn_raw_buffer_load_b16(buffer, off + tail, 0, 0);
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
        uint32_t h[16];
        const int step = k * rate * 64;
        switch (rate) {
            case 4:  trellis_chunk<4>(buffer, off, step, lane, k, carry, h); break;
            case 5:  trellis_chunk<5>(buffer, off, step, lane, k, carry, h); break;
            case 6:  trellis_chunk<6>(buffer, off, step, lane, k, carry, h); break;
            case 7:  trellis_chunk<7>(buffer, off, step, lane, k, carry, h); break;
            default: trellis_chunk<8>(buffer, off, step, lane, k, carry, h); break;
        }
        const unsigned split = rows[n2_launch::MoEFlags * NT + k];
        const int* const data = rows + k * 16 * 2 * NT;
        if constexpr (DUAL) {
            trellis_chunk_dual<NSUB>(h, lut, data, dots);
        } else if (__builtin_expect(!split, 1)) trellis_chunk_width<NT>(cnt, h, lut, data, dots);
        else if (NT == N2_MOE_MID && cnt <= 4) trellis_chunk_dot<NT, 4, true>(h, lut, data, dots);
        else trellis_chunk_dot<NT, NT, true>(h, lut, data, dots);
    }
}

// Add each sub-block in decode order. The first partial stays in a register.
template <int NSUB>
__device__ __forceinline__ void trellis_sum(float& sum, const uint32_t* scratch, int tid, int t) {
    constexpr int threads = 256, rows = threads / NSUB;
    const uint32_t* p = scratch + t * (threads - rows) + tid;
    sum += __uint_as_float(p[0]);
    if constexpr (NSUB == 4) sum = sum + __uint_as_float(p[rows]) + __uint_as_float(p[2 * rows]);
}

// Reuse the partial buffer for one segment at a time. All threads reach
// both barriers before the first wave or two scatter a segment's results.
template <int NSUB>
__device__ __forceinline__ void trellis_finish_dual(
    const int* __restrict__ iacc, const float* __restrict__ data, const int* __restrict__ entries,
    const uint16_t* __restrict__ al, uint32_t* __restrict__ scratch, float* __restrict__ out
) {
    constexpr int NT = N2_MOE_NT, threads = 256, rows = threads / NSUB;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * rows + tid;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float sum[NT];
        const float* sc = data + j * (NSUB * NT * n2_launch::MoEPack) + n2_launch::MoEScales * NT;
        #pragma unroll
        for (int t = 0; t < NT; ++t) sum[t] = __fmul_rn((float)iacc[j * NT + t], sc[t]);
        __syncthreads();
        if (tid >= rows) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) scratch[t * (threads - rows) + tid - rows] = __float_as_uint(sum[t]);
        }
        __syncthreads();
        if (tid < rows) {
            const float a = h2f(__ldg(al + row)) * (1.0f / 36.0f);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (!(t & 7)) __builtin_amdgcn_sched_barrier(0);
                trellis_sum<NSUB>(sum[t], scratch, tid, t);
                out[(size_t)entries[j * NT + t] * 2304 + row] = sum[t] * a;
            }
        }
    }
}

#endif

#ifdef __HIP__
// Short runs use the same decoder as one token. Adjacent 32-lane groups cover the
// sub-blocks of a row in parallel and add their scaled partials in the original order.
template <int NW, int NSUB, bool X_BY_ENTRY>
__device__ __forceinline__ void moe_pair_sums(
    const uint8_t* tile_ptr, int rate, const int4* x, const int* entries, int cnt,
    const uint32_t* lut, float* sums
) {
    static_assert(NW >= 2 * NSUB && NW % NSUB == 0);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int sub = wid % NSUB, slot = wid / NSUB;
    __shared__ int4 q[2][NSUB][72];
    __shared__ int2 info[2][NSUB];
    __shared__ float part[2][NW * 32];
    if (slot < cnt) {
        const int e = entries[slot];
        const int4* src = x + ((X_BY_ENTRY ? e : e >> 3) * NSUB + sub) * N2_XQ;
        if (cnt == 1) {
            const int4 xe = load_xq(src, q[slot][sub], lane);
            if (lane == 0) info[slot][sub] = make_int2(xe.x, xe.y);
        } else {
            #pragma unroll
            for (int i = lane; i < 36; i += 32) {
                const int4 v = __ldg(src + i);
                const int2 a = trellis_x_pairs(v.x), b = trellis_x_pairs(v.y);
                const int2 c = trellis_x_pairs(v.z), d = trellis_x_pairs(v.w);
                q[slot][sub][2 * i] = make_int4(a.x, a.y, b.x, b.y);
                q[slot][sub][2 * i + 1] = make_int4(c.x, c.y, d.x, d.y);
            }
            if (lane == 0) info[slot][sub] = make_int2(__ldg(src + 36).x, 0);
        }
    }
    __syncthreads();
    const uint8_t* sp = tile_ptr + sub * rate * 576;
    const int2 dots = cnt == 1 ? trellis_short_rate<1>(rate, sp, q[0][sub], nullptr, lut, nullptr, lane)
                               : trellis_short_rate<2>(rate, sp, q[0][sub], q[1][sub], lut, nullptr, lane);
    #pragma unroll
    for (int t = 0; t < 2; ++t) if (t < cnt) {
        const int2 v = info[t][sub];
        part[t][tid] = __fmul_rn((float)((t ? dots.y : dots.x) - v.y), __int_as_float(v.x));
    }
    __syncthreads();
    if (sub != 0) return;
    #pragma unroll
    for (int t = 0; t < 2; ++t) if (t < cnt) {
        sums[t] = part[t][tid] + part[t][tid + 32];
        if constexpr (NSUB == 4) sums[t] = sums[t] + part[t][tid + 64] + part[t][tid + 96];
    }
}
#endif

#ifndef N2_BLACKWELL
// NW warps per block. The small kernel dispatches on the token count: most experts then serve only one or two tokens.
template <int NT, int NW, int NSUB, bool X_BY_ENTRY>
__device__ __forceinline__ void moe_grouped(
    const uint8_t* __restrict__ pay, const uint16_t* __restrict__ al, const uint4* __restrict__ moe_meta,
    const int* __restrict__ n_segs, const int4* __restrict__ seg_info, const int* __restrict__ seg_entries,
    const int4* __restrict__ x, const uint32_t* __restrict__ exp_lut_i8, float* __restrict__ out
) {
    if ((int)blockIdx.y >= *n_segs) return;
    const int4 si = seg_info[blockIdx.y];
    const int eid = si.x, cnt = si.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
#ifdef __HIP__
    constexpr int tiles = NW / NSUB;
    constexpr bool pairs = NT == n2_launch::SmallMoE;
    if constexpr (NT == N2_MOE_NT) {
        if (si.w == 2) return;  // The preceding block row handles this segment.
    }
    const int tile = blockIdx.x * tiles + (pairs ? wid / NSUB : wid % tiles);
    const int* s_ent = seg_entries + si.z;
#else
    const int tile = blockIdx.x * NW + wid;
    __shared__ uint32_t s_lut[N2_TRELLIS_LUT];
    __shared__ int4 s_xq[NT][36];
    __shared__ float s_xsc[NT];
    __shared__ int32_t s_x128[NT];
    __shared__ int s_ent[NT];
    stage_trellis_lut<NW * 32>(s_lut, exp_lut_i8);
    // Make room for the current integer products without changing segment sizes.
    // Each lane owns the same eight slots across the complete sub-block loop.
    constexpr int saved = NT == N2_MOE_NT ? 8 : 0;
    __shared__ volatile float carry[saved ? saved * NW * 32 : 1];
    // Fill unused slots from entry 0. The Pascal medium kernel processes four tokens at a time.
    const int nload = NT == N2_MOE_NT ? NT : NT == N2_MOE_MID ? (cnt + 3) & ~3 :
                      NT == 8 && cnt > 4 ? (cnt + 1) & ~1 : cnt;  // 5 and 7 use six- and eight-token dots
    if (tid < NT) {
        s_ent[tid] = (tid < cnt) ? seg_entries[si.z + tid] : 0;
        if (NT != N2_MOE_NT) { s_xsc[tid] = 0.0f; s_x128[tid] = 0; }
    }
#endif
    const uint4 meta = __ldg(moe_meta + eid);
    const int rate = (int)(NSUB == 4 ? meta.x : meta.y);
    // At most 72 * 4 * 8 * 576 bytes per expert. Keeping the tile offset
    // in 32 bits leaves room for three waves per SIMD on Polaris.
    const int sub_bytes = rate * 576;
    const uint8_t* tile_ptr = pay + (NSUB == 4 ? meta.z : meta.w) + tile * NSUB * sub_bytes;

    float sum[NT];
#ifdef __HIP__
    // Packed inputs are uniform within a wave. Cover 64 gate/up or 128
    // down rows per block, with a separate wave for each 576-column part.
    constexpr int threads = NW * 32, rows = threads / NSUB;
    static_assert(rows % 64 == 0);
    constexpr int partials = NT * (threads - rows);
    constexpr bool guarded = NT == N2_MOE_NT;
    constexpr int space = N2_TRELLIS_LUT + (guarded ? 1024 : 0);
    __shared__ uint32_t scratch[partials > space ? partials : space];
    stage_trellis_lut<threads, guarded>(scratch, exp_lut_i8);
    if constexpr (pairs) {
        moe_pair_sums<NW, NSUB, X_BY_ENTRY>(tile_ptr, rate, x, s_ent, cnt, scratch, sum);
        if (wid % NSUB) return;
    } else {
        const int sub = __builtin_amdgcn_readfirstlane(tid / rows);
        const uint8_t* sp = tile_ptr + sub * sub_bytes;
        const float* data = reinterpret_cast<const float*>(x) + (blockIdx.y * NSUB + sub) * NT * n2_launch::MoEPack;
        __syncthreads();
        if constexpr (NT == N2_MOE_NT) {
            if (si.w == 1) {
                static_assert(threads == 256);
                int32_t pair[2 * NT] = {};
                trellis_subblock_packed<NT, NSUB, true>(rate, cnt, sp, data, scratch, lane, pair);
                trellis_finish_dual<NSUB>(pair, data, s_ent, al + eid * 2304, scratch, out);
                return;
            }
        }
        int32_t iacc[NT] = {};
        trellis_subblock_packed<NT, NSUB>(rate, cnt, sp, data, scratch, lane, iacc);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            sum[t] = __fmul_rn((float)iacc[t], data[n2_launch::MoEScales * NT + t]);

        // Reuse the codebook space. Keep the first partial in registers
        // and add the remaining ones in the same order as single-token decode.
        __syncthreads();
        if (tid >= rows) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) scratch[t * (threads - rows) + tid - rows] = __float_as_uint(sum[t]);
        }
        __syncthreads();
        if (tid >= rows) return;
        #pragma unroll
        for (int t = 0; t < NT; ++t) if (t < cnt)
            trellis_sum<NSUB>(sum[t], scratch, tid, t);
    }
#else
    #pragma unroll 1
    for (int sub = 0; sub < NSUB; ++sub) {
        __syncthreads();
        int32_t iacc[NT] = {};
        const uint8_t* sp = tile_ptr + sub * sub_bytes;
        {
            #pragma unroll 1
            for (int t = wid; t < nload; t += NW) {
                const int4 e = load_xq(x + ((size_t)(X_BY_ENTRY ? s_ent[t] : (s_ent[t] >> 3)) * NSUB + sub) * N2_XQ, s_xq[t], lane);
                if (lane == 0) { s_xsc[t] = __int_as_float(e.x); s_x128[t] = e.y; }
            }
            __syncthreads();
            if constexpr (NT > n2_launch::SmallMoE) trellis_subblock_rate<NT>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
            else if (cnt == 1) trellis_subblock_rate<1>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
            else if (NT == 2 || cnt == 2) trellis_subblock_rate<2>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
            else if constexpr (NT > 2) {
                if (cnt == 3)      trellis_subblock_rate<3>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
                else if (cnt == 4) trellis_subblock_rate<4>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
                else if (cnt <= 6) trellis_subblock_rate<6>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
                else               trellis_subblock_rate<8>(rate, sp, s_xq, s_x128, cnt, s_lut, exp_lut_i8, lane, iacc);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float part = __fmul_rn((float)iacc[t], s_xsc[t]);  // no FMA: the per-token kernels round it first
            if (t >= NT - saved) {
                const int slot = (t - (NT - saved)) * (NW * 32) + tid;
                carry[slot] = (sub == 0) ? part : carry[slot] + part;
            } else {
                sum[t] = (sub == 0) ? part : sum[t] + part;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < saved; ++t) sum[NT - saved + t] = carry[t * (NW * 32) + tid];
#endif
    const int row = (tile << 5) + lane;
    const float a = h2f(__ldg(al + (size_t)eid * 2304 + row)) * (1.0f / 36.0f);
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < cnt) out[(size_t)s_ent[t] * 2304 + row] = sum[t] * a;
}
#else
// Blackwell uses u8 by s8 tensor cores for the exact integer sub-block sums.
// c += A . B for A = 16 rows x 32 columns (u8) and B = 32 x 8 (s8). With g = lane / 4 and q = lane % 4, a lane holds
//   a[0], a[2] = row g,     bytes 4q .. 4q + 3 and 16 + 4q .. 19 + 4q       a[1], a[3] = the same of row g + 8
//   b[0], b[1] = column g,  bytes 4q .. 4q + 3 and 16 + 4q .. 19 + 4q
//   c[0], c[1] = row g,     columns 2q and 2q + 1                           c[2], c[3] = the same of row g + 8
__device__ __forceinline__ void mma_u8s8(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int32_t b0, int32_t b1, int32_t* c) {
    int32_t d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}

// v[i] = v[i ^ q] for i, q = 0 .. 3
__device__ __forceinline__ void xor_permute4(uint32_t* v, int q) {
    #pragma unroll
    for (int bit = 1; bit < 4; bit *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (!(i & bit)) {
            const uint32_t lo = v[i], hi = v[i + bit];
            v[i] = (q & bit) ? hi : lo;
            v[i + bit] = (q & bit) ? lo : hi;
        }
    }
}
// In: v[i] = quarter i of this lane's row. Out: v[r] = quarter q = lane % 4 of row r of the four lanes.
__device__ __forceinline__ void quad_transpose(uint32_t* v, int q) {
    xor_permute4(v, q);
    #pragma unroll
    for (int r = 1; r < 4; ++r) v[r] = __shfl_xor_sync(0xFFFFFFFFu, v[r], r);
    xor_permute4(v, q);
}

// Reads the stream of one row per lane like TrellisReader, but returns 4 of the 16 states of a chunk for each of the 4 rows
// 4g .. 4g + 3. The quad exchanges the compressed bits, before decoding: 1 word per 4 states up to rate 5, 2 words above.
template <int RATE>
struct TrellisQuadReader {
    static constexpr int N = TrellisReader<RATE>::N;
    static constexpr bool WIDE = 3 * RATE + 16 > 32;    // four states span more than 32 bits
    TrellisReader<RATE> in;
    __device__ __forceinline__ TrellisQuadReader(const uint8_t* sub_ptr, int lane) : in(sub_ptr, lane) {}

    // The 32 bits that end at bit END of a chunk. w[0] = last word of the chunk before. The last word of an odd rate repeats 16 bits.
    template <int END> __device__ __forceinline__ static uint32_t window(const uint32_t* w) {
        constexpr int i = (END + 31) / 32;
        constexpr bool tail = (RATE & 1) && i == N;
        constexpr int s = 32 * i - END - (tail ? 16 : 0);
        static_assert(END > 0 && i <= N && s >= 0 && s < 32 && !(tail && s > 16));
        if constexpr (s == 0) return w[i];
        else return __funnelshift_r(w[i], tail ? w[i - 1] >> 16 : w[i - 1], s);
    }
    // h[r][j] = hash input (see TrellisReader::next) of state 4q + j of row 4g + r
    __device__ __forceinline__ void next(int k, int q, uint32_t (*h)[4]) {
        uint32_t w[N + 1];
        w[0] = in.w0;
        #pragma unroll
        for (int i = 0; i < N; ++i) w[i + 1] = in.ahead[i];
        in.w0 = w[N];
        if (k < 8) { in.ch += 64 * RATE; in.load(in.ahead, false); }

        uint32_t a[4] = { window<4 * RATE>(w), window<8 * RATE>(w), window<12 * RATE>(w), window<16 * RATE>(w) };
        quad_transpose(a, q);
        uint32_t p[4];                                  // the stream shifted by 8 bits
        if constexpr (WIDE) {
            p[0] = window<4 * RATE - 8>(w); p[1] = window<8 * RATE - 8>(w); p[2] = window<12 * RATE - 8>(w); p[3] = window<16 * RATE - 8>(w);
            quad_transpose(p, q);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) p[r] = a[r] >> 8;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t x = a[r] ^ p[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int o = (3 - j) * RATE;           // the state ends this many bits before the end of a[r]
                if constexpr (RATE % 4 == 0) {
                    const uint32_t xs = o & 7 ? x >> 4 : x, ps = o & 7 ? p[r] >> 4 : p[r];
                    h[r][j] = prmt32(xs, ps, (o >> 3) | ((4u + (o >> 3)) << TRELLIS_SEL_BITS));
                } else {
                    const uint32_t st = o <= 16 ? a[r] >> o : p[r] >> (o - 8);
                    h[r][j] = st ^ bfe32<8, 8>(st);
                }
            }
        }
    }
};

// acc[m][n] += dots of a 576-weight sub-block, + 128 * sum(x). MMA m covers rows 4g + 2m and 4g + 2m + 1 of the tile and tokens 8n + 2q
// and 8n + 2q + 1. The columns of an MMA are permuted so that lane q supplies four neighboring states of a chunk, and one int4 of the inputs.
template <int RATE, int NT>
__device__ __forceinline__ void trellis_subblock_mma(
    const uint8_t* __restrict__ sub_ptr, const int4 (*s_xq)[36], int cnt, const uint32_t* __restrict__ s_lut, int lane,
    int32_t (*acc)[NT / 8][4]
) {
    const int g = lane >> 2, q = lane & 3;
    TrellisQuadReader<RATE> reader(sub_ptr, lane);
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
        uint32_t w[4][4];
        reader.next(k, q, w);
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) w[r][j] = trellis_decode(w[r][j], s_lut);
        #pragma unroll
        for (int n = 0; n < NT / 8; ++n) {
            if (cnt <= n * 8) break;     // skip whole eight-token tiles on partial segments
            const int4 x = s_xq[min(cnt - 1, n * 8 + g)][k * 4 + q];
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                mma_u8s8(w[2 * m][0], w[2 * m + 1][0], w[2 * m][1], w[2 * m + 1][1], x.x, x.y, acc[m][n]);
                mma_u8s8(w[2 * m][2], w[2 * m + 1][2], w[2 * m][3], w[2 * m + 1][3], x.z, x.w, acc[m][n]);
            }
        }
    }
}

// Blackwell uses up to four DP4A dots or MMA with a multiple of eight
// tokens. On the MMA path a lane ends up with 4 rows x NT / 4 tokens.
template <int CAP, int NW, int NSUB, bool X_BY_ENTRY>
__device__ __forceinline__ void moe_grouped(
    const uint8_t* __restrict__ pay, const uint16_t* __restrict__ al, const uint4* __restrict__ moe_meta,
    const int* __restrict__ n_segs, const int4* __restrict__ seg_info, const int* __restrict__ seg_entries,
    const int4* __restrict__ x, const uint32_t* __restrict__ exp_lut_i8, float* __restrict__ out
) {
    constexpr int NT = (CAP + 7) / 8 * 8;
    static_assert(NT <= NW * 32 && CAP <= N2_MOE_NT);
    if ((int)blockIdx.y >= *n_segs) return;
    const int4 si = seg_info[blockIdx.y];
    const int eid = si.x, cnt = si.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int tile = (blockIdx.x * NW + wid) / (CAP == 4 ? NSUB : 1);

    __shared__ uint32_t s_lut[N2_TRELLIS_LUT];
    __shared__ int4 s_xq[NT][36];
    __shared__ float s_xsc[NT];
    __shared__ int32_t s_x128[NT];
    __shared__ int s_ent[NT];
    stage_trellis_lut<NW * 32>(s_lut, exp_lut_i8);
    // Partial groups repeat the last live input for padding. Only real tokens are stored.
    if (tid < cnt) s_ent[tid] = seg_entries[si.z + tid];

    const uint4 meta = __ldg(moe_meta + eid);
    const int rate = (int)(NSUB == 4 ? meta.x : meta.y);
    const int sub_bytes = rate * 576;
    const uint8_t* tile_ptr = pay + (NSUB == 4 ? meta.z : meta.w) + tile * NSUB * sub_bytes;

    if constexpr (CAP == 4) {
        // Two gate/up or four down tiles per block. Each warp handles one 576-column
        // sub-block. Only load and evaluate the tokens routed to this expert.
        constexpr int tiles = NW / NSUB;
        const int sub = wid % NSUB;
        __shared__ int4 input[NSUB][CAP * 36];
        __shared__ int2 scale[NSUB][CAP];
        __shared__ float part[CAP][NW * 32];
        #pragma unroll
        for (int j = 0; j < CAP; j += tiles) {
            const int t = j + wid / NSUB;
            if (t < cnt) {
                const int e = seg_entries[si.z + t];
                const int4* src = x + ((X_BY_ENTRY ? e : e >> 3) * NSUB + sub) * N2_XQ;
                const int4 v = load_xq(src, input[sub] + t * 36, lane);
                if (lane == 0) scale[sub][t] = make_int2(v.x, v.y);
            }
        }
        __syncthreads();
        const uint8_t* sp = tile_ptr + sub * sub_bytes;
        const int4* q0 = input[sub];
        const int4* q1 = q0 + 36;
        int4 sums;
        switch (cnt) {
            case 1:  sums = trellis_short_rate<1>(rate, sp, q0, nullptr, s_lut, nullptr, lane); break;
            case 2:  sums = trellis_short_rate<2>(rate, sp, q0, q1, s_lut, nullptr, lane); break;
            case 3:  sums = trellis_short_rate<3>(rate, sp, q0, q1, s_lut, nullptr, lane); break;
            default: sums = trellis_short_rate<4>(rate, sp, q0, q1, s_lut, nullptr, lane); break;
        }
        const int32_t dots[] = {sums.x, sums.y, sums.z, sums.w};
        #pragma unroll
        for (int t = 0; t < CAP; ++t) if (t < cnt) {
            const int2 v = scale[sub][t];
            part[t][tid] = __fmul_rn((float)(dots[t] - v.y), __int_as_float(v.x));
        }
        __syncthreads();
        if (sub) return;
        const int row = tile * 32 + lane;
        const float a = h2f(__ldg(al + (size_t)eid * 2304 + row)) * (1.0f / 36.0f);
        #pragma unroll
        for (int t = 0; t < CAP; ++t) if (t < cnt) {
            float sum = part[t][tid] + part[t][tid + 32];
            if constexpr (NSUB == 4) sum = sum + part[t][tid + 64] + part[t][tid + 96];
            out[s_ent[t] * 2304 + row] = sum * a;
        }
    } else {
        float sum[4][NT / 4];       // row 4g + r, token 8 * (t / 2) + 2q + t % 2
        #pragma unroll 1
        for (int sub = 0; sub < NSUB; ++sub) {
            __syncthreads();
            // Eight lanes per input let the block stage 32 prompt rows at once.
            // Short segments already have one warp for every row.
            constexpr int lanes = NT <= NW ? 32 : 8;
            #pragma unroll 1
            for (int t = tid / lanes; t < cnt; t += NW * 32 / lanes) {
                const auto entry = X_BY_ENTRY ? s_ent[t] : (s_ent[t] >> 3);
                const int4 e = load_xq<lanes>(x + ((size_t)entry * NSUB + sub) * N2_XQ, s_xq[t], tid % lanes);
                if (tid % lanes == 0) { s_xsc[t] = __int_as_float(e.x); s_x128[t] = e.y; }
            }
            __syncthreads();
            int32_t acc[2][NT / 8][4] = {};
            const uint8_t* sp = tile_ptr + sub * sub_bytes;
            switch (rate) {
                case 4:  trellis_subblock_mma<4, NT>(sp, s_xq, cnt, s_lut, lane, acc); break;
                case 5:  trellis_subblock_mma<5, NT>(sp, s_xq, cnt, s_lut, lane, acc); break;
                case 6:  trellis_subblock_mma<6, NT>(sp, s_xq, cnt, s_lut, lane, acc); break;
                case 7:  trellis_subblock_mma<7, NT>(sp, s_xq, cnt, s_lut, lane, acc); break;
                default: trellis_subblock_mma<8, NT>(sp, s_xq, cnt, s_lut, lane, acc); break;
            }
            #pragma unroll
            for (int t = 0; t < NT / 4; ++t) {
                const int tok = (t >> 1) * 8 + 2 * q + (t & 1);
                const int at = min(tok, cnt - 1);
                const int32_t x128 = s_x128[at];
                const float xsc = s_xsc[at];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int32_t dot = acc[r >> 1][t >> 1][(r & 1) * 2 + (t & 1)] - x128;
                    const float part = __fmul_rn((float)dot, xsc);     // no FMA: the per-token kernels round it first
                    sum[r][t] = (sub == 0) ? part : sum[r][t] + part;
                }
            }
        }
        const int row = (tile << 5) + 4 * g;
        float a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = h2f(__ldg(al + (size_t)eid * 2304 + row + r)) * (1.0f / 36.0f);
        #pragma unroll
        for (int t = 0; t < NT / 4; ++t) {
            const int tok = (t >> 1) * 8 + 2 * q + (t & 1);
            if (tok < cnt)          // out is aligned to 16 bytes and 2304 is a multiple of 4
                *reinterpret_cast<float4*>(out + (size_t)s_ent[tok] * 2304 + row) =
                    make_float4(sum[0][t] * a[0], sum[1][t] * a[1], sum[2][t] * a[2], sum[3][t] * a[3]);
        }
    }
}
#endif

#ifdef __HIP__
// Keep three waves per SIMD even with two segments' accumulators live.
#define N2_MOE_OCCUPANCY(NT) __attribute__((amdgpu_waves_per_eu((NT) == N2_MOE_NT ? 3 : 1)))
#else
#define N2_MOE_OCCUPANCY(NT)
#endif
#define N2_MOE_GROUPED(NAME, NT, NW, NSUB, X_BY_ENTRY) \
extern "C" __global__ void N2_MOE_OCCUPANCY(NT) N2_LAUNCH_BOUNDS(NW * 32) NAME( \
    const uint8_t* __restrict__ pay, const uint16_t* __restrict__ al, const uint4* __restrict__ moe_meta, \
    const int* __restrict__ n_segs, const int4* __restrict__ seg_info, const int* __restrict__ seg_entries, \
    const int4* __restrict__ x, const uint32_t* __restrict__ exp_lut_i8, float* __restrict__ out \
) { \
    moe_grouped<NT, NW, NSUB, X_BY_ENTRY>(pay, al, moe_meta, n_segs, seg_info, seg_entries, x, exp_lut_i8, out); \
}
#ifdef N2_BLACKWELL
N2_MOE_GROUPED(n2_moe_gu_short, 4, 8, 4, false)
N2_MOE_GROUPED(n2_moe_dn_short, 4, 8, 2, true)
#endif
N2_MOE_GROUPED(n2_moe_gu_large, N2_MOE_NT, 8, 4, false)
N2_MOE_GROUPED(n2_moe_dn_large, N2_MOE_NT, 8, 2, true)
N2_MOE_GROUPED(n2_moe_gu_grouped, N2_MOE_MID, 8, 4, false)
N2_MOE_GROUPED(n2_moe_dn_grouped, N2_MOE_MID, 8, 2, true)
N2_MOE_GROUPED(n2_moe_gu_small, n2_launch::SmallMoE, 8, 4, false)
N2_MOE_GROUPED(n2_moe_dn_small, n2_launch::SmallMoE, 8, 2, true)
#undef N2_MOE_OCCUPANCY

// ============================================================================
// Batched chunk attention, stage 1 (Q8 / Q4 KV): up to 16 consecutive positions x 3 query heads per block
//     n2_gqa_chunk_stage1 re-reads every key and value for each query token and spends ~20 SM cycles per dot
//     product on shuffles. Here the block shares each key across all its active query heads.
//     A warp then decodes each value once for its group of query heads.
//     Each query has its own 64-key tiles. A group covers their union, including any shift of a sliding
//     window or change in global split length. Softmax sums and value FMAs stay in per-token order.
//     Grid: (8 KV heads, 16 splits, position groups). Four warps for prompt groups, three for small batches.
// ============================================================================
// 4 packed nibbles (low 16 bits) -> int8x4, value = nibble - 8.
__device__ __forceinline__ int32_t q4_to_i8x4(uint32_t p) {
#ifdef __HIP__
    return gqa_unpack_word<0x05010400u>(p);
#else
    const uint32_t n = (p & 0xFu) | ((p & 0xF0u) << 4) | ((p & 0xF00u) << 8) | ((p & 0xF000u) << 12);
    return (int32_t)((n | 0x80808080u) - 0x08080808u) ^ 0x80808080u;     // bytewise n - 8
#endif
}

// Reuse the score space for K until every dot has read it. Pad for fixed-column LDS reads.
// Short batches on Pascal keep scoring one key per thread.
template <int H, int KEYS>
union GqaTile {
    // A Polaris wave handles four consecutive queries. Their 64-key windows
    // fit in 17 aligned groups of four, even as the oldest key advances.
    enum : int { wave_window = POLARIS && H == 48 && KEYS == 80, score_keys = wave_window ? 68 : KEYS };
    float4 p[H][score_keys / 4 + (KEYS == 64 ? 2 : 0)];
    static constexpr bool tiled = POLARIS || H == 48;
    static constexpr int heads_per_warp = H == 48 ? H / (n2_launch::GqaPromptThreads / 32) : H / 3;
    int4 k[tiled ? KEYS : 1][9];
};

// Each group of 32 lanes scores its own heads. For a Polaris prompt window,
// 16 adjacent lanes share the same 64 keys across all three heads of one query.
template <int H, int KEYS>
__device__ __forceinline__ void gqa_prompt_scores(GqaTile<H, KEYS>& tile, const int4 q[][8], const float* qs, const float* ks, bool q4, int p0) {
    constexpr bool window = GqaTile<H, KEYS>::wave_window;
    constexpr int NK = window ? 4 : KEYS / 16;
    constexpr int NQ = GqaTile<H, KEYS>::heads_per_warp / 2;
    static_assert(!window || NQ == 3);
    const int group = threadIdx.x >> 4;
    const int h0 = window ? group * 3 : (threadIdx.x >> 5) * (2 * NQ) + (group & 1);
    const int k0 = (threadIdx.x & 15) + (window && p0 >= 1024 ? group : 0);
#ifdef __HIP__
    float dot[NQ][NK] = {}, partial[NQ][NK][2] = {};
#else
    int dot[NQ][NK] = {};
#endif
    #pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        int4 v[NK], u[NQ];
        #pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = tile.k[k0 + k * 16][r];
        #pragma unroll
        for (int i = 0; i < NQ; ++i) u[i] = q[h0 + i * (window ? 1 : 2)][r];
#ifdef __HIP__
        gqa_dot16(u, v, dot);
        if (q4 && (r & 1)) {
            // Finish one 32-byte group. Even and odd groups are added separately as in decode.
            #pragma unroll
            for (int k = 0; k < NK; ++k) {
                const float scale = sc8_decode((__float_as_uint(ks[k0 + k * 16]) >> ((r >> 1) * 8)) & 255u);
                #pragma unroll
                for (int i = 0; i < NQ; ++i) {
                    const float x = __fmul_rn(dot[i][k], scale);
                    if (r & 2) partial[i][k][1] += x;
                    else partial[i][k][0] += x;
                    dot[i][k] = 0.0f;
                }
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            #pragma unroll
            for (int i = 0; i < NQ; ++i) {
                int d = dot[i][k];
                d = __dp4a(u[i].x, v[k].x, d); d = __dp4a(u[i].y, v[k].y, d);
                d = __dp4a(u[i].z, v[k].z, d); d = __dp4a(u[i].w, v[k].w, d);
                dot[i][k] = d;
            }
        }
#endif
    }
    __syncthreads();      // K can now be overwritten by the scores
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        #pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const int h = h0 + i * (window ? 1 : 2), j = k0 + k * 16;
#ifdef __HIP__
            const float x = q4 ? partial[i][k][0] + partial[i][k][1] : dot[i][k];
            const float scale = q4 ? 0.08838834764831845f : ks[j];
            // Store each wave's rows relative to its first aligned group of four keys.
            const int wave_first = window && p0 >= 1024 ? group & ~3 : 0;
            reinterpret_cast<float*>(tile.p[h])[j - wave_first] = __fmul_rn(x, qs[h] * scale);
#else
            reinterpret_cast<float*>(tile.p[h])[j] = __fmul_rn(i2f_magic(dot[i][k]), qs[h] * ks[j]);
#endif
        }
    }
    __syncwarp();
}

#if !defined(__HIP__) && !defined(N2_BLACKWELL) && __CUDA_ARCH__ == 610
// Pascal sliding Q8. Each half warp scores six heads from two consecutive
// positions. They have the same 64 keys until the window starts moving.
// Thereafter only the oldest key changes, replaced by the next one at +64.
// Keep the original score slots so that softmax and V retain their order.
__device__ __forceinline__ void gqa_window_scores_61(
        GqaTile<48, 80>& tile, const int4 q[][8], const float* qs, const float* ks, int p0) {
    static_assert(GqaTile<48, 80>::heads_per_warp == 12);
    const int pair = threadIdx.x >> 4, col = threadIdx.x & 15;
    const int h0 = pair * 6;
    const int first = col + (p0 >= 1024 ? pair * 2 : 0);
    const int alternate = first + (p0 >= 1024 && col == 0 ? 64 : 0);
    int dot[6][4] = {};
    #pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        int4 v[4], u[6];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = tile.k[first + k * 16][r];
        const int4 last = tile.k[alternate][r];
        #pragma unroll
        for (int i = 0; i < 6; ++i) u[i] = q[h0 + i][r];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int4 key = k == 0 && i >= 3 ? last : v[k];
                int d = dot[i][k];
                d = __dp4a(u[i].x, key.x, d); d = __dp4a(u[i].y, key.y, d);
                d = __dp4a(u[i].z, key.z, d); d = __dp4a(u[i].w, key.w, d);
                dot[i][k] = d;
            }
        }
    }
    __syncthreads();   // The K buffer is reused for scores.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int h = h0 + i;
            const int j = k == 0 && i >= 3 ? alternate : first + k * 16;
            reinterpret_cast<float*>(tile.p[h])[j] = __fmul_rn(i2f_magic(dot[i][k]), qs[h] * ks[j]);
        }
    }
    __syncwarp();
}
#endif

#ifdef N2_BLACKWELL
// The 128 signed byte products fit in an int. Only that dot moves to tensor cores.
// Keep the same scale multiplication, softmax and value accumulation as the DP4A path.
template <int H, int KEYS>
__device__ __forceinline__ void gqa_prompt_scores_q8(GqaTile<H, KEYS>& tile, const int4 q[][8], const float* qs, const float* ks) {
    static_assert(GqaTile<H, KEYS>::heads_per_warp == 12);
    static_assert(H == 48 && (KEYS == 64 || KEYS == 80));
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane >> 2, col = lane & 3;
    constexpr int NK = KEYS / 8;
    // A warp scores its own 12 heads against all keys. Repeat heads 8..11 in
    // the four unused rows of the 16x8 fragment and skip those rows on store.
    const int first = 12 * w;
    int dot[NK][4] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int* a = reinterpret_cast<const int*>(q[first + row]) + 8 * i + col;
        const int* b = reinterpret_cast<const int*>(q[first + 8 + (row & 3)]) + 8 * i + col;
        #pragma unroll
        for (int t = 0; t < NK; ++t) {
            const int* k = reinterpret_cast<const int*>(tile.k[t * 8 + row]) + 8 * i + col;
            int* d = dot[t];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a[0]), "r"(b[0]), "r"(a[4]), "r"(b[4]), "r"(k[0]), "r"(k[4]));
        }
    }
    __syncthreads();      // All four warps have finished reading K from the union.
    #pragma unroll
    for (int t = 0; t < NK; ++t) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            if (d < 2 || row < 4) {
                const int h = first + row + (d / 2) * 8, j = t * 8 + col * 2 + d % 2;
                reinterpret_cast<float*>(tile.p[h])[j] = __fmul_rn(i2f_magic(dot[t][d]), qs[h] * ks[j]);
            }
        }
    }
    __syncwarp();         // The same warp computes softmax on these 12 rows.
}
#endif

// W adjacent lanes per query. Do the high XOR stages locally, then the low ones with shuffles.
// This keeps the two sums in the same order as gqa_softmax while handling several heads at once.
template <int W, bool MASK, bool WINDOW, bool PACKED = true>
__device__ __forceinline__ float gqa_group_softmax(float* p, int lane, int n, float& m, float& l,
                                                  const float* rel, int head, int dist, const float* rel_proj_T = nullptr) {
    constexpr int HALF = 32 / W;
    float v[2][HALF], mx = -1e30f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < HALF; ++j) {
            const int i = h * 32 + j * W + lane;
            float x = (!MASK || i < n) ? p[i] : -1e30f;
            if (MASK ? i < n && (uint32_t)(dist - i) < 1024 : WINDOW) {
                if constexpr (POLARIS && PACKED && WINDOW && !MASK) x += rel[h * HALF + j];
                else if constexpr (PACKED) x += __ldg(rel + head * 1024 + (dist - i));
                else x += rel_dot16(reinterpret_cast<const float4*>(rel) + (size_t)head * 4,
                                    reinterpret_cast<const float4*>(rel_proj_T), dist - i);
            }
            v[h][j] = x;
            mx = fmaxf(mx, x);
        }
    }
    #pragma unroll
    for (int k = W / 2; k; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, k));
    const float tile_max = fmaxf(m, mx);
    const float rescale = l > 0.0f ? expf(m - tile_max) : 0.0f;
    float sum[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < HALF; ++j) {
            const int i = h * 32 + j * W + lane;
            const float e = (!MASK || i < n) ? expf(v[h][j] - tile_max) : 0.0f;
            p[i] = v[h][j] = e;
        }
        #pragma unroll
        for (int k = HALF / 2; k; k >>= 1)
            #pragma unroll
            for (int j = 0; j < k; ++j) v[h][j] += v[h][j + k];
        float s = v[h][0];
        #pragma unroll
        for (int k = W / 2; k; k >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, k);
        sum[h] = s;
    }
    m = tile_max;
    l = __fmaf_rn(l, rescale, sum[0] + sum[1]);
    return rescale;
}

// Aligned groups never cross the start of the sliding window or a change in global split length.
template <bool MASK, int KEYS>
__device__ __forceinline__ void gqa_prompt_probs(GqaTile<48, KEYS>& tile, float* sm, float* sl, float* rs,
                                                 const float* rel_bias, int p0, int pos_base, int q_end, int t0, int split_end) {
    constexpr int W = POLARIS ? 16 : 8;    // three softmax rounds per group of 32 lanes
    constexpr int NH = GqaTile<48, KEYS>::heads_per_warp;
    const int lane = threadIdx.x & (W - 1), wid = threadIdx.x >> 5;
    constexpr bool window = GqaTile<48, KEYS>::wave_window;
#ifdef __HIP__
    constexpr int steps = window && !MASK ? 3 : 1;
    #pragma unroll steps
#else
    #pragma unroll 1
#endif
    for (int i = 0; i < NH; i += 32 / W) {
        const int qh = window ? (threadIdx.x / 16) * 3 + i / 2 : wid * NH + i + (threadIdx.x & 31) / W;
        const int g = qh / 3;
        const int pos = p0 + g, shift = KEYS == 80 && p0 >= 1024 ? g : 0;
        const int n = pos >= pos_base && pos < q_end ? min(64, min(pos + 1 - shift, split_end) - t0) : 0;
        const int h = (pos - pos_base) * 24 + blockIdx.x * 3 + qh % 3;
        float* pr = reinterpret_cast<float*>(tile.p[qh]);
        float m = KEYS == 80 ? -1e30f : sm[qh], l = KEYS == 80 ? 0.0f : sl[qh];
        const int offset = POLARIS ? shift & 3 : shift;
        const float rescale = gqa_group_softmax<W, MASK, KEYS == 80>(pr + offset, lane, n, m, l,
            (window && !MASK) ? rel_bias + 4 * (i / 2) : rel_bias, h, pos - t0 - shift);
        #pragma unroll
        for (int j = lane; j < GqaTile<48, KEYS>::score_keys - 64; j += W) pr[j < offset ? j : j + 64] = 0.0f;
        if (lane == 0) { sm[qh] = m; sl[qh] = l; rs[qh] = rescale; }
    }
}

#ifdef __HIP__
// A 16-lane row scores 16 keys across twelve heads. The low eight
// heads repeat twice per row, the remaining four once per quad. All
// 128 signed byte products sum exactly in FP32. Two conversions and
// one ordinary MAC separate x's write from its first DPP read.
template <int Z>
__device__ __forceinline__ void gqa_score12(float (&d)[12], int k, int a, int b) {
    float x, y, w;
    asm(
        "v_cvt_f32_i32_sdwa %12, sext(%15) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_%18\n\t"
        "v_cvt_f32_i32_sdwa %13, sext(%16) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_%18\n\t"
        "v_cvt_f32_i32_sdwa %14, sext(%17) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_%18\n\t"
        "v_mac_f32 %0, %12, %14\n\t"
        "v_mac_f32_dpp %1, %12, %14 row_ror:1\n\t"
        "v_mac_f32_dpp %2, %12, %14 row_ror:2\n\t"
        "v_mac_f32_dpp %3, %12, %14 row_ror:3\n\t"
        "v_mac_f32_dpp %4, %12, %14 row_ror:4\n\t"
        "v_mac_f32_dpp %5, %12, %14 row_ror:5\n\t"
        "v_mac_f32_dpp %6, %12, %14 row_ror:6\n\t"
        "v_mac_f32_dpp %7, %12, %14 row_ror:7\n\t"
        "v_mac_f32_dpp %8, %13, %14 quad_perm:[0,0,0,0]\n\t"
        "v_mac_f32_dpp %9, %13, %14 quad_perm:[1,1,1,1]\n\t"
        "v_mac_f32_dpp %10, %13, %14 quad_perm:[2,2,2,2]\n\t"
        "v_mac_f32_dpp %11, %13, %14 quad_perm:[3,3,3,3]\n\t"
        : "+v"(d[0]), "+v"(d[1]), "+v"(d[2]), "+v"(d[3]),
          "+v"(d[4]), "+v"(d[5]), "+v"(d[6]), "+v"(d[7]),
          "+v"(d[8]), "+v"(d[9]), "+v"(d[10]), "+v"(d[11]),
          "=&v"(x), "=&v"(y), "=&v"(w)
        : "v"(a), "v"(b), "v"(k), "n"(Z));
}

template <int H, int KEYS>
__device__ __forceinline__ void gqa_quad_scores(GqaTile<H, KEYS>& tile, const int4 q[][9], const float* qs, const float* ks) {
    const int lane = threadIdx.x & 63, h0 = threadIdx.x / 64 * 12;
    using Words = int __attribute__((ext_vector_type(4)));
    float sums[12] = {};
    #pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const Words v = __builtin_bit_cast(Words, tile.k[lane][r]);
        const Words a = __builtin_bit_cast(Words, q[h0 + (lane & 7)][r]);
        const Words b = __builtin_bit_cast(Words, q[h0 + 8 + (lane & 3)][r]);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int w = v[m], qa = a[m], qb = b[m];
            gqa_score12<0>(sums, w, qa, qb);
            gqa_score12<1>(sums, w, qa, qb);
            gqa_score12<2>(sums, w, qa, qb);
            gqa_score12<3>(sums, w, qa, qb);
        }
    }
    __syncthreads();     // every wave has consumed K, so scores may overwrite it
    // Form rotated LDS indices here to keep both blocks resident on gfx803.
    int base = h0, col = lane;
    asm volatile("" : "+v"(base), "+v"(col));
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = base + (i < 8 ? (col - i) & 7 : i);
        reinterpret_cast<float*>(tile.p[h])[lane] = __fmul_rn(sums[i], qs[h] * ks[lane]);
    }
    __syncwarp();
}

// A four-lane team shares the V vectors for four consecutive keys. Group
// four multiplies so each DPP source has at least two intervening VALUs
// before the first broadcast, even when the compiler schedules them back to back.
__device__ __forceinline__ float4 gqa_value4(int word, float sc) {
    float4 v;
    asm("v_mul_f32 %0, %4, %8\n\t"
        "v_mul_f32 %1, %5, %8\n\t"
        "v_mul_f32 %2, %6, %8\n\t"
        "v_mul_f32 %3, %7, %8"
        : "=&v"(v.x), "=&v"(v.y), "=&v"(v.z), "=&v"(v.w)
        : "v"(i8_byte_to_f32(word, 0)), "v"(i8_byte_to_f32(word, 1)),
          "v"(i8_byte_to_f32(word, 2)), "v"(i8_byte_to_f32(word, 3)), "v"(sc));
    return v;
}

// Same FP32 multiply and add as native_mac. Each accumulator visits keys 0..3 in order.
template <int J>
__device__ __forceinline__ void gqa_mac4(float4& a, float4 v, float p) {
    asm("v_mac_f32_dpp %0, %4, %8 quad_perm:[%9,%9,%9,%9]\n\t"
        "v_mac_f32_dpp %1, %5, %8 quad_perm:[%9,%9,%9,%9]\n\t"
        "v_mac_f32_dpp %2, %6, %8 quad_perm:[%9,%9,%9,%9]\n\t"
        "v_mac_f32_dpp %3, %7, %8 quad_perm:[%9,%9,%9,%9]"
        : "+&v"(a.x), "+&v"(a.y), "+&v"(a.z), "+&v"(a.w)
        : "v"(v.x), "v"(v.y), "v"(v.z), "v"(v.w), "v"(p), "n"(J));
}
#endif

// N2_GQ: positions per group. The launch covers positions max(pos_base, p_first) .. q_end - 1, group z starting at p_first + z * N2_GQ.
// Prompt groups start on a multiple of 16. Small batches start at pos_base and may straddle the next multiple.
template <int N2_GQ, int N2_GKEYS, bool quad>
__device__ __forceinline__ void gqa_batch_stage1(
    const float* __restrict__ q_ready,      // packed queries for prompt groups, otherwise [T, 24, 128]
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc,
    const void* __restrict__ k_stage, const void* __restrict__ v_stage,
    const float* __restrict__ k_stage_sc, const float* __restrict__ v_stage_sc,
    const float* __restrict__ rel,          // prompt groups: the bias itself [T, 24, 1024], otherwise the state it is computed from [T, 24, 16]
    const float* __restrict__ rel_proj_T,   // [1024, 16]
    float* __restrict__ part_out,           // [T, 24, 16, 128]
    float* __restrict__ part_m,             // [T, 24, 16]
    float* __restrict__ part_l,             // [T, 24, 16]
    int pos_base, int win, int kv_cap, bool q4, int p_first, int q_end,
    const void* __restrict__ k_tail, const void* __restrict__ v_tail,       // rows from vram_rows on (indexed by position)
    const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows,
    const int* __restrict__ d_pos_ptr
) {
    if (d_pos_ptr) {
        const int len = q_end - pos_base;
        pos_base = *d_pos_ptr;
        p_first = pos_base;
        q_end = pos_base + len;
    }
    constexpr int N2_GQH = N2_GQ * 3;                        // query heads per block
    using Tile = GqaTile<N2_GQH, N2_GKEYS>;
    constexpr int NH = Tile::heads_per_warp;
    // Aligned prompt groups need just 64 keys for global attention. Windows can shift by up to 15 rows.
    const int window = N2_GQ < 16 ? win : (N2_GKEYS == 80 ? 1024 : 0);
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float inv_sqrt_d = 0.08838834764831845f;

    const int p0 = p_first + (int)blockIdx.z * N2_GQ;                  // position of query slot 0
    const int t_end = min(q_end, p0 + N2_GQ);                          // keys past the last query are never used
    const int first0 = window > 0 ? max(0, p0 + 1 - window) : 0;
    const int split = window > 0 ? 64 : max(64, (p0 >> 4) + 1);
    const int beg0 = first0 + sp * split;
#if defined(__HIP__) || defined(N2_BLACKWELL) || __CUDA_ARCH__ == 610
    // A whole prompt group can miss this split. With zero denominators the
    // reducer skips the 128 output floats per head, so only write the metadata.
    if constexpr (N2_GQ == 16) {
        if ((!q4 || Tile::wave_window) && beg0 >= t_end) {
            const int pos = p0 + tid / 3;
            if (tid < N2_GQH && pos >= pos_base && pos < q_end) {
                const size_t h = ((size_t)(pos - pos_base) * 24 + kh * 3 + tid % 3) * 16 + sp;
                part_m[h] = -1e30f;
                part_l[h] = 0.0f;
            }
            return;
        }
    }
#endif
    // From position 1024 on, global splits grow by one at each multiple of 16. Split sp then starts sp keys later.
    const int boundary = max(1024, (p0 | 15) + 1);
    #define N2_GPOS(g) (p0 + (g))
    #define N2_GEXTRA(g) (N2_GQ < 16 && !window && N2_GPOS(g) >= boundary)
    #define N2_GSHIFT(g) (window > 0 ? max(0, N2_GPOS(g) + 1 - window) - first0 : (N2_GEXTRA(g) ? sp : 0))
    #define N2_GVALID(g) (N2_GPOS(g) >= pos_base && N2_GPOS(g) < q_end)

    // Pad Q for the eight different row addresses in a Polaris DPP rotation.
    __shared__ int4 s_q[N2_GQH][quad ? 9 : 8];
    __shared__ float s_qsc[N2_GQH];
    __shared__ Tile tile;
    auto& s_p = tile.p;
    __shared__ float s_ks[Tile::tiled ? N2_GKEYS : 1];
    __shared__ float s_m[N2_GQH], s_l[N2_GQH], s_rs[N2_GQH];
    __shared__ float s_vsc[4][N2_GKEYS];
    __shared__ const uint8_t* s_vrow[N2_GKEYS];

    // Read V once and share Q4 unpacking across the eight groups of 32 lanes.
    constexpr bool share_v = POLARIS && N2_GQ == 16;
    struct alignas(16) Values { int32_t word[4]; };
    __shared__ Values s_v[share_v ? N2_GKEYS / 4 : 1][32];

    if constexpr (N2_GQ == 16) {
        const float* pack = q_ready + (long long)(p0 - pos_base) * N2_Q_PACK;
        #pragma unroll
        for (int i = tid; i < N2_GQH * 8; i += n2_launch::GqaPromptThreads) {
            const int qh = i / 8;
            s_q[qh][i % 8] = N2_GVALID(qh / 3) ? __ldg(reinterpret_cast<const int4*>(pack + (qh / 3) * N2_Q_PACK) + (kh * 3 + qh % 3) * 8 + i % 8)
                                              : make_int4(0, 0, 0, 0);
        }
        if (tid < N2_GQH) {
            s_qsc[tid] = N2_GVALID(tid / 3) ? __ldg(pack + (tid / 3) * N2_Q_PACK + 24 * 32 + kh * 3 + tid % 3) : 0.0f;
            if constexpr (!Tile::wave_window) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
        }
    } else {
        #pragma unroll 1
        for (int qh = wid; qh < N2_GQH; qh += 3) {
            const int g = qh / 3;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (N2_GVALID(g))
                v = __ldg(reinterpret_cast<const float4*>(q_ready + ((size_t)(N2_GPOS(g) - pos_base) * 24 + kh * 3 + qh % 3) * 128) + lane);
            gqa_quantize_q(v, lane, s_q[qh], &s_qsc[qh]);
            if (lane == 0) {
                s_m[qh] = -1e30f; s_l[qh] = 0.0f;
            }
        }
    }
    // Each lane keeps NH groups of four output channels. Polaris prompt
    // groups assign two groups per head, all other paths one.
    float4 acc[NH];
    #pragma unroll
    for (int i = 0; i < NH; ++i) acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Windows publish Q together with K before scoring.
    if constexpr (!Tile::wave_window) __syncthreads();

    // The last query has the latest start and the longest split, which can need one more tile.
    const int last = t_end - 1 - p0;
    const int longest = split + N2_GEXTRA(last);
    const int t_stop = min(t_end, beg0 + longest);
    // Share each V vector across all twelve heads in a Polaris wave.
    static_assert(!quad || (POLARIS && NH == 6 && N2_GKEYS == 64));
    const int vh = tid / 64 * 12 + (tid & 3) * 3;
#ifdef __HIP__
    // Fetch the next tile while the current one is scored. Eight lanes
    // cover one 128-byte row, interleaving four rows for packed LDS writes.
    struct Next { int4 k, v; float ks, vs; } next[2];
    const int col = tid / 4 & 7, row0 = (tid / 32) * 4 + (tid & 3);
    auto fetch = [&](int first) __attribute__((always_inline)) {
        // Most global tiles lie entirely in the resident cache.
        if (min(t_stop, min(pos_base, vram_rows)) - first >= 64) {
            // A descriptor starts at head kh. End it after that same head
            // of the last row, including when row 63 ends the allocation.
            constexpr int heads = 63 * 8 + 1;
            const size_t row = (size_t)first * 8 + kh;
            auto data = [&](const void* p) {
                return __builtin_amdgcn_make_buffer_rsrc((void*)((const int4*)p + row * 8), 0, heads * 128, 0x00027000);
            };
            auto scales = [&](const float* p) {
                return __builtin_amdgcn_make_buffer_rsrc((void*)(p + row), 0, heads * 4, 0x00027000);
            };
            const unsigned off = row0 * 1024 + col * 16;
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                next[z].k = __builtin_bit_cast(int4, __builtin_amdgcn_raw_buffer_load_b128(data(k_cache), off, z * 32768, 0));
                next[z].v = __builtin_bit_cast(int4, __builtin_amdgcn_raw_buffer_load_b128(data(v_cache), off, z * 32768, 0));
                next[z].ks = __int_as_float(__builtin_amdgcn_raw_buffer_load_b32(scales(k_cache_sc), row0 * 32, z * 1024, 0));
                next[z].vs = __int_as_float(__builtin_amdgcn_raw_buffer_load_b32(scales(v_cache_sc), row0 * 32, z * 1024, 0));
            }
            return;
        }
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int t = first + row0 + z * 32;
            next[z] = {};     // pad short tiles before the last group of four MACs
            if (t >= t_stop) continue;
            const bool stage = t >= pos_base, tail = t >= vram_rows;
            const size_t row = (size_t)(stage ? t - pos_base : t) * 8 + kh;
            const void* kc = stage ? k_stage : tail ? k_tail : k_cache;
            const void* vc = stage ? v_stage : tail ? v_tail : v_cache;
            next[z].k = __ldg(reinterpret_cast<const int4*>(kc) + row * 8 + col);
            next[z].v = __ldg(reinterpret_cast<const int4*>(vc) + row * 8 + col);
            next[z].ks = __ldg((stage ? k_stage_sc : tail ? k_tail_sc : k_cache_sc) + row);
            next[z].vs = __ldg((stage ? v_stage_sc : tail ? v_tail_sc : v_cache_sc) + row);
        }
    };
    if constexpr (quad) fetch(beg0);
#endif

    #pragma unroll 1
    for (int t0 = beg0; t0 < t_stop; t0 += 64) {
        const int n_keys = min(t_end - t0, N2_GSHIFT(last) + min(64, beg0 + longest - t0));
        // 1. Pascal global Q4 uses both halves of the block on the same 64 keys, alternating query heads.
        // Only the first thread for a key saves its V address and scales.
        const bool paired = !POLARIS && N2_GKEYS == 64 && q4;
        const int key = paired ? tid & 63 : tid;
#ifdef __HIP__
        if constexpr (quad) {
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int r = row0 + z * 32;
                const Next& a = next[z];
                tile.k[r][col] = a.k;
                s_v[r / 4][col * 4 + (r & 3)] = {{a.v.x, a.v.y, a.v.z, a.v.w}};
                if (!col) { s_ks[r] = __fmul_rn(a.ks, inv_sqrt_d); s_vsc[0][r] = a.vs; }
            }
        } else
#endif
        if (key < n_keys) {
            const int t = t0 + key;
            const bool stg = t >= pos_base;
            const int slot = stg ? t - pos_base : window > 0 ? t & (kv_cap - 1) : t;
            const size_t row = (size_t)slot * 8 + kh;
            const bool tail = t >= vram_rows;
            const void* kc = stg ? k_stage : tail ? k_tail : k_cache;
            const float* kcs = stg ? k_stage_sc : tail ? k_tail_sc : k_cache_sc;
            const float* vcs = stg ? v_stage_sc : tail ? v_tail_sc : v_cache_sc;
            const void* vc = stg ? v_stage : tail ? v_tail : v_cache;
            if (key == tid) s_vrow[tid] = reinterpret_cast<const uint8_t*>(vc) + row * (q4 ? 64 : 128);
            int32_t k[32];
            float ks[4];
            if (q4) {
#ifdef __HIP__
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    tile.k[tid][i] = gqa_unpack_q4(__ldg(reinterpret_cast<const uint2*>(kc) + row * 8 + i));
#else
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 p = __ldg(reinterpret_cast<const uint4*>(kc) + row * 4 + i);
                    k[i*8+0] = q4_to_i8x4(p.x); k[i*8+1] = q4_to_i8x4(p.x >> 16);
                    k[i*8+2] = q4_to_i8x4(p.y); k[i*8+3] = q4_to_i8x4(p.y >> 16);
                    k[i*8+4] = q4_to_i8x4(p.z); k[i*8+5] = q4_to_i8x4(p.z >> 16);
                    k[i*8+6] = q4_to_i8x4(p.w); k[i*8+7] = q4_to_i8x4(p.w >> 16);
                }
#endif
                const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(kcs) + row);
                const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vcs) + row);
                if constexpr (POLARIS) s_ks[tid] = __uint_as_float(s4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ks[i] = sc8_decode((s4 >> (8 * i)) & 255u);
                    if (key == tid) s_vsc[i][tid] = sc8_decode((v4 >> (8 * i)) & 255u);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 p = __ldg(reinterpret_cast<const int4*>(kc) + row * 8 + i);
                    if constexpr (Tile::tiled) tile.k[tid][i] = p;
                    else { k[i*4+0] = p.x; k[i*4+1] = p.y; k[i*4+2] = p.z; k[i*4+3] = p.w; }
                }
                ks[0] = __ldg(kcs + row) * inv_sqrt_d;
                if constexpr (Tile::tiled) s_ks[tid] = ks[0];
                s_vsc[0][tid] = __ldg(vcs + row);
            }
            // Keep the mode test outside the loop over heads.
            auto score_keys = [&](bool is_q4) {
                const int first = max(0, pos_base - p0) * 3 + (paired ? tid >> 6 : 0);
                #pragma unroll 1
                for (int qh = first; qh < (t_end - p0) * 3; qh += paired ? 2 : 1) {
                    int ia[4];
                    #pragma unroll
                    for (int gr = 0; gr < 4; ++gr) {
                        const int4 q0 = s_q[qh][gr * 2], q1 = s_q[qh][gr * 2 + 1];
                        int a = __dp4a(k[gr*8+0], q0.x, 0); a = __dp4a(k[gr*8+1], q0.y, a);
                        a = __dp4a(k[gr*8+2], q0.z, a); a = __dp4a(k[gr*8+3], q0.w, a);
                        a = __dp4a(k[gr*8+4], q1.x, a); a = __dp4a(k[gr*8+5], q1.y, a);
                        a = __dp4a(k[gr*8+6], q1.z, a); a = __dp4a(k[gr*8+7], q1.w, a);
                        ia[gr] = a;
                    }
                    float score;
                    if (is_q4) {
                        const float g0 = __fmul_rn((float)ia[0], ks[0]), g1 = __fmul_rn((float)ia[1], ks[1]);
                        const float g2 = __fmul_rn((float)ia[2], ks[2]), g3 = __fmul_rn((float)ia[3], ks[3]);
                        score = __fmul_rn((g0 + g2) + (g1 + g3), s_qsc[qh] * inv_sqrt_d);
                    } else {
                        score = __fmul_rn(i2f_magic(ia[0] + ia[1] + ia[2] + ia[3]), s_qsc[qh] * ks[0]);
                    }
                    reinterpret_cast<float*>(s_p[qh])[key] = score;
                }
            };
            if constexpr (!POLARIS) {
                if (q4) score_keys(true);
                else if constexpr (N2_GQ < 16) score_keys(false);
            }
        } else if (tid < N2_GKEYS) {
            if constexpr (Tile::tiled) {
                if (POLARIS || !q4) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) tile.k[tid][i] = make_int4(0, 0, 0, 0);
                    s_ks[tid] = 0.0f;
                }
            }
            // Pad the final group of four values.
            s_vrow[tid] = reinterpret_cast<const uint8_t*>(v_stage);
            s_vsc[0][tid] = s_vsc[1][tid] = s_vsc[2][tid] = s_vsc[3][tid] = 0.0f;
        }
        __syncthreads();
        auto load_values = [&](int k, int32_t* words) {
            if (q4) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    words[j] = q4_to_i8x4(__ldg(reinterpret_cast<const uint16_t*>(s_vrow[k + j]) + lane));
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    words[j] = __ldg(reinterpret_cast<const int32_t*>(s_vrow[k + j]) + lane);
            }
        };
        // The barrier in gqa_prompt_scores makes V visible to the whole block.
        if constexpr (share_v && !quad) {
            #pragma unroll
            for (int i = wid; i < N2_GKEYS / 4; i += n2_launch::GqaPromptThreads / 32) {
                if (i * 4 >= n_keys) continue;
                // Staging Q4 in reverse keeps V addresses out of the score loop, fitting two blocks per CU.
                const int k4 = q4 ? (n_keys - 1) / 4 - i : i;
                Values v;
                load_values(k4 * 4, v.word);
                s_v[k4][lane] = v;
            }
        }
        // Each 16-lane group owns one query, three heads and four keys per lane.
        // Issue the bias loads before scoring. The moving window keeps the same
        // distance for all sixteen queries, while the initial prefix grows by one.
        const bool full_window = (p0 >= 1024 || p0 - beg0 >= 63) && p0 >= pos_base && t_end == p0 + N2_GQ;
        float bias[12];
        if (Tile::wave_window && full_window) {
            const int g = tid / 16;
            const int row = (p0 + g - pos_base) * 24 + kh * 3;
            const int dist = p0 - beg0 + (p0 < 1024 ? g : 0) - tid % 16;
            #pragma unroll
            for (int i = 0; i < 12; ++i) {
                const int col = dist - (i % 4) * 16;
                bias[i] = __ldg(rel + (row + i / 4) * 1024 + col);
            }
        }
        if constexpr (Tile::tiled) {
#ifdef N2_BLACKWELL
            if (!q4) gqa_prompt_scores_q8(tile, s_q, s_qsc, s_ks);
#else
#ifdef __HIP__
            if constexpr (quad) {
                if (t0 + 64 < t_stop) fetch(t0 + 64);
                gqa_quad_scores(tile, s_q, s_qsc, s_ks);
            } else
#endif
            if (POLARIS && q4) gqa_prompt_scores(tile, s_q, s_qsc, s_ks, true, p0);
            else if (!q4) {
#if !defined(__HIP__) && !defined(N2_BLACKWELL) && __CUDA_ARCH__ == 610
                if constexpr (N2_GQ == 16 && N2_GKEYS == 80)
                    gqa_window_scores_61(tile, s_q, s_qsc, s_ks, p0);
                else
#endif
                    gqa_prompt_scores(tile, s_q, s_qsc, s_ks, false, p0);
            }
#endif
        }
        // A warp without outputs must still help score keys in the next tile.
        // Keep the entire wave active when the last one to three query positions
        // need quad broadcasts. The masked softmax zeros every unused head.
        if ((share_v ? (wid & ~1) : wid) * NH < (t_end - p0) * 3) {
            // 2. Each warp computes softmax for its own accumulators, so a warp barrier suffices here.
            if constexpr (N2_GQ == 16) {
                // A full window always uses bias. Distant global tiles never do.
                const bool full = N2_GKEYS == 80 ? p0 >= 1024 : n_keys == 64 && p0 - t0 >= 1024 + 63;
                if (Tile::wave_window ? full_window : (full && p0 >= pos_base && t_end == p0 + N2_GQ))
                    gqa_prompt_probs<false>(tile, s_m, s_l, s_rs, Tile::wave_window ? bias : rel, p0, pos_base, q_end, t0, beg0 + split);
                else
                    gqa_prompt_probs<true>(tile, s_m, s_l, s_rs, rel, p0, pos_base, q_end, t0, beg0 + split);
            } else {
                // Pascal handles two or four heads per warp without materializing the relative bias.
                constexpr int W = POLARIS || BLACKWELL ? 32 : NH < 8 ? 16 : 8;
                static_assert(NH % (32 / W) == 0);
                const int qlane = lane & (W - 1);
                #pragma unroll 1
                for (int i = 0; i < NH; i += 32 / W) {
                    const int qh = wid * NH + i + lane / W;
                    const int g = qh / 3, shift = N2_GSHIFT(g);
                    const int end = min(N2_GPOS(g) + 1 - shift, beg0 + split + N2_GEXTRA(g));
                    const int n = N2_GVALID(g) ? min(64, end - t0) : 0;
                    float* pr = reinterpret_cast<float*>(s_p[qh]);
                    float m = s_m[qh], l = s_l[qh];
                    const int dist = N2_GPOS(g) - t0 - shift;
                    const int h = (N2_GPOS(g) - pos_base) * 24 + kh * 3 + qh % 3;
                    float rescale;
                    if constexpr (W == 32) {
                        rescale = gqa_softmax(pr + shift, lane, n, m, l, rel, rel_proj_T, h, dist);
                        if (lane < N2_GKEYS - 64) pr[lane < shift ? lane : lane + 64] = 0.0f;
                    } else {
                        rescale = gqa_group_softmax<W, true, false, false>(pr + shift, qlane, n, m, l, rel, h, dist, rel_proj_T);
                        #pragma unroll
                        for (int j = qlane; j < N2_GKEYS - 64; j += W) pr[j < shift ? j : j + 64] = 0.0f;
                    }
                    if (qlane == 0) {
                        s_l[qh] = l;
                        s_m[qh] = m;
                        s_rs[qh] = rescale;
                    }
                }
            }
            __syncwarp();
            // 3. Use shared V or fetch four values ahead, keeping the original key order.
            #pragma unroll
            for (int i = 0; i < NH; ++i) {
                const float rs = N2_GQ == 16 && N2_GKEYS == 80 ? 1.0f : s_rs[share_v ? vh + i / 2 : wid * NH + i];
                if (N2_GQ == 16 || rs != 1.0f) { acc[i].x *= rs; acc[i].y *= rs; acc[i].z *= rs; acc[i].w *= rs; }
            }
            // Keep V in absolute key order and start at this wave's first score group.
            const int first4 = Tile::wave_window && p0 >= 1024 ? tid / 64 : 0;
            const int end = Tile::wave_window ? min(n_keys, 4 * first4 + Tile::score_keys) : n_keys;
            int32_t words[4];
            if (!share_v) load_values(0, words);
            #pragma unroll 1
            for (int k4 = first4; k4 * 4 < end; ++k4) {
#ifdef __HIP__
                if constexpr (share_v) {
                    // Each lane supplies eight channels for one of four keys.
                    // The MACs broadcast those channels in the original key order.
                    const int d4 = (tid & 63) / 4, j = tid & 3, v = (d4 / 4) * 4 + j;
                    const float sc0 = s_vsc[q4 ? d4 / 8 : 0][4 * k4 + j];
                    const float sc1 = s_vsc[q4 ? d4 / 8 + 2 : 0][4 * k4 + j];
                    const float4 v0 = gqa_value4(quad ? s_v[k4][v].word[d4 & 3] : s_v[k4][d4].word[j], sc0);
                    const float4 v1 = gqa_value4(quad ? s_v[k4][v + 16].word[d4 & 3] : s_v[k4][d4 + 16].word[j], sc1);
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const float4 p = s_p[vh + i][k4 - first4];
                        float4& a = acc[2 * i];
                        float4& b = acc[2 * i + 1];
                        gqa_mac4<0>(a, v0, p.x); gqa_mac4<0>(b, v1, p.x);
                        gqa_mac4<1>(a, v0, p.y); gqa_mac4<1>(b, v1, p.y);
                        gqa_mac4<2>(a, v0, p.z); gqa_mac4<2>(b, v1, p.z);
                        gqa_mac4<3>(a, v0, p.w); gqa_mac4<3>(b, v1, p.w);
                    }
                    continue;
                }
#endif
                float vv[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t word = words[j];
                    const float sc = s_vsc[q4 ? lane >> 3 : 0][k4 * 4 + j];
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) vv[j][d] = __fmul_rn(i8_byte_to_f32(word, d), sc);
                }
                if ((k4 + 1) * 4 < end) load_values((k4 + 1) * 4, words);
                #pragma unroll
                for (int i = 0; i < NH; ++i) {
                    const float4 p = s_p[wid * NH + i][k4 - first4];
                    float4 a = acc[i];
                    a.x = native_mac(p.w, vv[3][0], native_mac(p.z, vv[2][0], native_mac(p.y, vv[1][0], native_mac(p.x, vv[0][0], a.x))));
                    a.y = native_mac(p.w, vv[3][1], native_mac(p.z, vv[2][1], native_mac(p.y, vv[1][1], native_mac(p.x, vv[0][1], a.y))));
                    a.z = native_mac(p.w, vv[3][2], native_mac(p.z, vv[2][2], native_mac(p.y, vv[1][2], native_mac(p.x, vv[0][2], a.z))));
                    a.w = native_mac(p.w, vv[3][3], native_mac(p.z, vv[2][3], native_mac(p.y, vv[1][3], native_mac(p.x, vv[0][3], a.w))));
                    acc[i] = a;
                }
            }
        }
        if constexpr (N2_GQ == 16 && N2_GKEYS == 80) break;     // one tile per window split
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < NH; ++i) {
        const int qh = share_v ? vh + i / 2 : wid * NH + i, g = qh / 3;
        const int d4 = share_v ? (tid & 63) / 4 + (i & 1) * 16 : lane;
        if (N2_GVALID(g)) {
            const size_t h = ((size_t)(N2_GPOS(g) - pos_base) * 24 + kh * 3 + qh % 3) * 16 + sp;
            reinterpret_cast<float4*>(part_out + h * 128)[d4] = acc[i];
            if (d4 == 0) { part_m[h] = s_m[qh]; part_l[h] = s_l[qh]; }
        }
    }
}
#define N2_GQA_BATCH(NAME, GQ, KEYS, Q4, ...) \
extern "C" __global__ void N2_LAUNCH_BOUNDS(__VA_ARGS__) NAME( \
    const float* __restrict__ q_ready, const void* __restrict__ k_cache, const void* __restrict__ v_cache, \
    const float* __restrict__ k_cache_sc, const float* __restrict__ v_cache_sc, const void* __restrict__ k_stage, const void* __restrict__ v_stage, \
    const float* __restrict__ k_stage_sc, const float* __restrict__ v_stage_sc, const float* __restrict__ rel, const float* __restrict__ rel_proj_T, \
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l, \
    int pos_base, int window, int kv_cap, int kv_mode, int p_first, int q_end, \
    const void* __restrict__ k_tail, const void* __restrict__ v_tail, \
    const float* __restrict__ k_tail_sc, const float* __restrict__ v_tail_sc, int vram_rows, \
    const int* __restrict__ d_pos_ptr \
) { \
    gqa_batch_stage1<GQ, KEYS, POLARIS && (KEYS == 64) && !(Q4)>( \
                              q_ready, k_cache, v_cache, k_cache_sc, v_cache_sc, k_stage, v_stage, k_stage_sc, v_stage_sc, \
                              rel, rel_proj_T, part_out, part_m, part_l, pos_base, window, kv_cap, Q4, p_first, q_end, \
                              k_tail, v_tail, k_tail_sc, v_tail_sc, vram_rows, d_pos_ptr); \
}
// The long global loop spills if Q8 and Q4 share a kernel. Windows only have one tile per split.
N2_GQA_BATCH(n2_gqa_batch_stage1,        16, 64, false,        n2_launch::GqaPromptThreads, 4)
N2_GQA_BATCH(n2_gqa_batch_stage1_q4,     16, 64, true,         n2_launch::GqaPromptThreads)
N2_GQA_BATCH(n2_gqa_batch_stage1_window, 16, 80, kv_mode == 2, n2_launch::GqaPromptThreads, 4)
// Limit g2 and g4 to 80 registers on Pascal.
N2_GQA_BATCH(n2_gqa_batch_stage1_g8,      8, 80, kv_mode == 2, 96)
N2_GQA_BATCH(n2_gqa_batch_stage1_g4,      4, 80, kv_mode == 2, 96, 8)
N2_GQA_BATCH(n2_gqa_batch_stage1_g2,      2, 80, kv_mode == 2, 96, 8)
#undef N2_GQA_BATCH
#undef N2_GPOS
#undef N2_GEXTRA
#undef N2_GSHIFT
#undef N2_GVALID

// Fused 48-pass speculative commit: collapses 48 x 5 = 240 separate commit launches into 2 launches!
struct SpecCommitDesc {
    const void* k_stage; const void* v_stage;
    const float* k_stage_sc; const float* v_stage_sc;
    void* k_cache; void* v_cache;
    float* k_cache_sc; float* v_cache_sc;
    const float* k_raw; const float* v_raw;
    const float* o_out; const float* moe_sum;
    float* k_sconv; float* v_sconv;
    float* o_sconv; float* mlp_sconv;
    int is_sliding, kv_cap, kv_mode, pad;
};

// Grid: (8 KV heads, n_accepted, 48 passes), Block: (128, 1, 1).
extern "C" __global__ void n2_spec_commit_kv_all48(
    const SpecCommitDesc* __restrict__ descs, int pos_base, int n_tok
) {
    const SpecCommitDesc d = descs[blockIdx.z];
    const int kh = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int pos = pos_base + tok;
    if (!d.is_sliding && pos >= d.kv_cap) return;
    const int slot = d.is_sliding ? (pos & (d.kv_cap - 1)) : pos;
    const size_t src = (size_t)tok * 8 + kh, dst = (size_t)slot * 8 + kh;
    if (d.kv_mode == 0) {
        reinterpret_cast<uint16_t*>(d.k_cache)[dst * 128 + tid] = reinterpret_cast<const uint16_t*>(d.k_stage)[src * 128 + tid];
        reinterpret_cast<uint16_t*>(d.v_cache)[dst * 128 + tid] = reinterpret_cast<const uint16_t*>(d.v_stage)[src * 128 + tid];
    } else if (d.kv_mode == 1) {
        reinterpret_cast<int8_t*>(d.k_cache)[dst * 128 + tid] = reinterpret_cast<const int8_t*>(d.k_stage)[src * 128 + tid];
        reinterpret_cast<int8_t*>(d.v_cache)[dst * 128 + tid] = reinterpret_cast<const int8_t*>(d.v_stage)[src * 128 + tid];
    } else {
        if (tid < 64) {
            reinterpret_cast<uint8_t*>(d.k_cache)[dst * 64 + tid] = reinterpret_cast<const uint8_t*>(d.k_stage)[src * 64 + tid];
            reinterpret_cast<uint8_t*>(d.v_cache)[dst * 64 + tid] = reinterpret_cast<const uint8_t*>(d.v_stage)[src * 64 + tid];
        }
    }
    if (d.kv_mode != 0 && tid == 0) { d.k_cache_sc[dst] = d.k_stage_sc[src]; d.v_cache_sc[dst] = d.v_stage_sc[src]; }
}

// Grid: (26, 48 passes, 1), Block: (256, 1, 1): 0..3 k_sconv, 4..7 v_sconv, 8..16 o_sconv, 17..25 mlp_sconv.
extern "C" __global__ void n2_spec_commit_sconv_all48(
    const SpecCommitDesc* __restrict__ descs, int n_tok
) {
    const SpecCommitDesc d = descs[blockIdx.y];
    const int blk = blockIdx.x, tid = threadIdx.x;
    const float* x; float* st; int ch, C;
    if (blk < 4)       { x = d.k_raw;   st = d.k_sconv;   ch = blk * 256 + tid;        C = 1024; }
    else if (blk < 8)  { x = d.v_raw;   st = d.v_sconv;   ch = (blk - 4) * 256 + tid;  C = 1024; }
    else if (blk < 17) { x = d.o_out;   st = d.o_sconv;   ch = (blk - 8) * 256 + tid;  C = 2304; }
    else               { x = d.moe_sum; st = d.mlp_sconv; ch = (blk - 17) * 256 + tid; C = 2304; }
    if (ch >= C) return;
    float v0 = sconv_hist(x, (size_t)C, st, ch, n_tok - 3);
    float v1 = sconv_hist(x, (size_t)C, st, ch, n_tok - 2);
    float v2 = sconv_hist(x, (size_t)C, st, ch, n_tok - 1);
    st[ch * 3 + 0] = v0; st[ch * 3 + 1] = v1; st[ch * 3 + 2] = v2;
}

// ============================================================================
// NEUTRINO-2-DRAFT: speculative drafting head (3 layers, NF4 g128, same tile layout as the target's dense weights)
//   Context tokens contribute only K/V, projected from per-layer fusions of four target hidden states ("taps":
//   after passes 17, 29, 41 and the final norm). Draft tokens run through the layers one at a time.
// ============================================================================
__device__ __forceinline__ float block_sum(float v, float* s_red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += s_red[w];
    __syncthreads();
    return t;
}
// cos/sin of pos * 1e6^(-i/64); the angle is reduced in double because fast-math sinf is poor for large arguments.
__device__ __forceinline__ void draft_rope(int pos, int i, float& c, float& s) {
    double a = (double)pos * exp(-0.21586735246819178 * i) * 0.15915494309189535;   // turns; ln(1e6) / 64
    const float r = (float)((a - floor(a)) * 6.283185307179586);
    c = cosf(r); s = sinf(r);
}
// RMS-normalize 128 values (one per thread), scale by w, optionally rotate by position.
__device__ __forceinline__ float draft_head_norm(float x, const float* __restrict__ w, int pos, float* s_red, float* s_v) {
    const int tid = threadIdx.x;
    x *= rsqrtf(block_sum(x * x, s_red) * (1.0f / 128.0f) + 1e-6f) * w[tid];
    s_v[tid] = x;
    __syncthreads();
    float c, s; draft_rope(pos, tid & 63, c, s);
    const float o = s_v[tid ^ 64];
    __syncthreads();
    return tid < 64 ? x * c - o * s : x * c + o * s;
}

// Fuse taps [4][tap_stride][2304] into [4][out_stride][2304] (rows: layer 0, 1, 2, input). Grid (4, T), Block 256.
extern "C" __global__ void n2d_fuse(const float* __restrict__ taps, int tap_stride, const float* __restrict__ tap_norm,
                                    const float* __restrict__ fuse_w, const float* __restrict__ out_norm,
                                    float* __restrict__ out, int out_stride) {
    __shared__ float s_red[8];
    const int row = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    float v[9];
    for (int b = 0; b < 9; ++b) v[b] = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const float* x = taps + ((size_t)j * tap_stride + tok) * 2304;
        float t[9], ss = 0.0f;
        for (int b = 0; b < 9; ++b) { t[b] = x[(b << 8) + tid]; ss += t[b] * t[b]; }
        const float inv = rsqrtf(block_sum(ss, s_red) * (1.0f / 2304.0f) + 1e-6f);
        for (int b = 0; b < 9; ++b) {
            const int c = (b << 8) + tid;
            v[b] += fuse_w[(row * 4 + j) * 2304 + c] * (t[b] * inv * tap_norm[j * 2304 + c]);
        }
    }
    float ss = 0.0f;
    for (int b = 0; b < 9; ++b) ss += v[b] * v[b];
    const float inv = rsqrtf(block_sum(ss, s_red) * (1.0f / 2304.0f) + 1e-6f);
    for (int b = 0; b < 9; ++b) {
        const int c = (b << 8) + tid;
        out[((size_t)row * out_stride + tok) * 2304 + c] = v[b] * inv * out_norm[row * 2304 + c];
    }
}

// Up to three NF4 matrices in one launch. Grid (total tiles / tiles per block, T), block of six or eight warps.
struct DraftMat { const uint4* pay; const uint16_t* sc; float* out; int tiles; int pad; };
#ifdef N2_BLACKWELL
// Each warp keeps the original FP32 partial for 384 columns (1,152 for down).
// Fetch each scale and all four NF4 packets together before applying the scale.
template <int R, int W, int G>
__device__ __forceinline__ void draft_matvec(DraftMat m, int tile, const float* x,
                                             float4 (*input)[1][32], float (*sums)[32]) {
    static_assert(W <= 8 && R <= n2_launch::DraftRows);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float lut = c_NF4[lane & 15];
    float part[R] = {};
    #pragma unroll 1
    for (int j = 0; j < G; ++j) {
        const int g = wid * G + j;
        float scale[R], dot[R][1];
        #pragma unroll
        for (int r = 0; r < R; ++r) scale[r] = h2f(__ldg(m.sc + ((tile + r) * W * G + g) * 32 + lane));
        input[wid][0][lane] = __ldg(reinterpret_cast<const float4*>(x) + g * 32 + lane);
        __syncwarp();
        nf4_dots<R, 1, 32, 0, true>(m.pay, tile, W * G, g, lane, lut, input[wid], 0, dot);
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < R; ++r) part[r] = __fmaf_rn(dot[r][0], scale[r], part[r]);
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) sums[r * W + wid][lane] = part[r];
    __syncthreads();
    if (wid) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = sums[r * W][lane];
        #pragma unroll
        for (int w = 1; w < W; ++w) sum += sums[r * W + w][lane];
        m.out[((size_t)blockIdx.y * m.tiles + tile + r) * 32 + lane] = sum;
    }
}
#endif
extern "C" __global__ void n2d_gemv(DraftMat a, DraftMat b, DraftMat c, const float* __restrict__ x, int cols) {
    constexpr int R = n2_launch::DraftRows;
    __shared__ float4 s_x[8][1][32];
    __shared__ float s_red[R * 8][32];
    const bool single = BLACKWELL && gridDim.x == (unsigned)(a.tiles + b.tiles + c.tiles);
    int tile = blockIdx.x * (single ? 1 : R);
    DraftMat m = a;
    if (tile >= a.tiles) { tile -= a.tiles; m = b; if (tile >= b.tiles) { tile -= b.tiles; m = c; } }
    x += (size_t)blockIdx.y * cols;
#ifdef N2_BLACKWELL
    if (cols == 9216)      draft_matvec<1, 8, 9>(m, tile, x, s_x, s_red);
    else if (cols == 3072) draft_matvec<1, 8, 3>(m, tile, x, s_x, s_red);
    else if (single)       draft_matvec<1, 6, 3>(m, tile, x, s_x, s_red);
    else                   draft_matvec<2, 6, 3>(m, tile, x, s_x, s_red);
#else
    float sum[R][1];
    if (cols == 2304)      dense_rows_split<R, 1, 2304, 6, false, 3, POLARIS>(m.pay, m.sc, tile, x, cols, s_x, s_red, sum);
    else if (cols == 3072) dense_rows_split<R, 1, 3072, 8, false>(m.pay, m.sc, tile, x, cols, s_x, s_red, sum);
    else                     dense_rows_split<R, 1, 9216, 8, false, 9>(m.pay, m.sc, tile, x, cols, s_x, s_red, sum);
    if (threadIdx.x < 32)
        #pragma unroll
        for (int r = 0; r < R; ++r)
            m.out[(size_t)blockIdx.y * m.tiles * 32 + (tile + r) * 32 + threadIdx.x] = sum[r][0];
#endif
}

// Context K/V of T committed tokens into the ring. Grid (8, T), Block 128.
extern "C" __global__ void n2d_ctx_store(const float* __restrict__ k_raw, const float* __restrict__ v_raw, const float* __restrict__ k_norm,
                                         uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring, int cap, int pos_base) {
    __shared__ float s_red[4], s_v[128];
    const int tid = threadIdx.x, pos = pos_base + blockIdx.y;
    const size_t src = ((size_t)blockIdx.y * 8 + blockIdx.x) * 128 + tid, dst = ((size_t)(pos & (cap - 1)) * 8 + blockIdx.x) * 128 + tid;
    k_ring[dst] = f2h(draft_head_norm(k_raw[src], k_norm, pos, s_red, s_v));
    v_ring[dst] = f2h(v_raw[src]);
}

// On recurrent steps o and x are the same vector. Each thread reads its own elements before overwriting them.
// x = e + bias + gate * (norm ? rmsnorm(o) * norm : o). Grid 1, Block 256.
extern "C" __global__ void n2d_compose(const float* __restrict__ e, const float* __restrict__ bias, const float* __restrict__ gate,
                                       const float* o, const float* __restrict__ norm, float* x) {
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    float inv = 1.0f;
    if (norm) {
        float ss = 0.0f;
        for (int c = tid; c < 2304; c += 256) ss += o[c] * o[c];
        inv = rsqrtf(block_sum(ss, s_red) * (1.0f / 2304.0f) + 1e-6f);
    }
    for (int c = tid; c < 2304; c += 256) x[c] = e[c] + bias[c] + gate[c] * (norm ? o[c] * inv * norm[c] : o[c]);
}

// x += add (if given), out = rmsnorm(x) * w. Grid 1, Block 256.
extern "C" __global__ void n2d_add_norm(float* __restrict__ x, const float* __restrict__ add, const float* __restrict__ w, float* __restrict__ out) {
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    float v[9], ss = 0.0f;
    for (int b = 0; b < 9; ++b) {
        const int c = (b << 8) + tid;
        v[b] = x[c]; if (add) { v[b] += add[c]; x[c] = v[b]; }
        ss += v[b] * v[b];
    }
    const float inv = rsqrtf(block_sum(ss, s_red) * (1.0f / 2304.0f) + 1e-6f);
    for (int b = 0; b < 9; ++b) { const int c = (b << 8) + tid; out[c] = v[b] * inv * w[c]; }
}

// Fused draft epilogue: x += add, then RMSNorm + r51 rotation for target LM head (eliminates redundant RMSNorm!). Grid 1, Block 256.
extern "C" __global__ void n2d_add_rmsnorm_r51(
    float* __restrict__ x, const float* __restrict__ add, const float* __restrict__ nw,
    const float* __restrict__ signs, const float* __restrict__ Q9,
    float* __restrict__ x_norm_out, float* __restrict__ x_rot_out
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float s_red[8];
    __shared__ float s_buf[9][256];
    __shared__ float s_Q[81];
    if (tid < 81) s_Q[tid] = Q9[tid];
    float x_vals[9], sum_sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int c = (b << 8) + tid;
        const float v = x[c] + add[c];
        x[c] = v;
        x_vals[b] = v;
        sum_sq = __fmaf_rn(v, v, sum_sq);
    }
    const float wsum = warp_sum(sum_sq);
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    const float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
    const float inv_rms = rsqrtf(__fmaf_rn(tot, 1.0f / 2304.0f, 1e-6f));
    float s_vals[9];
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int c = (b << 8) + tid;
        const float yn = x_vals[b] * inv_rms * __ldg(nw + c);
        x_norm_out[c] = yn;
        s_vals[b] = yn * __ldg(signs + c);
    }
    r51_rotate_2304<false>(s_vals, s_Q, s_buf, x_rot_out, 0, 0);
}

// Normalize + rotate the draft token's q (24 heads) and k (8), copy v (8). Grid 40, Block 128.
// Reads {k, anchor, pos} from step_args so DraftHead::step can be captured in a static CUDA Graph!
extern "C" __global__ void n2d_qkv_prep(const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                        const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                        float* __restrict__ q, float* __restrict__ own_k_base, float* __restrict__ own_v_base,
                                        const int* __restrict__ step_args) {
    __shared__ float s_red[4], s_v[128];
    const int h = blockIdx.x, tid = threadIdx.x;
    const int k = step_args[0], pos = step_args[2];
    float* own_k = own_k_base + (size_t)k * 1024;
    float* own_v = own_v_base + (size_t)k * 1024;
    if (h < 24)      q[h * 128 + tid] = draft_head_norm(q_raw[h * 128 + tid], q_norm, pos, s_red, s_v);
    else if (h < 32) own_k[(h - 24) * 128 + tid] = draft_head_norm(k_raw[(h - 24) * 128 + tid], k_norm, pos, s_red, s_v);
    else             own_v[(h - 32) * 128 + tid] = v_raw[(h - 32) * 128 + tid];
}

// Prefetch independent FP16 ring rows on Polaris and Blackwell. Keep the final
// partial run and all full-precision draft steps in their original order.
template <int STEP, typename F>
__device__ __forceinline__ void draft_visit(const uint16_t* ring, const float* own, int kh, int cap, int first, int n, int tot, F use) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    auto load = [&](int i) {
#ifdef __HIP__
        // Each ring row spans eight 256-byte KV heads. The head offset is uniform.
        auto data = __builtin_amdgcn_make_buffer_rsrc((void*)ring, 0, cap * 2048, 0x00027000);
        const unsigned at = ((first + i) & (cap - 1)) * 2048 + lane * 8;
        return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(data, at, kh * 256, 0));
#else
        return __ldg(reinterpret_cast<const uint2*>(ring + ((size_t)((first + i) & (cap - 1)) * 8 + kh) * 128) + lane);
#endif
    };
    auto unpack = [](uint2 p) { return make_float4(h2f(p.x), h2f(p.x >> 16), h2f(p.y), h2f(p.y >> 16)); };
    int i = wid;
    if constexpr (POLARIS || BLACKWELL) {
        constexpr int P = 8;
        for (; i + STEP * (P - 1) < n; i += STEP * P) {
            uint2 rows[P];
            #pragma unroll
            for (int j = 0; j < P; ++j) rows[j] = load(i + STEP * j);
            #pragma unroll
            for (int j = 0; j < P; ++j) use(i + STEP * j, unpack(rows[j]));
        }
    }
    for (; i < tot; i += STEP)
        use(i, i < n ? unpack(load(i)) : reinterpret_cast<const float4*>(own + ((i - n) * 8 + kh) * 128)[lane]);
}

// Score NH queries per KV head. Extra warps can score independent keys,
// but keep the 128-thread softmax and four V partials in their original order.
template <int NH>
__device__ __forceinline__ void draft_attn(const float* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                            const float* own_k, const float* own_v, float* part, float* part_ml,
                                            int cap, int win, int k, int anchor) {
    constexpr int KW = n2_launch::DraftWarps;
    const int h0 = blockIdx.x * NH, kh = h0 / 3, sp = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int first = max(0, anchor + 1 + k - win + 1) + sp * 1024, n = max(0, min(1024, anchor + 1 - first)), n_own = sp == 0 ? k + 1 : 0;
    const int tot = n + n_own;
    if (tot <= 0) {
        if (tid < NH) {
            const int h = h0 + tid;
            part_ml[(h * 8 + sp) * 2] = -1e30f;
            part_ml[(h * 8 + sp) * 2 + 1] = 0.0f;
        }
        return;
    }
    __shared__ float s_p[NH][1024 + 16];
    __shared__ float s_red[KW];
    __shared__ float s_q[NH][128];
    __shared__ float s_a[4][128];
    if (tid < 128)
        #pragma unroll
        for (int qg = 0; qg < NH; ++qg) s_q[qg][tid] = q[(h0 + qg) * 128 + tid];
    __syncthreads();
    float4 qv[NH];
    float mxs[NH], lss[NH];
    #pragma unroll
    for (int qg = 0; qg < NH; ++qg) {
        qv[qg] = reinterpret_cast<const float4*>(s_q[qg])[lane];
        mxs[qg] = -1e30f;
    }
    draft_visit<KW>(k_ring, own_k, kh, cap, first, n, tot, [&](int i, float4 kv) {
        #pragma unroll
        for (int qg = 0; qg < NH; ++qg) {
            const float4 q0 = qv[qg];
            float d = __fmaf_rn(q0.x, kv.x, __fmaf_rn(q0.y, kv.y, __fmaf_rn(q0.z, kv.z, q0.w * kv.w)));
            d = (POLARIS ? warp_sum(d) : warp_sum_all(d)) * 0.08838834764831845f;
            if (lane == 0) s_p[qg][i] = d;
            mxs[qg] = fmaxf(mxs[qg], d);
        }
    });
    #pragma unroll
    for (int qg = 0; qg < NH; ++qg) {
        if (lane == 0) s_red[wid] = mxs[qg];
        __syncthreads();
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < KW; ++w) mx = fmaxf(mx, s_red[w]);
        mxs[qg] = mx;
        __syncthreads();
        float ls = 0.0f;
        if (tid < 128)
            for (int i = tid; i < tot; i += 128) { const float e = expf(s_p[qg][i] - mx); s_p[qg][i] = e; ls += e; }
        lss[qg] = block_sum(ls, s_red);
    }
    float4 aa[NH] = {};
    if (wid < 4) draft_visit<4>(v_ring, own_v, kh, cap, first, n, tot, [&](int i, float4 vv) {
        #pragma unroll
        for (int qg = 0; qg < NH; ++qg) {
            const float w = s_p[qg][i];
            float4& a = aa[qg];
            a.x = __fmaf_rn(w, vv.x, a.x); a.y = __fmaf_rn(w, vv.y, a.y);
            a.z = __fmaf_rn(w, vv.z, a.z); a.w = __fmaf_rn(w, vv.w, a.w);
        }
    });
    #pragma unroll
    for (int qg = 0; qg < NH; ++qg) {
        const int h = h0 + qg;
        if (wid < 4) reinterpret_cast<float4*>(s_a[wid])[lane] = aa[qg];
        __syncthreads();
        if (tid < 128) part[(h * 8 + sp) * 128 + tid] = s_a[0][tid] + s_a[1][tid] + s_a[2][tid] + s_a[3][tid];
        if (tid == 0) { part_ml[(h * 8 + sp) * 2] = mxs[qg]; part_ml[(h * 8 + sp) * 2 + 1] = lss[qg]; }
        if (qg + 1 < NH) __syncthreads();
    }
}

extern "C" __global__ void n2d_attn(const float* __restrict__ q, const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                                    const float* __restrict__ own_k, const float* __restrict__ own_v,   // [step, 8, 128]
                                    float* __restrict__ part, float* __restrict__ part_ml, int cap, int win,
                                    const int* __restrict__ step_args) {
    const int k = step_args[0], anchor = step_args[1];
    // Blackwell runs a block per query at every length. Polaris shares K/V
    // reads across three queries when there are enough active splits.
    if (BLACKWELL || (POLARIS && (win == 1024 || anchor < 3072)))
        draft_attn<1>(q, k_ring, v_ring, own_k, own_v, part, part_ml, cap, win, k, anchor);
    else if (!POLARIS || blockIdx.x < 8)
        draft_attn<3>(q, k_ring, v_ring, own_k, own_v, part, part_ml, cap, win, k, anchor);
}
// Grid 24, Block 128.
extern "C" __global__ void n2d_attn_merge(const float* __restrict__ part, const float* __restrict__ part_ml, float* __restrict__ out, int splits) {
    const int h = blockIdx.x, tid = threadIdx.x;
    float mx = -1e30f, l = 0.0f, v = 0.0f;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[(h * 8 + s) * 2]);
    for (int s = 0; s < splits; ++s) {
        const float ls = part_ml[(h * 8 + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        const float r = expf(part_ml[(h * 8 + s) * 2] - mx);
        l += ls * r; v += part[(h * 8 + s) * 128 + tid] * r;
    }
    out[h * 128 + tid] = v / l;
}
// g = silu(g) * u over 9216. Grid 36, Block 256.
extern "C" __global__ void n2d_swiglu(float* __restrict__ g, const float* __restrict__ u) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    g[c] = g[c] / (1.0f + expf(-g[c])) * u[c];
}
// Best token and its probability over compact draft logits (32,826 contiguous rows = 6.1x less memory than 200K!).
// Grid 64, Block 256.
extern "C" __global__ void n2d_top1(const float* __restrict__ logits, float* __restrict__ part, int vocab) {
    __shared__ float s_v[8], s_red[8]; __shared__ int s_i[8];
    const int tid = threadIdx.x, lane = tid & 31, stride = gridDim.x * 256;
    float bv = -1e30f, sum = 0.0f; int bi = 0;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += stride) {
        const float v = __ldg(logits + i);
        sum += expf(v);
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) { const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m); const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
    if (lane == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    sum = block_sum(sum, s_red);
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        part[blockIdx.x * 3] = bv; part[blockIdx.x * 3 + 1] = sum; reinterpret_cast<int*>(part)[blockIdx.x * 3 + 2] = bi;
    }
}
extern "C" __global__ void n2d_top1_merge(const float* __restrict__ part, const uint32_t* __restrict__ inv_perm, int n_blks, float* __restrict__ out) {
    if (threadIdx.x) return;
    float bv = -1e30f, sum = 0.0f; int bi = 0;
    for (int b = 0; b < n_blks; ++b) {
        const float v = part[b * 3]; const int i = reinterpret_cast<const int*>(part)[b * 3 + 2];
        sum += part[b * 3 + 1]; if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    const int tok_id = (int)(bi < 32768 ? inv_perm[bi] : inv_perm[200000 + (bi - 32768)]);
    out[0] = expf(bv) / sum; reinterpret_cast<int*>(out)[1] = tok_id;
}

#ifndef N2_BLACKWELL
// ============================================================================
// Optional INT8 attention projections (--int8-passes N, off by default)
//     n2_dense_quant turns the rotated inputs into INT8 with one scale per 128 columns, once per token. Weights are rounded to signed
//     bytes. Pascal uses __dp4a. Polaris reuses its FP32 projections with integer inputs and rounded lookup tables.
//     The dot product of a group is an exact integer. From there on the order of FP32 operations is that of dense_rows: groups into
//     partials of 384 columns, partials in order, EoRA in FP32. So results do not depend on the number of tokens in a launch.
// ============================================================================

// Each warp replaces 128 rotated inputs in place by 32 int8x4 words and a float scale. The strides stay the same.
// Grid: (ceil(groups / 4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void n2_dense_quant(float* x, int groups) {
    const int g = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= groups) return;
    float* p = x + g * 128;
    const float4 v = reinterpret_cast<const float4*>(p)[lane];
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int m = 16; m; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, m));
    const float inv = a > 1e-12f ? 127.0f / a : 0.0f;
    const int q0 = __float2int_rn(v.x * inv), q1 = __float2int_rn(v.y * inv);
    const int q2 = __float2int_rn(v.z * inv), q3 = __float2int_rn(v.w * inv);
    const unsigned q = __byte_perm(__byte_perm(q0, q1, 0x40), __byte_perm(q2, q3, 0x40), 0x5410);
    __syncwarp();       // the other lanes have read their inputs
    reinterpret_cast<unsigned*>(p)[lane] = q;
    if (lane == 0) p[32] = a * (1.0f / 127.0f);
}

#ifndef __HIP__
// Round NF4 centroids at 38.16 to minimize squared error. Decode four codes at a time into signed bytes.
// With selector bit 3 set, PRMT produces a sign mask (0 in both tables, 255 in the bias). No subtraction borrows.
// Negative codes select magnitudes 104,79,62,48,36,25,15,5. Positive codes select 127 minus the reversed magnitudes.
__device__ __forceinline__ int dense_nf4_i8(uint32_t lo) {
    const uint32_t a = prmt32(0x303E4F68u, 0x050F1924u, lo);
    const uint32_t b = prmt32(0x5B66707Au, 0x1730414Fu, lo ^ 0x8888u);
    const uint32_t bias = prmt32(0x80808080u, 0x80808080u, lo);
    return (int)((bias - (a | b)) ^ 0x80808080u);
}

// The low table stores 129 minus the magnitude. The high table stores
// 128 plus the magnitude. For codes 0..7 PRMT returns a + 255, for codes
// 8..15 it returns 0 + b. Subtract 128 per byte to obtain the signed codes.
// Every corrected result is in [0,255], so no carry crosses byte boundaries.
template <int NT>
__device__ __forceinline__ int dense_nf4_prompt_i8(uint32_t lo) {
    // Select by tile capacity, including a partially filled final tile.
    if constexpr (NT > 8) {
        const uint32_t a = prmt32(0x51433219u, 0x7C72685Du, lo);
        const uint32_t b = prmt32(0xA4998F85u, 0xE8CFBEB0u, lo ^ 0x8888u);
        return (int)(a + b - 0x80808080u);
    }
    // Short projections use the same table as one-token decode.
    return dense_nf4_i8(lo);
}

// Four NF5 high bits select the signs. Reverse positive indices for a shared magnitude table, rounded at 36.139 units.
__device__ __forceinline__ int dense_nf5_i8(uint32_t lo, uint32_t hi, uint32_t masks) {
    const uint32_t m = __shfl_sync(0xFFFFFFFFu, masks, hi);
    const uint32_t a = prmt32(0x49546176u, 0x2C323941u, lo ^ m);
    const uint32_t b = prmt32(0x161B2026u, 0x02070C11u, lo ^ m ^ 0x8888u);
    const uint32_t bias = prmt32(0x80808080u, 0x80808080u, m);
    const uint32_t q = (a | b) ^ (bias & 0x7F7F7F7Fu);
    return (int)((bias - q) ^ 0x80808080u);
}

// Same payloads as nf4_group and nf5_group: 32-row tiles of 128-column NF4 or 64-column NF5 groups. Each uint4 holds 32 low nibbles of one
// row. In NF5 a final uint2 per row holds bit 4 of the group's 64 codes. Both halves use the scale for the same 128 inputs.
template <int R, int NT, int COLS, bool NF5, int XC>
__device__ __forceinline__ void dense_i8_group(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0, int g,
                                               const int4 (*s_x)[XC], const float* sx, int c0, float (*part)[NT]) {
    constexpr int NC = NF5 ? 64 : 128, NG = COLS / NC, BYTES = NF5 ? 1280 : 2048;
    const int lane = threadIdx.x & 31;
    // The low four lane bits each expand to a nibble of zeros or ones for dense_nf5_i8.
    const uint32_t masks = (lane & 1) * 0xFu | (lane & 2) * 0x78u | (lane & 4) * 0x3C0u | (lane & 8) * 0x1E00u;
    int sum[R][NT] = {};
    uint2 hi[R];
    if (NF5) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = static_cast<const uint8_t*>(pay) + ((tile0 + r) * NG + g) * BYTES;
            hi[r] = __ldg(reinterpret_cast<const uint2*>(p + 1024) + lane);
        }
    }
    #pragma unroll 1
    for (int ch = 0; ch < NC / 32; ++ch) {
        uint4 p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = static_cast<const uint8_t*>(pay) + ((tile0 + r) * NG + g) * BYTES;
            p[r] = __ldg(reinterpret_cast<const uint4*>(b + ch * 512) + lane);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int w[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t a = h ? p[r].z : p[r].x, b = h ? p[r].w : p[r].y;
                const uint32_t top = NF5 ? (ch ? hi[r].y : hi[r].x) >> (16 * h) : 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t lo = (j >= 2 ? b : a) >> ((j & 1) * 16);
                    w[r][j] = NF5 ? dense_nf5_i8(lo, top >> (4 * j), masks) : dense_nf4_prompt_i8<NT>(lo);
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int4 q = s_x[t][c0 + ch * 2 + h];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int v = sum[r][t];
                    v = __dp4a(w[r][0], q.x, v); v = __dp4a(w[r][1], q.y, v);
                    v = __dp4a(w[r][2], q.z, v); v = __dp4a(w[r][3], q.w, v);
                    sum[r][t] = v;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float scale = h2f(__ldg(sc + ((tile0 + r) * NG + g) * 32 + lane)) * (NF5 ? 1.0f / 36.139f : 1.0f / 38.16f);
        #pragma unroll
        for (int t = 0; t < NT; ++t) part[r][t] = __fmaf_rn((float)sum[r][t] * sx[t], scale, part[r][t]);
    }
}

// Stage three quantized groups of every token and their scales. Pad the last block by repeating its final token. Block: 128 threads.
template <int NT>
__device__ __forceinline__ void stage_i8_chunk(int4 (*s_x)[24], float (*sx)[NT], const float* __restrict__ x,
                                               int stride, int tok0, int nt, int c0) {
    const int tid = threadIdx.x, lane = tid & 31;
    static_assert(3 * NT <= 128);   // One thread per activation scale.
    #pragma unroll
    for (int i = 0; i < NT * 3; i += 16) {
        const int j = i + (tid >> 3);
        if (j >= NT * 3) break;
        const int t = j % NT, g = j / NT;
        const float* p = x + (tok0 + min(t, nt - 1)) * stride + c0 + g * 128;
        s_x[t][g * 8 + (lane & 7)] = __ldg(reinterpret_cast<const int4*>(p) + (lane & 7));
    }
    if (tid < NT * 3) {
        const int t = tid % NT, g = tid / NT;
        sx[g][t] = __ldg(x + (tok0 + min(t, nt - 1)) * stride + c0 + g * 128 + 32);
    }
}

// dense_rows for quantized inputs.
template <int R, int NT, int COLS, bool NF5>
__device__ __forceinline__ void dense_i8_rows(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0,
                                              const float* __restrict__ x, int stride, int tok0, int nt, bool active,
                                              int4 (*s_x)[24], float* __restrict__ out, int width) {
    __shared__ float sx[3][NT];
    const int lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int s = 0; s < COLS / N2_XCH; ++s) {
        __syncthreads();
        stage_i8_chunk<NT>(s_x, sx, x, stride, tok0, nt, s * N2_XCH);
        __syncthreads();
        if (!active) continue;
        float part[R][NT];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[r][t] = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < (NF5 ? 6 : 3); ++g)
            dense_i8_group<R, NT, COLS, NF5>(pay, sc, tile0, s * (NF5 ? 6 : 3) + g, s_x, sx[NF5 ? g / 2 : g], g * (NF5 ? 4 : 8), part);
        // Each thread owns its shared totals across all NF4 prompt steps.
        if constexpr (NT > 8 && !NF5) {
            dense_shared_step<R, NT, COLS>(part, s, nt, tile0, tok0, out, width);
        } else {
            // NF5 and short projections keep totals in the live output rows.
            // Assign the first partial directly to preserve signed zero.
            // Each later step adds one partial in column order.
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt) break;
                float* o = out + (size_t)(tok0 + t) * width + (tile0 << 5) + lane;
                #pragma unroll
                for (int r = 0; r < R; ++r) o[r << 5] = (s == 0) ? part[r][t] : o[r << 5] + part[r][t];
            }
        }
    }
}

// dense_rows_split for quantized inputs: 384-column partials spread over WPR warps. sum[r][t] is valid in warp 0.
template <int R, int NT, int COLS, int WPR, bool NF5>
__device__ __forceinline__ void dense_i8_split(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0,
                                               const float* __restrict__ x, size_t stride, int4 (*s_x)[NT][8], float (*s_red)[32],
                                               float (*sum)[NT]) {
    constexpr int NP = COLS / N2_XCH;
    static_assert(NP % WPR == 0);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int p = wid * (NP / WPR), i = 0; i < NP / WPR; ++i, ++p) {
        float part[R][NT];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[r][t] = 0.0f;
        #pragma unroll 1
        for (int g = p * 3, gi = 0; gi < 3; ++gi, ++g) {
            float sx[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* a = x + (size_t)t * stride + g * 128;
                reinterpret_cast<int*>(s_x[wid][t])[lane] = __ldg(reinterpret_cast<const int*>(a) + lane);
                sx[t] = __ldg(a + 32);
            }
            __syncwarp();
            #pragma unroll 1
            for (int k = 0; k < (NF5 ? 2 : 1); ++k)
                dense_i8_group<R, NT, COLS, NF5>(pay, sc, tile0, NF5 ? g * 2 + k : g, s_x[wid], sx, k * 4, part);
            __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) s_red[(r * NT + t) * NP + p][lane] = part[r][t];
    }
    __syncthreads();
    if (wid != 0) return;
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float a = s_red[(r * NT + t) * NP][lane];
            #pragma unroll
            for (int p = 1; p < NP; ++p) a += s_red[(r * NT + t) * NP + p][lane];
            sum[r][t] = a;
        }
}

#endif

#define N2_I8_R n2_launch::I8Rows

// Batched Q, gate and relative projections.
template <int R, int NT>
__device__ __forceinline__ void attn_i8_q_batch(
    const uint4* __restrict__ q_pay,   const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay,  const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
#ifdef __HIP__
    attn_q_batch<n2_launch::I8WideRows, NT, true>(q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, x_rot, q_eora_A, q_eora_u,
                                                q_out, og_out, rel_out, x_stride, T);
#else
    __shared__ int4 s_x[NT][24];
    const int tok0 = blockIdx.x * NT;
    const int nt = min(NT, T - tok0);
    static_assert(12 % R == 0);     // No warp may straddle a projection boundary.
    // The last warps can be left without rows. They still stage inputs and meet the others at the barriers.
    constexpr bool full_blocks = 204 % (4 * R) == 0;
    const int gt = (blockIdx.y * 4 + (threadIdx.x >> 5)) * R;
    const uint4* p = q_pay; const uint16_t* s = q_sc; float* out = q_out;
    int tile = gt, width = 3072;
    if (gt >= 192)     { p = rel_pay; s = rel_sc; tile = gt - 192; out = rel_out; width = 384; }
    else if (gt >= 96) { p = og_pay; s = og_sc; tile = gt - 96; out = og_out; }
    dense_i8_rows<R, NT, 2304, false>(p, s, tile, x_rot, x_stride, tok0, nt, full_blocks || gt < 204, s_x, out, width);
    if (gt < 96 && q_eora_A && q_eora_u) eora_rows<R, NT>(out, width, q_eora_A, q_eora_u, tile, tok0, nt);
#endif
}

// Batched K and V.
template <int R, int NT, bool NF5>
__device__ __forceinline__ void attn_i8_kv_batch(
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc,
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc,
    const float* __restrict__ x_rot, float* __restrict__ k_out, float* __restrict__ v_out,
    int is_sliding, int x_stride, int T
) {
#ifdef __HIP__
    attn_kv_batch<R, NT, NF5, false, true>(k_pay, k_sc, v_pay, v_sc, x_rot, k_out, v_out, is_sliding, x_stride, T);
#else
    __shared__ int4 s_x[NT][24];
    const int tok0 = blockIdx.x * NT;
    const int nt = min(NT, T - tok0);
    const int gt = (blockIdx.y * 4 + (threadIdx.x >> 5)) * R;
    const bool is_v = gt >= 32;
    const float* x = x_rot + (is_sliding ? 0 : (is_v ? 4608 : 2304));
    dense_i8_rows<R, NT, 2304, NF5>(is_v ? v_pay : k_pay, is_v ? v_sc : k_sc, gt & 31, x, x_stride, tok0, nt, true,
                                    s_x, is_v ? v_out : k_out, 1024);
#endif
}

// Batched O projection.
template <int R, int NT>
__device__ __forceinline__ void oproj_i8_batch(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
#ifdef __HIP__
    oproj_batch<n2_launch::I8WideRows, NT, true>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, out, T);
#else
    __shared__ int4 s_x[NT][24];
    const int tok0 = blockIdx.x * NT;
    const int nt = min(NT, T - tok0);
    static_assert(72 % (4 * R) == 0);
    const int tile = (blockIdx.y * 4 + (threadIdx.x >> 5)) * R;
    dense_i8_rows<R, NT, 3072, false>(o_pay, o_sc, tile, o_rot, 3072, tok0, nt, true, s_x, out, 2304);
    if (o_eora_A && o_eora_u) eora_rows<R, NT>(out, 2304, o_eora_A, o_eora_u, tile, tok0, nt);
#endif
}

// Q covers all 204 tiles. O covers 72. Use the ordinary dense block size for each target.
extern "C" __global__ void N2_LAUNCH_BOUNDS(n2_launch::DenseThreads, 2) n2_i8_attn_q_batch(
    const uint4* __restrict__ q_pay, const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
    attn_i8_q_batch<n2_launch::I8QRows, n2_launch::I8Tokens>(q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, x_rot, q_eora_A, q_eora_u,
                                                  q_out, og_out, rel_out, x_stride, T);
}
#define N2_I8_KV_BATCH(NAME, NF5) \
extern "C" __global__ void N2_LAUNCH_BOUNDS(n2_launch::DenseThreads, 4) NAME( \
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc, \
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc, \
    const float* __restrict__ x_rot, float* __restrict__ k_out, float* __restrict__ v_out, \
    int is_sliding, int x_stride, int T \
) { \
    attn_i8_kv_batch<N2_I8_R, n2_launch::I8KVTokens, NF5>(k_pay, k_sc, v_pay, v_sc, x_rot, k_out, v_out, is_sliding, x_stride, T); \
}
N2_I8_KV_BATCH(n2_i8_attn_kv_batch_nf4, false)
N2_I8_KV_BATCH(n2_i8_attn_kv_batch_nf5, true)
extern "C" __global__ void N2_LAUNCH_BOUNDS(n2_launch::DenseThreads, 4) n2_i8_oproj_batch(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
    oproj_i8_batch<N2_I8_R, n2_launch::I8Tokens>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, out, T);
}

#ifdef __HIP__
// Reuse the one- through eight-token QKV projections, including the exact seven-token grid.
#define N2_I8_QKV_SMALL(NT) \
extern "C" __global__ void n2_i8_attn_qkv_nf4_t##NT(N2_QKV_PARAMS) { attn_qkv_split<NT, false, true>(N2_QKV_ARGS); } \
extern "C" __global__ void n2_i8_attn_qkv_nf5_t##NT(N2_QKV_PARAMS) { attn_qkv_split<NT, true, true>(N2_QKV_ARGS); }
N2_I8_QKV_SMALL(1)
N2_I8_QKV_SMALL(7)
#else
// All five projections of one token. Grid: (272 / R, 1, 1), Block: (32 * I8DecodeWarps, 1, 1).
template <bool NF5>
__device__ __forceinline__ void attn_i8_qkv_one(N2_QKV_PARAMS) {
    constexpr int R = N2_I8_R, WPR = n2_launch::I8DecodeWarps;
    __shared__ int4 s_x[WPR][1][8];
    __shared__ float s_red[R * 6][32];
    const int gt = blockIdx.x * R, lane = threadIdx.x & 31;
    if (gt >= 204 && gt < 208) return;
    const QkvTile m = qkv_tile(gt, N2_QKV_ARGS);
    float sum[R][1];
    if (NF5 && gt >= 208) dense_i8_split<R, 1, 2304, WPR, true>(m.pay, m.sc, m.tile, m.x, 0, s_x, s_red, sum);
    else                  dense_i8_split<R, 1, 2304, WPR, false>(m.pay, m.sc, m.tile, m.x, 0, s_x, s_red, sum);
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (gt < 96 && q_eora_A && q_eora_u) sum[r][0] = eora_add(sum[r][0], q_eora_A, m.tile + r, lane, q_eora_u);
        m.out[((m.tile + r) << 5) + lane] = sum[r][0];
    }
}
extern "C" __global__ void n2_i8_attn_qkv_nf4_t1(N2_QKV_PARAMS) { attn_i8_qkv_one<false>(N2_QKV_ARGS); }
extern "C" __global__ void n2_i8_attn_qkv_nf5_t1(N2_QKV_PARAMS) { attn_i8_qkv_one<true>(N2_QKV_ARGS); }

// 2 .. 8 tokens (7 use the kernel for 8). Grid: (272 / 4R, 1, 1), Block: (128, 1, 1).
template <int NT, bool NF5>
__device__ __forceinline__ void attn_i8_qkv_small(N2_QKV_PARAMS) {
    constexpr int R = N2_I8_R;
    __shared__ int4 s_x[NT][24];
    const int tok0 = blockIdx.y * NT, nt = min(NT, T - tok0);
    const int gt = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const bool active = gt < 204 || gt >= 208;
    const QkvTile m = qkv_tile(gt, N2_QKV_ARGS);
    if (NF5 && blockIdx.x * 4 * R >= 208) dense_i8_rows<R, NT, 2304, true>(m.pay, m.sc, m.tile, m.x, x_stride, tok0, nt, active, s_x, m.out, m.width);
    else                                  dense_i8_rows<R, NT, 2304, false>(m.pay, m.sc, m.tile, m.x, x_stride, tok0, nt, active, s_x, m.out, m.width);
    if (gt < 96 && q_eora_A && q_eora_u) eora_rows<R, NT>(m.out, m.width, q_eora_A, q_eora_u, m.tile, tok0, nt);
}
#define N2_I8_QKV_SMALL(NT) \
extern "C" __global__ void __launch_bounds__(128, 4) n2_i8_attn_qkv_nf4_t##NT(N2_QKV_PARAMS) { attn_i8_qkv_small<NT, false>(N2_QKV_ARGS); } \
extern "C" __global__ void __launch_bounds__(128, 4) n2_i8_attn_qkv_nf5_t##NT(N2_QKV_PARAMS) { attn_i8_qkv_small<NT, true>(N2_QKV_ARGS); }
#endif
N2_I8_QKV_SMALL(2)
N2_I8_QKV_SMALL(3)
N2_I8_QKV_SMALL(4)
N2_I8_QKV_SMALL(5)
N2_I8_QKV_SMALL(6)
N2_I8_QKV_SMALL(8)

// O projection with EoRA of R row tiles and NT tokens: sum[r][t] in warp 0. Grid: (72 / R, 1, 1), Block: (256, 1, 1).
template <int NT>
__device__ __forceinline__ void oproj_i8_split(const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
                                               const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float (*sum)[NT]) {
#ifdef __HIP__
    oproj_split<NT, true>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, sum);
#else
    __shared__ int4 s_x[8][NT][8];
    __shared__ float s_red[N2_OPROJ_R * NT * 8][32];
    const int tile0 = blockIdx.x * N2_OPROJ_R;
    dense_i8_split<N2_OPROJ_R, NT, 3072, 8, false>(o_pay, o_sc, tile0, o_rot, 3072, s_x, s_red, sum);
    if (threadIdx.x < 32 && o_eora_A && o_eora_u)
        #pragma unroll
        for (int r = 0; r < N2_OPROJ_R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) sum[r][t] = eora_add(sum[r][t], o_eora_A, tile0 + r, threadIdx.x, o_eora_u + t * 32);
#endif
}
#define N2_I8_OPROJ_SMALL(NT) \
extern "C" __global__ void n2_i8_oproj_t##NT(const uint4* o_pay, const uint16_t* o_sc, const float* o_rot, \
                                             const uint16_t* o_eora_A, const float* o_eora_u, float* out) { \
    float sum[N2_OPROJ_R][NT]; \
    oproj_i8_split<NT>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, sum); \
    if (threadIdx.x >= 32) return; \
    _Pragma("unroll") \
    for (int r = 0; r < N2_OPROJ_R; ++r) \
        _Pragma("unroll") \
        for (int t = 0; t < NT; ++t) out[(size_t)t * 2304 + ((blockIdx.x * N2_OPROJ_R + r) << 5) + threadIdx.x] = sum[r][t]; \
}
N2_I8_OPROJ_SMALL(1)
N2_I8_OPROJ_SMALL(2)
N2_I8_OPROJ_SMALL(3)
N2_I8_OPROJ_SMALL(4)

// One token: O projection, EoRA, then the same short conv and residual as n2_oproj_sconv_resid_1tok. Grid and block as above.
__device__ __forceinline__ void oproj_i8_sconv_resid(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, const float* __restrict__ sconv_w,
    float* __restrict__ sconv_st, const float* __restrict__ hidden_in, float* __restrict__ resid_out,
    float* __restrict__ stack_push_dst, int replace_resid
) {
    float sums[N2_OPROJ_R][1];
    oproj_i8_split<1>(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, sums);
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int r = 0; r < N2_OPROJ_R; ++r) {
        const float sum = sums[r][0];
        const int row = ((blockIdx.x * N2_OPROJ_R + r) << 5) + threadIdx.x;
        float* st = sconv_st + row * 3;
        const float h3 = st[0], h2 = st[1], h1 = st[2];
        st[0] = h2; st[1] = h1; st[2] = sum;
        const float out = __fmul_rn(short_conv(sum, h1, h2, h3, sconv_w + (row << 2)), N2_SCONV), hin = hidden_in[row];
        if (replace_resid && stack_push_dst) stack_push_dst[row] = hin;
        resid_out[row] = replace_resid ? out : __fadd_rn(hin, out);
    }
}
extern "C" __global__ void n2_i8_oproj_sconv_resid_1tok(const uint4* o_pay, const uint16_t* o_sc, const float* o_rot, const uint16_t* o_eora_A,
                                                        const float* o_eora_u, const float* sconv_w, float* sconv_st, const float* hidden_in,
                                                        float* resid_out, float* stack_push_dst, int replace_resid) {
    oproj_i8_sconv_resid(o_pay, o_sc, o_rot, o_eora_A, o_eora_u, sconv_w, sconv_st, hidden_in, resid_out, stack_push_dst, replace_resid);
}
#endif

#ifdef N2_BLACKWELL
enum class PromptWeights { NF4, QueryNF4, ExpandedNF5 };

// Four warps share an activation tile. Each warp projects 32 rows, with
// lane 8*j+i computing rows i, i+8, i+16 and i+24 for token group j.
// Keep the dot, scaling and 384-column partial sums in dense_rows order.
template <int K, int NT, PromptWeights Pack = PromptWeights::NF4>
__device__ __forceinline__ void dense_prompt_tile(
    const uint4* __restrict__ pay, const uint16_t* __restrict__ sc, const float* __restrict__ x, int stride,
    int tile, int T, float* __restrict__ out, int width, const uint16_t* __restrict__ A, const float* __restrict__ u) {
    constexpr bool EXPANDED_NF5 = Pack == PromptWeights::ExpandedNF5;
    constexpr bool query = Pack == PromptWeights::QueryNF4 && NT == 64;
    constexpr bool vector_sums = NT == 64 && !EXPANDED_NF5;
    constexpr int group_cols = EXPANDED_NF5 ? 64 : 128, groups_per_step = 384 / group_cols;
    constexpr int N = NT / 4, G = K / group_cols;
    // One NF4 word or one expanded NF5 packet gives eight columns. A warp reads 16 rows at
    // once for a 16-column step, or eight rows for a 32-column step.
    constexpr int C = NT == 64 ? 16 : 32, words = C / 8, rows = 32 / words;
    constexpr int vecs = C / 4, tokens = 128 / vecs;
    static_assert(n2_launch::DenseThreads == 128 && (NT == 64 || NT == 48));
    static_assert(NT % tokens == 0 && K % 384 == 0);
    __shared__ __align__(16) float2 w[C][64];
    __shared__ __align__(16) float sx[C][NT + 32 / vecs];
    const int tid = threadIdx.x, lane = tid & 31, i = lane % 8, j = lane / 8;
    const int t0 = blockIdx.x * NT;
    const float lut = c_NF4[lane & 15];
    // Keep the running sum in shared memory between 384-column partials.
    // In 64-token NF4 tiles each lane transfers its four rows together.
    union PartialSums {
        float4 rows[N][128];
        float scalar[N][4][128];
    };
    __shared__ PartialSums results;
    #pragma unroll 1
    for (int s = 0; s < K / 384; ++s) {
        float part[N][4] = {};
        #pragma unroll 1
        for (int g = groups_per_step * s; g < groups_per_step * s + groups_per_step; ++g) {
            float dot[N][4] = {}, scale[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) scale[r] = h2f(__ldg(sc + (tile * G + g) * 32 + i + 8 * r));
            #pragma unroll 1
            for (int ch = 0; ch < group_cols / C; ++ch) {
                uint32_t bits[words];
                uint4 halves[words];
                #pragma unroll
                for (int r = 0; r < words; ++r) {
                    const int row = lane % rows + r * rows;
                    if constexpr (EXPANDED_NF5) {
                        // n2_expand_kv_nf5 writes eight packets of 32 rows per scale group.
                        const int packet = ch * words + lane / rows;
                        halves[r] = __ldg(pay + ((tile * G + g) * 8 + packet) * 32 + row);
                    } else {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(pay + ((tile * G + g) * 4 + ch * C / 32) * 32);
                        bits[r] = __ldg(p + row * 4 + lane / rows + ch * words % 4);
                    }
                }
                float4 v[NT / tokens];
                #pragma unroll
                for (int b = 0; b < NT / tokens; ++b) {
                    const int t = min(T - 1, t0 + tid / vecs + tokens * b);
                    v[b] = __ldg(reinterpret_cast<const float4*>(x + t * stride + g * group_cols + ch * C) + tid % vecs);
                }
                __syncthreads();
                // Transpose each input float4. Padding keeps the stores in different banks.
                #pragma unroll
                for (int b = 0; b < NT / tokens; ++b) {
                    const int t = tid / vecs + tokens * b, col = tid % vecs;
                    sx[col][t] = v[b].x;
                    sx[col + vecs][t] = v[b].y;
                    sx[col + 2 * vecs][t] = v[b].z;
                    sx[col + 3 * vecs][t] = v[b].w;
                }
                const int warp = tid / 32;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = lane / rows * 8 + c;
                    float a[words];
                    #pragma unroll
                    for (int r = 0; r < words; ++r) {
                        if constexpr (EXPANDED_NF5) {
                            const uint4 h = halves[r];
                            const uint32_t pair = c < 2 ? h.x : c < 4 ? h.y : c < 6 ? h.z : h.w;
                            a[r] = h2f(pair >> ((c & 1) * 16));
                        } else {
                            a[r] = __shfl_sync(0xffffffffu, lut, int(bits[r] >> (4 * c)));
                        }
                    }
                    if constexpr (query) {
                        // Adjacent pairs hold rows i, i+16, i+8, i+24 so each lane can read one float4.
                        w[col][warp * 16 + 2 * i + ((lane >> 3) & 1)] = make_float2(a[0], a[1]);
                    } else if constexpr (words == 2)
                        w[col][warp * 16 + lane % 16] = make_float2(a[0], a[1]);
                    else
                        reinterpret_cast<float4*>(w[col])[warp * 8 + i] = make_float4(a[0], a[1], a[2], a[3]);
                }
                __syncthreads();
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    float4 a;
                    if constexpr (query) {
                        const float4 v = reinterpret_cast<const float4*>(w[c])[warp * 8 + i];
                        a = make_float4(v.x, v.z, v.y, v.w);
                    } else if constexpr (words == 2) {
                        const float2 lo = w[c][warp * 16 + i], hi = w[c][warp * 16 + i + 8];
                        a = make_float4(lo.x, hi.x, lo.y, hi.y);
                    } else a = reinterpret_cast<const float4*>(w[c])[warp * 8 + i];
                    #pragma unroll
                    for (int n = 0; n < N; ++n) {
                        const float v0 = sx[c / 4 + c % 4 * vecs][j * N + n];
                        dot[n][0] = __fmaf_rn(a.x, v0, dot[n][0]);
                        dot[n][1] = __fmaf_rn(a.y, v0, dot[n][1]);
                        dot[n][2] = __fmaf_rn(a.z, v0, dot[n][2]);
                        dot[n][3] = __fmaf_rn(a.w, v0, dot[n][3]);
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < N; ++n)
                #pragma unroll
                for (int r = 0; r < 4; ++r) part[n][r] = __fmaf_rn(dot[n][r], scale[r], part[n][r]);
        }
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            if constexpr (vector_sums) {
                float4 v = make_float4(part[n][0], part[n][1], part[n][2], part[n][3]);
                if (s) {
                    const float4 prev = results.rows[n][tid];
                    v = make_float4(prev.x + v.x, prev.y + v.y, prev.z + v.z, prev.w + v.w);
                }
                results.rows[n][tid] = v;
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    results.scalar[n][r][tid] = s == 0 ? part[n][r] : results.scalar[n][r][tid] + part[n][r];
            }
        }
    }

    float sum[N][4];
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        if constexpr (vector_sums) {
            const float4 v = results.rows[n][tid];
            sum[n][0] = v.x; sum[n][1] = v.y; sum[n][2] = v.z; sum[n][3] = v.w;
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) sum[n][r] = results.scalar[n][r][tid];
        }
    }
    // Apply the same 32 FMAs as eora_add, reusing A for all N tokens.
    if (A && u) {
        const uint2* ap = reinterpret_cast<const uint2*>(A) + tile * 256 + i;
        #pragma unroll 1
        for (int c = 0; c < 8; ++c) {
            float a[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint2 v = __ldg(ap + 32 * c + 8 * r);
                a[r][0] = h2f(v.x & 0xffffu); a[r][1] = h2f(v.x >> 16);
                a[r][2] = h2f(v.y & 0xffffu); a[r][3] = h2f(v.y >> 16);
            }
            #pragma unroll
            for (int n = 0; n < N; ++n) {
                const int t = min(T - 1, t0 + j * N + n);
                const float4 v = *reinterpret_cast<const float4*>(u + 32 * t + 4 * c);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float z = __fmaf_rn(a[r][0], v.x, sum[n][r]);
                    z = __fmaf_rn(a[r][1], v.y, z);
                    z = __fmaf_rn(a[r][2], v.z, z);
                    sum[n][r] = __fmaf_rn(a[r][3], v.w, z);
                }
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        const int t = t0 + j * N + n;
        if (t < T)
            #pragma unroll
            for (int r = 0; r < 4; ++r) out[t * width + tile * 32 + i + r * 8] = sum[n][r];
    }
}

extern "C" __global__ void __launch_bounds__(n2_launch::DenseThreads, 2) n2_attn_q_batch_wide(
    const uint4* __restrict__ q_pay, const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
    const int tile = blockIdx.y * 4 + (threadIdx.x >> 5);
    const bool rel = tile >= 192, gate = tile >= 96;
    dense_prompt_tile<2304, n2_launch::WideQKV, PromptWeights::QueryNF4>(rel ? rel_pay : gate ? og_pay : q_pay, rel ? rel_sc : gate ? og_sc : q_sc,
        x_rot, x_stride, tile - (rel ? 192 : gate ? 96 : 0), T, rel ? rel_out : gate ? og_out : q_out, rel ? 384 : 3072,
        gate ? nullptr : q_eora_A, gate ? nullptr : q_eora_u);
}

extern "C" __global__ void __launch_bounds__(n2_launch::DenseThreads, 2) n2_attn_kv_batch_nf4_wide(
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc,
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc,
    const float* __restrict__ x_rot, float* __restrict__ k_out, float* __restrict__ v_out,
    int is_sliding, int x_stride, int T
) {
    const int tile = blockIdx.y * 4 + (threadIdx.x >> 5);
    const bool val = tile >= 32;
    dense_prompt_tile<2304, n2_launch::WideQKV>(static_cast<const uint4*>(val ? v_pay : k_pay), val ? v_sc : k_sc,
        x_rot + (is_sliding ? 0 : val ? 4608 : 2304), x_stride, tile % 32, T, val ? v_out : k_out, 1024, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(n2_launch::DenseThreads, 2) n2_attn_kv_batch_nf5_expanded_wide(
    const void* __restrict__ k_pay, const uint16_t* __restrict__ k_sc,
    const void* __restrict__ v_pay, const uint16_t* __restrict__ v_sc,
    const float* __restrict__ x_rot, float* __restrict__ k_out, float* __restrict__ v_out,
    int is_sliding, int x_stride, int T
) {
    const int tile = blockIdx.y * 4 + (threadIdx.x >> 5);
    const bool val = tile >= 32;
    dense_prompt_tile<2304, n2_launch::WideQKV, PromptWeights::ExpandedNF5>(static_cast<const uint4*>(val ? v_pay : k_pay), val ? v_sc : k_sc,
        x_rot + (is_sliding ? 0 : val ? 4608 : 2304), x_stride, tile % 32, T, val ? v_out : k_out, 1024, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(n2_launch::DenseThreads, 2) n2_oproj_batch_wide(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
    const int tile = blockIdx.y * 4 + (threadIdx.x >> 5);
    dense_prompt_tile<3072, n2_launch::WideO>(o_pay, o_sc, o_rot, 3072, tile, T, out, 2304, o_eora_A, o_eora_u);
}
#endif

#ifdef N2_BLACKWELL
// One warp per head keeps all 24 heads of a token in one block. H8/Q3
// reads shared memory after one barrier, without a global last-block counter.
// Grid: (1, T, 1), Block: (24 * 32, 1, 1).
extern "C" __global__ void n2_gqa_reduce_h8q3_prompt(
    const float4* __restrict__ part_out, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ sink_in, const float4* __restrict__ ogate_in, const float4* __restrict__ o_signs,
    const float* __restrict__ Q3, float4* __restrict__ o_unrot_out, float* __restrict__ o_rot_out
) {
    const int tid = threadIdx.x, lane = tid & 31, tok = blockIdx.y;
    const int h = tok * 24 + (tid >> 5), idx = h * 32 + lane, split = lane & 15;
    const float4 gate = __ldg(ogate_in + idx), sign = __ldg(o_signs + tid);
    const float sink = __ldg(sink_in + h);
    const float m = __ldg(part_m + h * 16 + split), l = __ldg(part_l + h * 16 + split);
    const unsigned live = __ballot_sync(0xFFFFFFFFu, l > 0.0f) & 0xffffu;
    float gmax = l > 0.0f ? fmaxf(m, sink) : sink;
    #pragma unroll
    for (int k = 8; k >= 1; k >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, k));
    const float weight = l > 0.0f ? expf(m - gmax) : 0.0f;
    float gden = expf(sink - gmax);

    // Empty splits never wrote their partials. Keep the original split order for every sum.
    float4 partial[16];
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp)
        partial[sp] = live & (1u << sp) ? __ldg(part_out + (h * 16 + sp) * 32 + lane) : make_float4(0, 0, 0, 0);
    float4 acc = make_float4(0, 0, 0, 0);
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) {
        const bool on = live & (1u << sp);
        const float ls = __shfl_sync(0xFFFFFFFFu, l, sp), w = __shfl_sync(0xFFFFFFFFu, weight, sp);
        gden = on ? __fmaf_rn(ls, w, gden) : gden;
        const bool use = on && w > 0.0f;
        acc.x = use ? __fmaf_rn(w, partial[sp].x, acc.x) : acc.x;
        acc.y = use ? __fmaf_rn(w, partial[sp].y, acc.y) : acc.y;
        acc.z = use ? __fmaf_rn(w, partial[sp].z, acc.z) : acc.z;
        acc.w = use ? __fmaf_rn(w, partial[sp].w, acc.w) : acc.w;
    }
    const float inv = 1.0f / gden;
    const float4 y = make_float4(acc.x * inv / (1.0f + expf(-gate.x)), acc.y * inv / (1.0f + expf(-gate.y)),
                                 acc.z * inv / (1.0f + expf(-gate.z)), acc.w * inv / (1.0f + expf(-gate.w)));
    if (o_unrot_out) o_unrot_out[idx] = y;

    // Four adjacent channels per lane do the first two H128 butterflies locally.
    const float x0 = y.x * sign.x, x1 = y.y * sign.y, x2 = y.z * sign.z, x3 = y.w * sign.w;
    const float a = x0 + x1, b = x0 - x1, c = x2 + x3, d = x2 - x3;
    constexpr float r = 0.08838834764831845f;  // 1 / sqrt(128)
    __shared__ __align__(16) float mid[3072];
    reinterpret_cast<float4*>(mid)[tid] = make_float4(
        warp_fwht32(a + c, lane) * r, warp_fwht32(b + d, lane) * r,
        warp_fwht32(a - c, lane) * r, warp_fwht32(b - d, lane) * r);
    __syncthreads();
    if (tid < 128) rotate_h8q3(mid, Q3, o_rot_out + tok * 3072);
}
#endif

#if defined(N2_USE_PASCAL_REDUCER256) && __CUDA_ARCH__ == 610
// SM61 Q8 prefill only. Grid (1, T, 1), block (256, 1, 1). One token per block.
extern "C" __global__ void __launch_bounds__(256, 3) n2_gqa_reduce_h8q3_256(
    const float4* __restrict__ part_out, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ sink_in, const float4* __restrict__ ogate_in, const float4* __restrict__ o_signs,
    const float* __restrict__ Q3, float4* __restrict__ o_unrot_out, float* __restrict__ o_rot_out
) {
    const int tid = threadIdx.x, lane = tid & 31, split = lane & 15, tok = blockIdx.y;
    __shared__ __align__(16) float mid[3072];
    #pragma unroll 1
    for (int head = tid >> 5; head < 24; head += 8) {
        const int h = tok * 24 + head, idx = h * 32 + lane, col = head * 32 + lane;
        const float4 gate = __ldg(ogate_in + idx), sign = __ldg(o_signs + col);
        const float sink = __ldg(sink_in + h);
        const float m = __ldg(part_m + h * 16 + split), l = __ldg(part_l + h * 16 + split);
        const unsigned live = __ballot_sync(0xFFFFFFFFu, l > 0.0f) & 0xffffu;
        float gmax = l > 0.0f ? fmaxf(m, sink) : sink;
        #pragma unroll
        for (int k = 8; k >= 1; k >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, k));
        const float weight = l > 0.0f ? expf(m - gmax) : 0.0f;
        float gden = expf(sink - gmax);
        float4 acc = make_float4(0, 0, 0, 0);

        // Four split vectors at a time. Empty splits do not own initialized partial rows.
        #pragma unroll 1
        for (int first = 0; first < 16; first += 4) {
            float4 partial[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int sp = first + i;
                partial[i] = live & (1u << sp) ? __ldg(part_out + (h * 16 + sp) * 32 + lane) : make_float4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int sp = first + i;
                const bool on = live & (1u << sp);
                const float ls = __shfl_sync(0xFFFFFFFFu, l, sp), w = __shfl_sync(0xFFFFFFFFu, weight, sp);
                gden = on ? __fmaf_rn(ls, w, gden) : gden;
                const bool use = on && w > 0.0f;
                acc.x = use ? __fmaf_rn(w, partial[i].x, acc.x) : acc.x;
                acc.y = use ? __fmaf_rn(w, partial[i].y, acc.y) : acc.y;
                acc.z = use ? __fmaf_rn(w, partial[i].z, acc.z) : acc.z;
                acc.w = use ? __fmaf_rn(w, partial[i].w, acc.w) : acc.w;
            }
        }

        const float inv = 1.0f / gden;
        const float4 y = make_float4(acc.x * inv / (1.0f + expf(-gate.x)), acc.y * inv / (1.0f + expf(-gate.y)),
                                     acc.z * inv / (1.0f + expf(-gate.z)), acc.w * inv / (1.0f + expf(-gate.w)));
        if (o_unrot_out) o_unrot_out[idx] = y;

        // Same seven H128 stages, the first two within each float4.
        const float x0 = y.x * sign.x, x1 = y.y * sign.y, x2 = y.z * sign.z, x3 = y.w * sign.w;
        const float a = x0 + x1, b = x0 - x1, c = x2 + x3, d = x2 - x3;
        constexpr float r = 0.08838834764831845f;
        reinterpret_cast<float4*>(mid)[col] = make_float4(
            warp_fwht32(a + c, lane) * r, warp_fwht32(b + d, lane) * r,
            warp_fwht32(a - c, lane) * r, warp_fwht32(b - d, lane) * r);
    }
    __syncthreads();
    if (tid < 128) rotate_h8q3(mid, Q3, o_rot_out + tok * 3072);
}
#endif
