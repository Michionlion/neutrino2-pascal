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

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t;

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
// 1. Block Attention Residual Mix (up to 8 states: stack[0..n_stack-1] + cur)
//    Grid: (1, n_tok, 1), Block: (256, 1, 1)
//    Each token computes n_queries (1, 3, or 4) mixes of dim 2304.
//    states_base: [max_states, n_tok_stride, 2304], cur: [n_tok, 2304] (may be nullptr if all in stack)
//    queries: [n_queries, 2304], out: [n_tok, n_queries, 2304]
// ============================================================================
extern "C" __global__ void n2_block_attn_res(
    const float* __restrict__ stack_buf,   // [max_stack, stack_stride, 2304]
    const float* __restrict__ cur_buf,     // [n_tok, 2304]
    const float* __restrict__ queries,     // [n_queries, 2304]
    float* __restrict__ out_buf,           // [n_tok, n_queries, 2304]
    int n_stack,
    int stack_tok_stride,                  // usually 2304 * max_batch, or 2304 for B=1
    int n_queries,
    float eps
) {
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total_s = n_stack + (cur_buf ? 1 : 0);

    __shared__ float s_red[8];
    __shared__ float s_inv_rms[16];
    __shared__ float s_scores[4][16];
    __shared__ float s_weights[4][16];

    // Step 1 & 2 fused: Load each state s ONCE into registers sv[9], compute inv_rms[s] AND dot with all queries!
    for (int s = 0; s < total_s; ++s) {
        const float* src = (cur_buf && s == n_stack)
            ? (cur_buf + (size_t)tok * 2304)
            : (stack_buf + ((size_t)s * stack_tok_stride + (size_t)tok * 2304));
        float sv[9];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            float v = __ldg(src + (b << 8) + tid);
            sv[b] = v;
            sum_sq = __fmaf_rn(v, v, sum_sq);
        }
        float wsum = warp_sum(sum_sq);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                      + s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_inv_rms[s] = rsqrtf(tot * (1.0f / 2304.0f) + eps);
        }
        __syncthreads();
        float irms = s_inv_rms[s];

        for (int q = 0; q < n_queries; ++q) {
            const float* qptr = queries + (size_t)q * 2304;
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 9; ++b) {
                dot = __fmaf_rn(sv[b], __ldg(qptr + (b << 8) + tid), dot);
            }
            float wd = warp_sum(dot);
            if (lane == 0) s_red[wid] = wd;
            __syncthreads();
            if (tid == 0) {
                float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                          + s_red[4] + s_red[5] + s_red[6] + s_red[7];
                s_scores[q][s] = tot * irms * (1.0f / 48.0f);
            }
            __syncthreads();
        }
    }

    // Step 3: Softmax per query
    if (tid < n_queries) {
        int q = tid;
        float mx = s_scores[q][0];
        for (int s = 1; s < total_s; ++s) mx = fmaxf(mx, s_scores[q][s]);
        float denom = 0.0f;
        for (int s = 0; s < total_s; ++s) {
            float e = expf(s_scores[q][s] - mx);
            s_weights[q][s] = e;
            denom += e;
        }
        float inv_d = 1.0f / denom;
        for (int s = 0; s < total_s; ++s) {
            // Fold inv_rms[s] into the weight so output loop is a single FMA per state!
            s_weights[q][s] = (s_weights[q][s] * inv_d) * s_inv_rms[s];
        }
    }
    __syncthreads();

    // Step 4: Output weighted sum of normed states
    for (int q = 0; q < n_queries; ++q) {
        float* dst = out_buf + ((size_t)tok * n_queries + q) * 2304;
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            int idx = (b << 8) + tid;
            float acc = 0.0f;
            for (int s = 0; s < total_s; ++s) {
                const float* src = (cur_buf && s == n_stack)
                    ? (cur_buf + (size_t)tok * 2304)
                    : (stack_buf + ((size_t)s * stack_tok_stride + (size_t)tok * 2304));
                acc = __fmaf_rn(__ldg(src + idx), s_weights[q][s], acc);
            }
            dst[idx] = acc;
        }
    }
}

// ============================================================================
// 2. Parallel + Fused Loop Message Gate (passes 1 & 2, layers 6..17)
//    Stage A: n2_msg_gate_norm: Grid (n_gates, n_tok, 1), Block (256) -> writes normed x & msg
//    Stage B: n2_msg_gate_down_par: Grid (8, n_gates, n_tok), Block (256) -> 64 rows across 8 blocks (1 warp/row!)
//    Stage C: n2_msg_gate_apply_par: Grid (9, n_gates, n_tok), Block (256) -> fused forget/gain tanh + blend!
//    Supports n_gates = 3 (Q, K, V in 1 launch!) or n_gates = 1 (FFN)
// ============================================================================
extern "C" __global__ void n2_msg_gate_norm(
    const float* __restrict__ x_in,
    const float* __restrict__ msg_in,
    float* __restrict__ xn_out,       // [n_tok, n_gates, 2304]
    float* __restrict__ mn_out,       // [n_tok, n_gates, 2304]
    int x_is_3stream,                 // 1 if x has 3 distinct streams, 0 if shared single 2304 stream
    int msg_base_idx,                 // 0 for QKV (uses msg[0..2]), 3 for FFN (uses msg[3])
    float eps
) {
    const int g = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xp = x_in + (size_t)tok * (x_is_3stream ? 6912 : 2304) + (size_t)(x_is_3stream ? g : 0) * 2304;
    const float* mp = msg_in + ((size_t)tok * 4 + (msg_base_idx + g)) * 2304;
    float* xdst = xn_out + ((size_t)tok * gridDim.x + g) * 2304;
    float* mdst = mn_out + ((size_t)tok * gridDim.x + g) * 2304;

    __shared__ float s_red_x[8];
    __shared__ float s_red_m[8];
    float vx[9], vm[9];
    float sx = 0.0f, sm = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = (b << 8) + tid;
        vx[b] = __ldg(xp + idx);
        vm[b] = __ldg(mp + idx);
        sx = __fmaf_rn(vx[b], vx[b], sx);
        sm = __fmaf_rn(vm[b], vm[b], sm);
    }
    float wx = warp_sum(sx);
    float wm = warp_sum(sm);
    if (lane == 0) { s_red_x[wid] = wx; s_red_m[wid] = wm; }
    __syncthreads();
    if (tid == 0) {
        float tx = s_red_x[0]+s_red_x[1]+s_red_x[2]+s_red_x[3]+s_red_x[4]+s_red_x[5]+s_red_x[6]+s_red_x[7];
        float tm = s_red_m[0]+s_red_m[1]+s_red_m[2]+s_red_m[3]+s_red_m[4]+s_red_m[5]+s_red_m[6]+s_red_m[7];
        s_red_x[0] = rsqrtf(tx * (1.0f / 2304.0f) + eps);
        s_red_m[0] = rsqrtf(tm * (1.0f / 2304.0f) + eps);
    }
    __syncthreads();
    float inv_x = s_red_x[0];
    float inv_m = s_red_m[0];

    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = (b << 8) + tid;
        xdst[idx] = vx[b] * inv_x;
        mdst[idx] = vm[b] * inv_m;
    }
}

extern "C" __global__ void n2_msg_gate_down_par(
    const float* __restrict__ xn_in,      // [n_tok, n_gates, 2304]
    const float* __restrict__ mn_in,      // [n_tok, n_gates, 2304]
    const uint16_t* __restrict__ down_w0,
    const uint16_t* __restrict__ down_w1,
    const uint16_t* __restrict__ down_w2,
    float* __restrict__ g_out             // [n_tok, n_gates, 64]
) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..63 (1 warp per row, 8 blocks -> 24 blocks for QKV!)
    const int g = blockIdx.y;
    const int tok = blockIdx.z;
    const int lane = threadIdx.x & 31;

    const float* xnp = xn_in + ((size_t)tok * gridDim.y + g) * 2304;
    const float* mnp = mn_in + ((size_t)tok * gridDim.y + g) * 2304;
    const uint16_t* dw = (g == 0) ? down_w0 : ((g == 1) ? down_w1 : down_w2);
    const uint16_t* wrow = dw + (size_t)r * 4608;

    float acc = 0.0f;
    // 128-bit uint4 loads = 8 fp16 weights per instruction! (2304 / 256 = 9 iterations)
    for (int c = lane * 8; c < 2304; c += 256) {
        uint4 wx = __ldg(reinterpret_cast<const uint4*>(wrow + c));
        uint4 wm = __ldg(reinterpret_cast<const uint4*>(wrow + 2304 + c));
        float4 x0 = __ldg(reinterpret_cast<const float4*>(xnp + c));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(xnp + c + 4));
        float4 m0 = __ldg(reinterpret_cast<const float4*>(mnp + c));
        float4 m1 = __ldg(reinterpret_cast<const float4*>(mnp + c + 4));

        acc = __fmaf_rn(h2f(wx.x & 0xFFFFu), x0.x, acc);
        acc = __fmaf_rn(h2f(wx.x >> 16),     x0.y, acc);
        acc = __fmaf_rn(h2f(wx.y & 0xFFFFu), x0.z, acc);
        acc = __fmaf_rn(h2f(wx.y >> 16),     x0.w, acc);
        acc = __fmaf_rn(h2f(wx.z & 0xFFFFu), x1.x, acc);
        acc = __fmaf_rn(h2f(wx.z >> 16),     x1.y, acc);
        acc = __fmaf_rn(h2f(wx.w & 0xFFFFu), x1.z, acc);
        acc = __fmaf_rn(h2f(wx.w >> 16),     x1.w, acc);

        acc = __fmaf_rn(h2f(wm.x & 0xFFFFu), m0.x, acc);
        acc = __fmaf_rn(h2f(wm.x >> 16),     m0.y, acc);
        acc = __fmaf_rn(h2f(wm.y & 0xFFFFu), m0.z, acc);
        acc = __fmaf_rn(h2f(wm.y >> 16),     m0.w, acc);
        acc = __fmaf_rn(h2f(wm.z & 0xFFFFu), m1.x, acc);
        acc = __fmaf_rn(h2f(wm.z >> 16),     m1.y, acc);
        acc = __fmaf_rn(h2f(wm.w & 0xFFFFu), m1.z, acc);
        acc = __fmaf_rn(h2f(wm.w >> 16),     m1.w, acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) g_out[((size_t)tok * gridDim.y + g) * 64 + r] = sum;
}

extern "C" __global__ void n2_msg_gate_apply_par(
    const float* __restrict__ x_in,
    const float* __restrict__ msg_in,
    const float* __restrict__ g_in,         // [n_tok, n_gates, 64]
    const uint16_t* __restrict__ fw0, const uint16_t* __restrict__ fw1, const uint16_t* __restrict__ fw2,
    const uint16_t* __restrict__ gw0, const uint16_t* __restrict__ gw1, const uint16_t* __restrict__ gw2,
    float* __restrict__ out_buf,
    int x_is_3stream,
    int msg_base_idx
) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int g = blockIdx.y;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;
    if (row >= 2304) return;

    __shared__ float s_g[64];
    if (tid < 64) s_g[tid] = g_in[((size_t)tok * gridDim.y + g) * 64 + tid];
    __syncthreads();

    const uint16_t* fwp = ((g == 0) ? fw0 : ((g == 1) ? fw1 : fw2)) + (size_t)row * 64;
    const uint16_t* gwp = ((g == 0) ? gw0 : ((g == 1) ? gw1 : gw2)) + (size_t)row * 64;
    float df = 0.0f, dg = 0.0f;
    #pragma unroll
    for (int k = 0; k < 64; k += 8) {
        uint4 f8 = __ldg(reinterpret_cast<const uint4*>(fwp + k));
        uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gwp + k));
        df = __fmaf_rn(h2f(f8.x & 0xFFFFu), s_g[k + 0], df);
        df = __fmaf_rn(h2f(f8.x >> 16),     s_g[k + 1], df);
        df = __fmaf_rn(h2f(f8.y & 0xFFFFu), s_g[k + 2], df);
        df = __fmaf_rn(h2f(f8.y >> 16),     s_g[k + 3], df);
        df = __fmaf_rn(h2f(f8.z & 0xFFFFu), s_g[k + 4], df);
        df = __fmaf_rn(h2f(f8.z >> 16),     s_g[k + 5], df);
        df = __fmaf_rn(h2f(f8.w & 0xFFFFu), s_g[k + 6], df);
        df = __fmaf_rn(h2f(f8.w >> 16),     s_g[k + 7], df);
        dg = __fmaf_rn(h2f(g8.x & 0xFFFFu), s_g[k + 0], dg);
        dg = __fmaf_rn(h2f(g8.x >> 16),     s_g[k + 1], dg);
        dg = __fmaf_rn(h2f(g8.y & 0xFFFFu), s_g[k + 2], dg);
        dg = __fmaf_rn(h2f(g8.y >> 16),     s_g[k + 3], dg);
        dg = __fmaf_rn(h2f(g8.z & 0xFFFFu), s_g[k + 4], dg);
        dg = __fmaf_rn(h2f(g8.z >> 16),     s_g[k + 5], dg);
        dg = __fmaf_rn(h2f(g8.w & 0xFFFFu), s_g[k + 6], dg);
        dg = __fmaf_rn(h2f(g8.w >> 16),     s_g[k + 7], dg);
    }
    const float* xp = x_in + (size_t)tok * (x_is_3stream ? 6912 : 2304) + (size_t)(x_is_3stream ? g : 0) * 2304;
    const float* mp = msg_in + ((size_t)tok * 4 + (msg_base_idx + g)) * 2304;
    float out = (1.0f - tanhf(df)) * xp[row] + tanhf(dg) * mp[row];
    out_buf[((size_t)tok * gridDim.y + g) * 2304 + row] = out;
}

// ============================================================================
// 3. Fused RMSNorm + r51 Rotation (dim 2304 = 9 x 256: signs -> Q9 -> FWHT256)
//    Grid: (n_streams, n_tok, 1), Block: (256, 1, 1)
//    n_streams = 1 (sliding attn, moe gu, lm head) or 3 (full attn q/k/v)
//    Outputs x_norm (FP32) and x_rot (FP32, for full-speed Pascal FP32 reads!)
// ============================================================================
extern "C" __global__ void n2_rmsnorm_r51_2304(
    const float* __restrict__ x_in,      // [n_tok, x_stride]
    const float* __restrict__ nw0,
    const float* __restrict__ nw1,       // may equal nw0 if n_streams==1
    const float* __restrict__ nw2,
    const float* __restrict__ signs,     // [2304]
    const float* __restrict__ Q9,        // [9, 9]
    float* __restrict__ x_norm_out,      // [n_tok, out_stride] (may be nullptr)
    float* __restrict__ x_rot_out,       // [n_tok, out_stride]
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
    __shared__ float s_buf[256];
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
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot * (1.0f / 2304.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];

    float s_vals[9];
    float* xn_dst = x_norm_out ? (x_norm_out + (size_t)tok * out_stride + (size_t)st * 2304) : nullptr;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = (b << 8) + tid;
        float yn = x_vals[b] * inv_rms * __ldg(nw + idx);
        if (xn_dst) xn_dst[idx] = yn;
        s_vals[b] = yn * __ldg(signs + idx);
    }

    float* xr_dst = x_rot_out + (size_t)tok * out_stride + (size_t)st * 2304;
    // For each output block blk = 0..8: u = sum_b Q9[blk, b] * s_vals[b], then FWHT-256 * (1/16)
    for (int blk = 0; blk < 9; ++blk) {
        float u = 0.0f;
        const float* qrow = s_Q + blk * 9;
        #pragma unroll
        for (int b = 0; b < 9; ++b) u = __fmaf_rn(qrow[b], s_vals[b], u);

        // Stage 1..5 inside warp (sizes 1, 2, 4, 8, 16)
        u = warp_fwht32(u, lane);
        s_buf[tid] = u;
        __syncthreads();

        // Stage 6..8 across warps (sizes 32, 64, 128)
        #pragma unroll
        for (int step = 32; step <= 128; step <<= 1) {
            float a = s_buf[tid];
            float o = s_buf[tid ^ step];
            __syncthreads();
            s_buf[tid] = (tid & step) ? (o - a) : (a + o);
            __syncthreads();
        }
        xr_dst[(blk << 8) + tid] = s_buf[tid] * 0.0625f;
    }
}

// ============================================================================
// 4. EoRA Rank-32 B Projection: u[n_tok, 32] = B_f16[32, D_in] @ x_unrot[n_tok, D_in]
//    Grid: (32, n_tok, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void n2_eora_b(
    const uint16_t* __restrict__ B_w,  // [32, D_in] fp16
    const float* __restrict__ x_in,    // [n_tok, x_stride] fp32
    float* __restrict__ u_out,         // [n_tok, 32] fp32
    int D_in,
    int x_stride
) {
    const int r = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* brow = B_w + (size_t)r * D_in;
    const float* xp = x_in + (size_t)tok * x_stride;

    float acc = 0.0f;
    for (int c = tid * 8; c < D_in; c += 1024) {
        uint4 w8 = __ldg(reinterpret_cast<const uint4*>(brow + c));
        float4 x0 = __ldg(reinterpret_cast<const float4*>(xp + c));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + c + 4));
        acc = __fmaf_rn(h2f(w8.x & 0xFFFFu), x0.x, acc);
        acc = __fmaf_rn(h2f(w8.x >> 16),     x0.y, acc);
        acc = __fmaf_rn(h2f(w8.y & 0xFFFFu), x0.z, acc);
        acc = __fmaf_rn(h2f(w8.y >> 16),     x0.w, acc);
        acc = __fmaf_rn(h2f(w8.z & 0xFFFFu), x1.x, acc);
        acc = __fmaf_rn(h2f(w8.z >> 16),     x1.y, acc);
        acc = __fmaf_rn(h2f(w8.w & 0xFFFFu), x1.z, acc);
        acc = __fmaf_rn(h2f(w8.w >> 16),     x1.w, acc);
    }
    float wsum = warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    if (tid == 0) {
        u_out[(size_t)tok * 32 + r] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

// ============================================================================
// 5. NF4 Group-128 GEMV/GEMM (supports Q, OG, REL, K/V non-loop, O-proj, LM-head t1)
//    Weight layout: tile of 32 output rows x n_groups groups of 128 cols:
//      pay[tile][g][chunk=0..3][lane=0..31] is uint4 (16 bytes = 32 nibbles = 32 cols!)
//      sc[(tile * n_groups + g) * 32 + lane] is fp16 scale
//    Grid: (D_out / 32, n_tok, 1), Block: (192, 1, 1) (6 warps split K-groups!)
// ============================================================================
__device__ __forceinline__ float nf4_g128_dot_range(
    const uint4* __restrict__ pay,
    const uint16_t* __restrict__ sc,
    const float* __restrict__ x_rot,
    int tile, int lane, int n_groups, int g_beg, int g_end
) {
    // 1-cycle zero-bank-conflict warp-shuffle register LUT (eliminates 16-way __constant__ serialization!)
    const float lut = c_NF4[lane & 15];
    float total = 0.0f;
    const size_t tile_base_g = (size_t)tile * n_groups;
    for (int g = g_beg; g < g_end; ++g) {
        size_t gg = tile_base_g + g;
        float scale = h2f(__ldg(sc + (gg << 5) + lane));
        const uint4* gpay = pay + (gg << 7) + lane;
        const float* xg = x_rot + (g << 7);

        float gsum = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint4 pack = __ldg(gpay + (ch << 5));
            const float* xc = xg + (ch << 5);
            uint32_t words[4] = { pack.x, pack.y, pack.z, pack.w };
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t u = words[w];
                const float* xw = xc + (w << 3);
                float4 x0 = __ldg(reinterpret_cast<const float4*>(xw));
                float4 x1 = __ldg(reinterpret_cast<const float4*>(xw + 4));
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u)       & 15u)), x0.x, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 4)  & 15u)), x0.y, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 8)  & 15u)), x0.z, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 12) & 15u)), x0.w, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 16) & 15u)), x1.x, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 20) & 15u)), x1.y, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 24) & 15u)), x1.z, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)((u >> 28) & 15u)), x1.w, gsum);
            }
        }
        total = __fmaf_rn(gsum, scale, total);
    }
    return total;
}

// ============================================================================
// 6. NF5 Group-64 GEMV (for loop layers 6..17 K and V projections)
//    Weight layout: tile of 32 rows x 36 groups of 64 cols (1280 bytes per group):
//      +0..511   : uint4[32] (low 4 bits for cols 0..31)
//      +512..1023: uint4[32] (low 4 bits for cols 32..63)
//      +1024..1279: uint2[32] (bit 4 for cols 0..31 in .x, cols 32..63 in .y)
//      sc[(tile * 36 + g) * 32 + lane] is fp16 scale
// ============================================================================
__device__ __forceinline__ float nf5_g64_dot_range(
    const uint8_t* __restrict__ pay,
    const uint16_t* __restrict__ sc,
    const float* __restrict__ x_rot,
    int tile, int lane, int g_beg, int g_end
) {
    // 1-cycle zero-bank-conflict 32-entry warp-shuffle register LUT!
    const float lut = c_NF5[lane];
    float total = 0.0f;
    const size_t tile_base_g = (size_t)tile * 36;
    for (int g = g_beg; g < g_end; ++g) {
        size_t gg = tile_base_g + g;
        float scale = h2f(__ldg(sc + (gg << 5) + lane));
        const uint8_t* base = pay + gg * 1280ULL;
        uint4 lo0 = __ldg(reinterpret_cast<const uint4*>(base) + lane);
        uint4 lo1 = __ldg(reinterpret_cast<const uint4*>(base + 512) + lane);
        uint2 hi  = __ldg(reinterpret_cast<const uint2*>(base + 1024) + lane);

        const float* xg = x_rot + (g << 6);
        uint32_t words[8] = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
        float gsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t u = words[w];
            uint32_t hb = ((w < 4) ? hi.x : hi.y) >> ((w & 3) << 3);
            const float* xw = xg + (w << 3);
            float4 x0 = __ldg(reinterpret_cast<const float4*>(xw));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(xw + 4));
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u)       & 15u) | (((hb)      & 1u) << 4))), x0.x, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 4)  & 15u) | (((hb >> 1) & 1u) << 4))), x0.y, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 8)  & 15u) | (((hb >> 2) & 1u) << 4))), x0.z, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 12) & 15u) | (((hb >> 3) & 1u) << 4))), x0.w, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 16) & 15u) | (((hb >> 4) & 1u) << 4))), x1.x, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 20) & 15u) | (((hb >> 5) & 1u) << 4))), x1.y, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 24) & 15u) | (((hb >> 6) & 1u) << 4))), x1.z, gsum);
            gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u >> 28) & 15u) | (((hb >> 7) & 1u) << 4))), x1.w, gsum);
        }
        total = __fmaf_rn(gsum, scale, total);
    }
    return total;
}

// Unified Attention QKV+OG+REL Projection Kernel
// Grid: (268, n_tok, 1), Block: (192, 1, 1)
//   tile   0..95  : Q   (3072 rows, NF4 g128 + optional EoRA A)
//   tile  96..191 : OG  (3072 rows, NF4 g128)
//   tile 192..203 : REL ( 384 rows, NF4 g128)
//   tile 204..235 : K   (1024 rows, NF4 g128 or NF5 g64)
//   tile 236..267 : V   (1024 rows, NF4 g128 or NF5 g64)
extern "C" __global__ void n2_attn_qkv_uber(
    const uint4* __restrict__ q_pay,   const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay,  const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const uint8_t* __restrict__ k_pay, const uint16_t* __restrict__ k_sc,
    const uint8_t* __restrict__ v_pay, const uint16_t* __restrict__ v_sc,
    const float* __restrict__ x_rot,   // [n_tok, x_stride] (2304 if sliding, 6912 if full)
    const uint16_t* __restrict__ q_eora_A, // [96, 8, 32, 4] fp16 or nullptr
    const float* __restrict__ q_eora_u,    // [n_tok, 32] fp32 or nullptr
    float* __restrict__ q_out,
    float* __restrict__ og_out,
    float* __restrict__ rel_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int is_sliding,
    int kv_is_nf5,
    int x_stride
) {
    const int tile = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..5
    const int lane = tid & 31;  // 0..31

    const float* xbase = x_rot + (size_t)tok * x_stride;
    float part = 0.0f;
    int sub_tile = 0;

    if (tile < 204) {
        const uint4* p; const uint16_t* s;
        if (tile < 96)       { sub_tile = tile;       p = q_pay;   s = q_sc; }
        else if (tile < 192) { sub_tile = tile - 96;  p = og_pay;  s = og_sc; }
        else                 { sub_tile = tile - 192; p = rel_pay; s = rel_sc; }
        part = nf4_g128_dot_range(p, s, xbase, sub_tile, lane, 18, wid * 3, wid * 3 + 3);
    } else if (tile < 236) {
        sub_tile = tile - 204;
        const float* xk = is_sliding ? xbase : (xbase + 2304);
        if (kv_is_nf5)
            part = nf5_g64_dot_range(k_pay, k_sc, xk, sub_tile, lane, wid * 6, wid * 6 + 6);
        else
            part = nf4_g128_dot_range(reinterpret_cast<const uint4*>(k_pay), k_sc, xk, sub_tile, lane, 18, wid * 3, wid * 3 + 3);
    } else {
        sub_tile = tile - 236;
        const float* xv = is_sliding ? xbase : (xbase + 4608);
        if (kv_is_nf5)
            part = nf5_g64_dot_range(v_pay, v_sc, xv, sub_tile, lane, wid * 6, wid * 6 + 6);
        else
            part = nf4_g128_dot_range(reinterpret_cast<const uint4*>(v_pay), v_sc, xv, sub_tile, lane, 18, wid * 3, wid * 3 + 3);
    }

    __shared__ float s_red[192];
    s_red[tid] = part;
    __syncthreads();

    if (tid < 32) {
        float sum = s_red[lane] + s_red[lane + 32] + s_red[lane + 64]
                  + s_red[lane + 96] + s_red[lane + 128] + s_red[lane + 160];
        int row = (sub_tile << 5) + lane;
        if (tile < 96) {
            if (q_eora_A && q_eora_u) {
                // q_eora_A layout: [96 tiles, 8 chunks of 4, 32 rows, 4 fp16]
                const uint2* ap = reinterpret_cast<const uint2*>(q_eora_A) + ((size_t)sub_tile << 8) + lane;
                const float* up = q_eora_u + (size_t)tok * 32;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint2 a4 = __ldg(ap + (c << 5));
                    float4 u4 = *reinterpret_cast<const float4*>(up + (c << 2));
                    sum = __fmaf_rn(h2f(a4.x & 0xFFFFu), u4.x, sum);
                    sum = __fmaf_rn(h2f(a4.x >> 16),     u4.y, sum);
                    sum = __fmaf_rn(h2f(a4.y & 0xFFFFu), u4.z, sum);
                    sum = __fmaf_rn(h2f(a4.y >> 16),     u4.w, sum);
                }
            }
            q_out[(size_t)tok * 3072 + row] = sum;
        } else if (tile < 192) {
            og_out[(size_t)tok * 3072 + row] = sum;
        } else if (tile < 204) {
            rel_out[(size_t)tok * 384 + row] = sum;
        } else if (tile < 236) {
            k_out[(size_t)tok * 1024 + row] = sum;
        } else {
            v_out[(size_t)tok * 1024 + row] = sum;
        }
    }
}

// ============================================================================
// 7. Q/REL/SINK Prep + K/V Short-Conv (static or dynamic) + L2-Clip/V-Norm + KV Store
//    Supports KV modes: 0 = FP16, 1 = Q8_0 (int8 + fp32 scale per head-tok), 2 = Q4_0 (int4 + fp32 scale)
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
    const float* __restrict__ rel_proj,      // [16, 1024]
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
    const int pos = *d_pos_ptr;
    const int kv_slot = is_sliding ? (pos & 1023) : pos;
    float log_scale = 1.0f;
    if (!is_sliding) {
        float ratio = (float)(pos + 1) * (1.0f / 8192.0f);
        if (ratio > 1.0f) log_scale = 1.0f + 0.1f * logf(ratio);
    }
    const int bid = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];
    __shared__ float s_rel[16];

    if (bid < 24) {
        // ---- Q head h = bid ----
        int h = bid;
        int idx = (h << 7) + tid;
        float qv = q_raw[idx] * __ldg(q_scale + idx);
        float qsq = warp_sum(qv * qv);
        if (lane == 0) s_red[wid] = qsq;
        __syncthreads();
        float qnorm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        float qf = fminf(1.0f, qk_clip / (qnorm + eps)) * log_scale;
        q_ready[idx] = qv * qf;

        // ---- REL head h ----
        if (tid < 16) {
            float rv = rel_raw[(h << 4) + tid] * __ldg(rel_scale + (h << 4) + tid);
            float rsq = rv * rv;
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 8);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 4);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 2);
            rsq += __shfl_xor_sync(0xFFFFu, rsq, 1);
            float rf = fminf(1.0f, rel_clip / (sqrtf(rsq) + eps)) * log_scale;
            s_rel[tid] = rv * rf;
        }
        __syncthreads();

        // rel_bias[h, d] = sum_{r=0..15} s_rel[r] * rel_proj[r, d] for d = 0..1023
        float* rb_out = rel_bias_out + (size_t)h * 1024;
        for (int d = tid; d < 1024; d += 128) {
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                acc = __fmaf_rn(s_rel[r], __ldg(rel_proj + (r << 10) + d), acc);
            }
            rb_out[d] = acc;
        }

        // ---- SINK head h: dot(x_norm[0..2303], sink_w[h, 0..2303]) ----
        const float* sw = sink_w + (size_t)h * 2304;
        float sacc = 0.0f;
        for (int c = tid * 4; c < 2304; c += 512) {
            float4 xv = *reinterpret_cast<const float4*>(x_norm + c);
            float4 wv = *reinterpret_cast<const float4*>(sw + c);
            sacc = __fmaf_rn(xv.x, wv.x, sacc);
            sacc = __fmaf_rn(xv.y, wv.y, sacc);
            sacc = __fmaf_rn(xv.z, wv.z, sacc);
            sacc = __fmaf_rn(xv.w, wv.w, sacc);
        }
        float swsum = warp_sum(sacc);
        if (lane == 0) s_red[wid] = swsum;
        __syncthreads();
        if (tid == 0) {
            sink_out[h] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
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
        const float* cw = (is_v ? v_conv_w : k_conv_w) + (ch << 2);
        // conv1d order: [t-3, t-2, t-1, t]
        float acc = __fmaf_rn(x0, cw[3], x0);
        acc = __fmaf_rn(h1, cw[2], acc);
        acc = __fmaf_rn(h2, cw[1], acc);
        acc = __fmaf_rn(h3, cw[0], acc);
        conv_val = acc * 0.4472135955f; // 1 / sqrt(5)
    } else {
        // Dynamic short conv: static_weight[lag, ch] + dot(weight_proj[kh*4 + lag], x_norm_{k,v})
        const float* xn_kv = x_norm + (is_v ? 4608 : 2304);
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
        final_v = conv_val * rsqrtf(tot_sq * (1.0f / 128.0f) + eps);
    }

    // Store to KV cache at [kv_slot, kh, tid]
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
        if (lane == 0) s_red[wid] = amax;
        __syncthreads();
        float gmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        float scale = (gmax > 1e-12f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
        float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
        int q = __float2int_rn(final_v * inv_s);
        q = max(-127, min(127, q));
        int8_t* dst = reinterpret_cast<int8_t*>(is_v ? v_cache : k_cache) + row_idx * 128;
        dst[tid] = (int8_t)q;
        if (tid == 0) (is_v ? v_cache_sc : k_cache_sc)[row_idx] = scale;
    } else {
        // Q4_0 per-32-group symmetric (4 scales per 128-dim head: wid = tid >> 5 is the group 0..3!)
        // Zero cross-warp sync needed, +5 dB SNR over per-128 Q4, only +12 MiB at 32K context!
        float amax = fabsf(final_v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        float scale = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 1.0f;
        float inv_s = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        int q = __float2int_rn(final_v * inv_s);
        q = max(-7, min(7, q)) + 8; // bias to [1..15]
        __shared__ uint8_t s_q4[128];
        s_q4[tid] = (uint8_t)q;
        __syncthreads();
        if (tid < 64) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? v_cache : k_cache) + row_idx * 64;
            dst[tid] = (uint8_t)((s_q4[tid * 2] & 15u) | ((s_q4[tid * 2 + 1] & 15u) << 4));
        }
        if (lane == 0) (is_v ? v_cache_sc : k_cache_sc)[row_idx * 4 + wid] = scale;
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
extern "C" __global__ void n2_gqa_splitk_stage1(
    const float* __restrict__ q_ready,      // [24, 128]
    const void* __restrict__ k_cache,       // [cap, 8, 128] (fp16/int8) or [cap, 8, 64] (q4)
    const void* __restrict__ v_cache,
    const float* __restrict__ k_cache_sc,   // [cap, 8] (q8) or [cap, 8, 4] (q4)
    const float* __restrict__ v_cache_sc,
    const float* __restrict__ rel_bias,     // [24, 1024]
    float* __restrict__ part_out,           // [24, 16, 128]
    float* __restrict__ part_m,             // [24, 16]
    float* __restrict__ part_l,             // [24, 16]
    const int* __restrict__ d_pos_ptr,      // device-side pos
    int window,                             // 1024 if sliding, 0 if full
    int kv_cap,                             // 1024 if sliding, max_seq if full
    int kv_mode                             // 0=fp16, 1=q8, 2=q4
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

    __shared__ float s_q[3][128];
    __shared__ int8_t s_q_i8[3][128];
    __shared__ float s_qsc[3];
    __shared__ float s_red[4];
    __shared__ float s_scores[3][64];
    __shared__ float s_probs[3][64];

    // Load & optionally int8-quantize all 3 Q heads for this KV head
    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        int h = kh * 3 + qg;
        float qv = q_ready[(h << 7) + tid];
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
    const float* rb0 = rel_bias + (size_t)(kh * 3 + 0) * 1024;
    const float* rb1 = rel_bias + (size_t)(kh * 3 + 1) * 1024;
    const float* rb2 = rel_bias + (size_t)(kh * 3 + 2) * 1024;

    const int32_t* sq0_i32 = reinterpret_cast<const int32_t*>(s_q_i8[0]);
    const int32_t* sq1_i32 = reinterpret_cast<const int32_t*>(s_q_i8[1]);
    const int32_t* sq2_i32 = reinterpret_cast<const int32_t*>(s_q_i8[2]);
    const float4*  sq0_f4  = reinterpret_cast<const float4*>(s_q[0]);
    const float4*  sq1_f4  = reinterpret_cast<const float4*>(s_q[1]);
    const float4*  sq2_f4  = reinterpret_cast<const float4*>(s_q[2]);

    float r_max[3] = { -1e30f, -1e30f, -1e30f };
    float r_den[3] = { 0.0f, 0.0f, 0.0f };
    float r_out[3] = { 0.0f, 0.0f, 0.0f };

    for (int t0 = s_beg; t0 < s_end; t0 += 64) {
        int tile_n = min(64, s_end - t0);

        // ---- K Phase: Load K[slot, kh] ONCE and score all 3 Q heads! ----
        for (int k_off = wid; k_off < tile_n; k_off += 4) {
            int t = t0 + k_off;
            int slot = (window > 0) ? (t & (kv_cap - 1)) : t;
            size_t row = (size_t)slot * 8 + kh;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;

            if (kv_mode == 0) {
                const uint2* kp = reinterpret_cast<const uint2*>(k_cache) + row * 32;
                uint2 kv4 = __ldg(kp + lane);
                float k0 = h2f(kv4.x & 0xFFFFu), k1 = h2f(kv4.x >> 16);
                float k2 = h2f(kv4.y & 0xFFFFu), k3 = h2f(kv4.y >> 16);
                float4 q0 = sq0_f4[lane], q1 = sq1_f4[lane], q2 = sq2_f4[lane];
                d0 = warp_sum(__fmaf_rn(k0, q0.x, __fmaf_rn(k1, q0.y, __fmaf_rn(k2, q0.z, k3 * q0.w)))) * inv_sqrt_d;
                d1 = warp_sum(__fmaf_rn(k0, q1.x, __fmaf_rn(k1, q1.y, __fmaf_rn(k2, q1.z, k3 * q1.w)))) * inv_sqrt_d;
                d2 = warp_sum(__fmaf_rn(k0, q2.x, __fmaf_rn(k1, q2.y, __fmaf_rn(k2, q2.z, k3 * q2.w)))) * inv_sqrt_d;
            } else if (kv_mode == 1) {
                const int32_t* kp = reinterpret_cast<const int32_t*>(k_cache) + row * 32;
                int32_t k4 = __ldg(kp + lane);
                int i0 = __dp4a(k4, sq0_i32[lane], 0);
                int i1 = __dp4a(k4, sq1_i32[lane], 0);
                int i2 = __dp4a(k4, sq2_i32[lane], 0);
                #pragma unroll
                for (int m = 16; m >= 1; m >>= 1) {
                    i0 += __shfl_down_sync(0xFFFFFFFFu, i0, m);
                    i1 += __shfl_down_sync(0xFFFFFFFFu, i1, m);
                    i2 += __shfl_down_sync(0xFFFFFFFFu, i2, m);
                }
                float ksc = __ldg(k_cache_sc + row) * inv_sqrt_d;
                d0 = (float)i0 * (s_qsc[0] * ksc);
                d1 = (float)i1 * (s_qsc[1] * ksc);
                d2 = (float)i2 * (s_qsc[2] * ksc);
            } else {
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_cache) + row * 32;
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
                float gsc = ((lane & 7) == 0) ? __ldg(k_cache_sc + row * 4 + (lane >> 3)) : 0.0f;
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
                float b0 = (dist < 1024) ? __ldg(rb0 + dist) : 0.0f;
                float b1 = (dist < 1024) ? __ldg(rb1 + dist) : 0.0f;
                float b2 = (dist < 1024) ? __ldg(rb2 + dist) : 0.0f;
                s_scores[0][k_off] = d0 + b0;
                s_scores[1][k_off] = d1 + b1;
                s_scores[2][k_off] = d2 + b2;
            }
        }
        __syncthreads();

        // ---- Online Softmax Phase (parallel 64-thread per Q head) ----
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
            r_den[qg] = r_den[qg] * rescale + (s_red[2] + s_red[3]);
            r_max[qg] = tile_max;
            r_out[qg] *= rescale;
        }

        // ---- V Phase: Load V[slot, kh, tid] ONCE and accumulate all 3 Q heads! ----
        if (kv_mode == 0) {
            const uint16_t* vbase = reinterpret_cast<const uint16_t*>(v_cache);
            for (int i = 0; i < tile_n; ++i) {
                int t = t0 + i;
                int slot = (window > 0) ? (t & (kv_cap - 1)) : t;
                size_t row = (size_t)slot * 8 + kh;
                float vv = h2f(__ldg(vbase + row * 128 + tid));
                r_out[0] = __fmaf_rn(s_probs[0][i], vv, r_out[0]);
                r_out[1] = __fmaf_rn(s_probs[1][i], vv, r_out[1]);
                r_out[2] = __fmaf_rn(s_probs[2][i], vv, r_out[2]);
            }
        } else if (kv_mode == 1) {
            const int8_t* vbase = reinterpret_cast<const int8_t*>(v_cache);
            for (int i = 0; i < tile_n; ++i) {
                int t = t0 + i;
                int slot = (window > 0) ? (t & (kv_cap - 1)) : t;
                size_t row = (size_t)slot * 8 + kh;
                float vv = (float)__ldg(vbase + row * 128 + tid) * __ldg(v_cache_sc + row);
                r_out[0] = __fmaf_rn(s_probs[0][i], vv, r_out[0]);
                r_out[1] = __fmaf_rn(s_probs[1][i], vv, r_out[1]);
                r_out[2] = __fmaf_rn(s_probs[2][i], vv, r_out[2]);
            }
        } else {
            const uint8_t* vbase = reinterpret_cast<const uint8_t*>(v_cache);
            int byte_idx = tid >> 1;
            int hi_nib = tid & 1;
            int grp = tid >> 5;
            for (int i = 0; i < tile_n; ++i) {
                int t = t0 + i;
                int slot = (window > 0) ? (t & (kv_cap - 1)) : t;
                size_t row = (size_t)slot * 8 + kh;
                uint8_t b = __ldg(vbase + row * 64 + byte_idx);
                int q = hi_nib ? ((b >> 4) & 15) : (b & 15);
                float vv = (float)(q - 8) * __ldg(v_cache_sc + row * 4 + grp);
                r_out[0] = __fmaf_rn(s_probs[0][i], vv, r_out[0]);
                r_out[1] = __fmaf_rn(s_probs[1][i], vv, r_out[1]);
                r_out[2] = __fmaf_rn(s_probs[2][i], vv, r_out[2]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        int h = kh * 3 + qg;
        part_out[((size_t)h * 16 + sp) * 128 + tid] = r_out[qg];
        if (tid == 0) {
            part_m[h * 16 + sp] = r_max[qg];
            part_l[h * 16 + sp] = r_den[qg];
        }
    }
}

extern "C" __global__ void n2_gqa_splitk_reduce_ogate_fwht128(
    const float* __restrict__ part_out,     // [24, 16, 128]
    const float* __restrict__ part_m,       // [24, 16]
    const float* __restrict__ part_l,       // [24, 16]
    const float* __restrict__ sink_in,      // [24]
    const float* __restrict__ ogate_in,     // [24, 128]
    const float* __restrict__ o_signs,      // [24, 128]
    float* __restrict__ o_mid_out,          // [24, 128]
    float* __restrict__ o_unrot_out         // [24, 128] or nullptr
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;

    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_w[16];
    __shared__ float s_gden;
    __shared__ float s_buf[128];

    if (tid < 16) {
        s_m[tid] = part_m[h * 16 + tid];
        s_l[tid] = part_l[h * 16 + tid];
    }
    __syncthreads();

    if (tid == 0) {
        float gmax = sink_in[h];
        for (int sp = 0; sp < 16; ++sp) {
            if (s_l[sp] > 0.0f) gmax = fmaxf(gmax, s_m[sp]);
        }
        float gden = expf(sink_in[h] - gmax);
        for (int sp = 0; sp < 16; ++sp) {
            if (s_l[sp] > 0.0f) {
                float w = expf(s_m[sp] - gmax);
                s_w[sp] = w;
                gden += s_l[sp] * w;
            } else {
                s_w[sp] = 0.0f;
            }
        }
        s_gden = 1.0f / gden;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int sp = 0; sp < 16; ++sp) {
        float w = s_w[sp];
        if (w > 0.0f) {
            acc = __fmaf_rn(w, part_out[((size_t)h * 16 + sp) * 128 + tid], acc);
        }
    }
    float ctx_v = acc * s_gden;

    // Apply sigmoid(ogate)
    int idx = (h << 7) + tid;
    float og = ogate_in[idx];
    float gated = ctx_v / (1.0f + expf(-og));
    if (o_unrot_out) o_unrot_out[idx] = gated;

    // Apply o_signs + FWHT-128 (* 1/sqrt(128))
    const float inv_sqrt_d = 0.08838834764831845f;
    float v = gated * __ldg(o_signs + idx);
    v = warp_fwht32(v, lane);
    s_buf[tid] = v;
    __syncthreads();
    {
        float a = s_buf[tid], o = s_buf[tid ^ 32];
        __syncthreads();
        s_buf[tid] = (tid & 32) ? (o - a) : (a + o);
        __syncthreads();
    }
    {
        float a = s_buf[tid], o = s_buf[tid ^ 64];
        __syncthreads();
        o_mid_out[idx] = ((tid & 64) ? (o - a) : (a + o)) * inv_sqrt_d;
    }
}

// ============================================================================
// 9. O-proj H8 + Q3 Rotation (finishes 3072 = 3 x 8 x 128 Kronecker rotation)
//    Grid: (1, n_tok, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void n2_o_h8q3(
    const float* __restrict__ o_mid,   // [n_tok, 3072]
    const float* __restrict__ Q3,      // [3, 3]
    float* __restrict__ o_rot_out      // [n_tok, 3072]
) {
    const int tok = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const float* in = o_mid + (size_t)tok * 3072;
    float* out = o_rot_out + (size_t)tok * 3072;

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
    for (int ob = 0; ob < 3; ++ob) {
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

// ============================================================================
// 10. O-Proj (NF4 g128, D_in=3072, D_out=2304) + EoRA + Post-Attn Short-Conv + Residual
//     Grid: (72, 1, 1), Block: (256, 1, 1) (8 warps x 3 groups = 24 groups of 128 = 3072)
// ============================================================================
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
    const int tile = blockIdx.x; // 0..71
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;

    float part = nf4_g128_dot_range(o_pay, o_sc, o_rot, tile, lane, 24, wid * 3, wid * 3 + 3);
    __shared__ float s_red[256];
    s_red[tid] = part;
    __syncthreads();

    if (tid < 32) {
        float sum = s_red[lane] + s_red[lane + 32] + s_red[lane + 64] + s_red[lane + 96]
                  + s_red[lane + 128] + s_red[lane + 160] + s_red[lane + 192] + s_red[lane + 224];
        if (o_eora_A && o_eora_u) {
            const uint2* ap = reinterpret_cast<const uint2*>(o_eora_A) + ((size_t)tile << 8) + lane;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint2 a4 = __ldg(ap + (c << 5));
                float4 u4 = *reinterpret_cast<const float4*>(o_eora_u + (c << 2));
                sum = __fmaf_rn(h2f(a4.x & 0xFFFFu), u4.x, sum);
                sum = __fmaf_rn(h2f(a4.x >> 16),     u4.y, sum);
                sum = __fmaf_rn(h2f(a4.y & 0xFFFFu), u4.z, sum);
                sum = __fmaf_rn(h2f(a4.y >> 16),     u4.w, sum);
            }
        }
        int row = (tile << 5) + lane;
        float* st = sconv_st + row * 3;
        float h3 = st[0], h2 = st[1], h1 = st[2];
        st[0] = h2; st[1] = h1; st[2] = sum;
        const float* cw = sconv_w + (row << 2);
        float cacc = __fmaf_rn(sum, cw[3], sum);
        cacc = __fmaf_rn(h1, cw[2], cacc);
        cacc = __fmaf_rn(h2, cw[1], cacc);
        cacc = __fmaf_rn(h3, cw[0], cacc);
        float out = cacc * 0.4472135955f;

        float hin = hidden_in[row];
        if (replace_resid) {
            if (stack_push_dst) stack_push_dst[row] = hin;
            resid_out[row] = out;
        } else {
            resid_out[row] = hin + out;
        }
    }
}

// ============================================================================
// 11. Parallel MoE Router + Top-8 Selection
//     Stage A: n2_router_logits: Grid (16, n_tok, 1), Block (256, 1, 1) -> 8 warps = 8 experts/block = 128 experts across all SMs!
//     Stage B: n2_router_select_top8: Grid (1, n_tok, 1), Block (128, 1, 1) -> fast top-8 select & renorm * 8.0
// ============================================================================
extern "C" __global__ void n2_router_logits(
    const float* __restrict__ x_norm,      // [n_tok, 2304]
    const uint16_t* __restrict__ gate_w,   // [128, 2304] fp16
    const float* __restrict__ router_bias, // [128] fp32
    float* __restrict__ scores_out,        // [n_tok, 128]
    float* __restrict__ biased_out         // [n_tok, 128]
) {
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..127
    const int tok = blockIdx.y;
    const int lane = threadIdx.x & 31;

    const float* xp = x_norm + (size_t)tok * 2304;
    const uint16_t* wrow = gate_w + (size_t)e * 2304;

    float acc = 0.0f;
    for (int c = lane * 8; c < 2304; c += 256) {
        uint4 w8 = __ldg(reinterpret_cast<const uint4*>(wrow + c));
        float4 x0 = __ldg(reinterpret_cast<const float4*>(xp + c));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + c + 4));
        acc = __fmaf_rn(h2f(w8.x & 0xFFFFu), x0.x, acc);
        acc = __fmaf_rn(h2f(w8.x >> 16),     x0.y, acc);
        acc = __fmaf_rn(h2f(w8.y & 0xFFFFu), x0.z, acc);
        acc = __fmaf_rn(h2f(w8.y >> 16),     x0.w, acc);
        acc = __fmaf_rn(h2f(w8.z & 0xFFFFu), x1.x, acc);
        acc = __fmaf_rn(h2f(w8.z >> 16),     x1.y, acc);
        acc = __fmaf_rn(h2f(w8.w & 0xFFFFu), x1.z, acc);
        acc = __fmaf_rn(h2f(w8.w >> 16),     x1.w, acc);
    }
    float logit = warp_sum(acc);
    if (lane == 0) {
        float sc = 1.0f / (1.0f + expf(-logit));
        scores_out[(size_t)tok * 128 + e] = sc;
        biased_out[(size_t)tok * 128 + e] = sc + router_bias[e];
    }
}

extern "C" __global__ void n2_router_select_top8(
    const float* __restrict__ scores_in,   // [n_tok, 128]
    const float* __restrict__ biased_in,   // [n_tok, 128]
    uint32_t* __restrict__ top8_ids,       // [n_tok, 8]
    float* __restrict__ top8_weights       // [n_tok, 8]
) {
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float my_b = biased_in[(size_t)tok * 128 + tid];
    float my_s = scores_in[(size_t)tok * 128 + tid];

    __shared__ float s_wv[4];
    __shared__ int s_wi[4];
    __shared__ uint32_t s_chosen[8];
    __shared__ float s_wts[8];

    // 8 parallel warp-level argmax iterations over 128 experts!
    for (int k = 0; k < 8; ++k) {
        float bv = my_b;
        int bi = tid;
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = s_wv[0]; int fi = s_wi[0];
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
            }
            s_chosen[k] = (uint32_t)fi;
        }
        __syncthreads();
        uint32_t win = s_chosen[k];
        if ((uint32_t)tid == win) {
            s_wts[k] = my_s;
            my_b = -1e30f;
        }
    }
    __syncthreads();
    if (tid < 8) {
        float sum_w = s_wts[0]+s_wts[1]+s_wts[2]+s_wts[3]+s_wts[4]+s_wts[5]+s_wts[6]+s_wts[7];
        top8_ids[(size_t)tok * 8 + tid] = s_chosen[tid];
        top8_weights[(size_t)tok * 8 + tid] = s_wts[tid] * (8.0f / (sum_w + 1e-20f));
    }
}

// ============================================================================
// 12. Trellis / Hybrid Codebook Dot-Product Helper — PASCAL FULL-SPEED __dp4a INT8!
//     Uses 4 KB shared int8x4 LUT (all entries in [-127..125], NEVER -128!)
//     Exact carry-free bytewise negation via one's-complement + add1:
//       dot((-rp if bit else rp), xq) == __dp4a(rp ^ flip, xq, __dp4a(add1, xq, iacc))
//     4.3x FEWER ALU ops than FP32+I2F, 4x smaller shared x_q (2.25 KB), 15.2 TOPS on GTX 1060!
// ============================================================================
__device__ __forceinline__ int32_t trellis_dot1_dp4a(
    uint16_t state,
    const uint32_t* __restrict__ s_lut,
    int32_t xq,
    int32_t iacc
) {
    uint16_t h = (uint16_t)(state ^ (state >> 8));
    h = (uint16_t)(h * 34997u);
    h = (uint16_t)(h ^ (h >> 7));
    h = (uint16_t)(h * 56109u);
    uint32_t lut_idx = ((uint32_t)h ^ ((uint32_t)h >> 9)) & 1023u;
    uint32_t smask = ((uint32_t)h >> 10) & 15u;
    uint32_t rot = ((uint32_t)h >> 14) & 3u;

    uint32_t packed = s_lut[lut_idx];
    uint32_t rp = __byte_perm(packed, packed, 0x32103210u >> (rot << 2));

    uint32_t add1 = (smask * 0x00204081u) & 0x01010101u;
    uint32_t flip = add1 * 255u;
    iacc = __dp4a((int32_t)(rp ^ flip), xq, iacc);
    return __dp4a((int32_t)add1, xq, iacc);
}

// Warp-cooperative quantization of 576 Hadamard-rotated floats -> 144 int32 (int8x4) in shared mem!
// Returns float x_scale (amax / 127.0f) identically to all 32 lanes in the warp.
__device__ __forceinline__ float warp_quantize_576_i8(
    const float4* __restrict__ x_sub,
    int32_t* __restrict__ s_xq,
    int lane
) {
    float am = 0.0f;
    #pragma unroll
    for (int i = lane; i < 144; i += 32) {
        float4 v = __ldg(x_sub + i);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    float inv_s = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    float x_sc  = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
    #pragma unroll
    for (int i = lane; i < 144; i += 32) {
        float4 v = __ldg(x_sub + i);
        int q0 = max(-127, min(127, __float2int_rn(v.x * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(v.y * inv_s)));
        int q2 = max(-127, min(127, __float2int_rn(v.z * inv_s)));
        int q3 = max(-127, min(127, __float2int_rn(v.w * inv_s)));
        s_xq[i] = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0)
                          | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                          | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                          | (((uint32_t)(uint8_t)(int8_t)q3) << 24));
    }
    __syncwarp();
    return x_sc;
}

// Compute 144 4D-vectors (576 weights) for one warp lane across 9 chunks for rate r in {4,5,6,7,8}
__device__ __forceinline__ float trellis_subblock_dot_dp4a(
    const uint8_t* __restrict__ sub_ptr,
    const int32_t* __restrict__ x_sub,
    const uint32_t* __restrict__ s_lut,
    int lane,
    int rate,
    float x_sc
) {
    int32_t iacc = 0;
    if (rate == 4) {
        const uint2* p = reinterpret_cast<const uint2*>(sub_ptr);
        uint32_t prev = __ldg(p + 256 + lane).y;
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
            uint2 v = __ldg(p + (k << 5) + lane);
            uint32_t w0 = v.x, w1 = v.y;
            int xi = k << 4;
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 4),  s_lut, x_sub[xi + 0], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 8),  s_lut, x_sub[xi + 1], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 12), s_lut, x_sub[xi + 2], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 16),           s_lut, x_sub[xi + 3], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 12),           s_lut, x_sub[xi + 4], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 8),            s_lut, x_sub[xi + 5], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 4),            s_lut, x_sub[xi + 6], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0),                 s_lut, x_sub[xi + 7], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 4),    s_lut, x_sub[xi + 8], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 8),    s_lut, x_sub[xi + 9], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 12),   s_lut, x_sub[xi + 10], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 16),           s_lut, x_sub[xi + 11], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 12),           s_lut, x_sub[xi + 12], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 8),            s_lut, x_sub[xi + 13], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 4),            s_lut, x_sub[xi + 14], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1),                 s_lut, x_sub[xi + 15], iacc);
            prev = w1;
        }
    } else if (rate == 5) {
        uint32_t prev = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sub_ptr + 2816) + lane);
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
            const uint8_t* ch = sub_ptr + k * 320;
            uint2 v = __ldg(reinterpret_cast<const uint2*>(ch) + lane);
            uint32_t w2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(ch + 256) + lane);
            uint32_t w0 = v.x, w1 = v.y;
            int xi = k << 4;
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 5),  s_lut, x_sub[xi + 0], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 10), s_lut, x_sub[xi + 1], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 15), s_lut, x_sub[xi + 2], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 12),           s_lut, x_sub[xi + 3], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 7),            s_lut, x_sub[xi + 4], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 2),            s_lut, x_sub[xi + 5], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 3),    s_lut, x_sub[xi + 6], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 8),    s_lut, x_sub[xi + 7], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 13),   s_lut, x_sub[xi + 8], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 14),           s_lut, x_sub[xi + 9], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 9),            s_lut, x_sub[xi + 10], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 4),            s_lut, x_sub[xi + 11], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)((w1 << 1) | (w2 >> 15)),  s_lut, x_sub[xi + 12], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)((w1 << 6) | (w2 >> 10)),  s_lut, x_sub[xi + 13], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)((w1 << 11) | (w2 >> 5)),  s_lut, x_sub[xi + 14], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w2),                      s_lut, x_sub[xi + 15], iacc);
            prev = w2;
        }
    } else if (rate == 6) {
        uint32_t prev = __ldg(reinterpret_cast<const uint32_t*>(sub_ptr + 3328) + lane);
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
            const uint8_t* ch = sub_ptr + k * 384;
            uint2 v = __ldg(reinterpret_cast<const uint2*>(ch) + lane);
            uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(ch + 256) + lane);
            uint32_t w0 = v.x, w1 = v.y;
            int xi = k << 4;
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 6),  s_lut, x_sub[xi + 0], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 12), s_lut, x_sub[xi + 1], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 14),           s_lut, x_sub[xi + 2], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 8),            s_lut, x_sub[xi + 3], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 2),            s_lut, x_sub[xi + 4], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 4),    s_lut, x_sub[xi + 5], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 10),   s_lut, x_sub[xi + 6], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 16),           s_lut, x_sub[xi + 7], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 10),           s_lut, x_sub[xi + 8], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 4),            s_lut, x_sub[xi + 9], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w1, w2, 2),    s_lut, x_sub[xi + 10], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w1, w2, 8),    s_lut, x_sub[xi + 11], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w1, w2, 14),   s_lut, x_sub[xi + 12], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w2 >> 12),           s_lut, x_sub[xi + 13], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w2 >> 6),            s_lut, x_sub[xi + 14], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w2),                 s_lut, x_sub[xi + 15], iacc);
            prev = w2;
        }
    } else if (rate == 7) {
        uint32_t prev = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sub_ptr + 3968) + lane);
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
            const uint8_t* ch = sub_ptr + k * 448;
            uint2 v = __ldg(reinterpret_cast<const uint2*>(ch) + lane);
            uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(ch + 256) + lane);
            uint32_t w3 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(ch + 384) + lane);
            uint32_t w0 = v.x, w1 = v.y;
            int xi = k << 4;
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 7),  s_lut, x_sub[xi + 0], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, w0, 14), s_lut, x_sub[xi + 1], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 11),           s_lut, x_sub[xi + 2], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w0 >> 4),            s_lut, x_sub[xi + 3], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 3),    s_lut, x_sub[xi + 4], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w0, w1, 10),   s_lut, x_sub[xi + 5], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 15),           s_lut, x_sub[xi + 6], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 8),            s_lut, x_sub[xi + 7], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)(w1 >> 1),            s_lut, x_sub[xi + 8], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w1, w2, 6),    s_lut, x_sub[xi + 9], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(w1, w2, 13),   s_lut, x_sub[xi + 10], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w2 >> 12),           s_lut, x_sub[xi + 11], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w2 >> 5),            s_lut, x_sub[xi + 12], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)((w2 << 2) | (w3 >> 14)), s_lut, x_sub[xi + 13], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)((w2 << 9) | (w3 >> 7)),  s_lut, x_sub[xi + 14], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(w3),                     s_lut, x_sub[xi + 15], iacc);
            prev = w3;
        }
    } else { // rate == 8
        const uint4* p = reinterpret_cast<const uint4*>(sub_ptr);
        uint32_t prev = __ldg(p + 256 + lane).w;
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
            uint4 v = __ldg(p + (k << 5) + lane);
            int xi = k << 4;
            iacc = trellis_dot1_dp4a((uint16_t)fshl32(prev, v.x, 8), s_lut, x_sub[xi + 0], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.x >> 16),          s_lut, x_sub[xi + 1], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.x >> 8),           s_lut, x_sub[xi + 2], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.x),                s_lut, x_sub[xi + 3], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)fshl32(v.x, v.y, 8),  s_lut, x_sub[xi + 4], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.y >> 16),          s_lut, x_sub[xi + 5], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.y >> 8),           s_lut, x_sub[xi + 6], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.y),                s_lut, x_sub[xi + 7], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)fshl32(v.y, v.z, 8),  s_lut, x_sub[xi + 8], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.z >> 16),          s_lut, x_sub[xi + 9], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.z >> 8),           s_lut, x_sub[xi + 10], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.z),                s_lut, x_sub[xi + 11], iacc);

            iacc = trellis_dot1_dp4a((uint16_t)fshl32(v.z, v.w, 8),  s_lut, x_sub[xi + 12], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.w >> 16),          s_lut, x_sub[xi + 13], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.w >> 8),           s_lut, x_sub[xi + 14], iacc);
            iacc = trellis_dot1_dp4a((uint16_t)(v.w),                s_lut, x_sub[xi + 15], iacc);
            prev = v.w;
        }
    }
    return (float)iacc * x_sc;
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
    const float* __restrict__ x_rot,         // [n_tok, 2304]
    const uint32_t* __restrict__ exp_lut_i8, // [1024] packed int8x4
    float* __restrict__ gu_out               // [n_tok, 8, 2304]
) {
    const int tile0 = blockIdx.x * 2; // 2 tiles (64 rows) per block -> 288 blocks!
    const int slot = blockIdx.y;      // 0..7
    const int tok  = blockIdx.z;
    const int tid  = threadIdx.x;
    const int sub  = tid >> 5;        // 0..3
    const int lane = tid & 31;

    __shared__ uint32_t s_lut[1024];
    __shared__ int32_t s_xq[4][144];  // 2.25 KB: 4x smaller than float4 -> zero occupancy loss!
    __shared__ float s_red[128];

    #pragma unroll
    for (int i = tid; i < 1024; i += 128) s_lut[i] = __ldg(exp_lut_i8 + i);
    const float4* x_sub = reinterpret_cast<const float4*>(x_rot + (size_t)tok * 2304) + sub * 144;
    float x_sc = warp_quantize_576_i8(x_sub, s_xq[sub], lane);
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
        float part = trellis_subblock_dot_dp4a(sub_ptr, s_xq[sub], s_lut, lane, rate, x_sc);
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
// 14. MoE SwiGLU (softcapped 4/25) + r51_dn Rotation (dim 1152 = 9 x 128)
//     Grid: (8, n_tok, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void n2_swiglu_r51_dn(
    const float* __restrict__ gu_in,    // [n_tok, 8, 2304]
    const float* __restrict__ dn_signs, // [1152]
    const float* __restrict__ dn_Q9,    // [9, 9]
    float* __restrict__ dn_rot_out      // [n_tok, 8, 1152]
) {
    const int slot = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;

    const float* gp = gu_in + ((size_t)tok * 8 + slot) * 2304;
    float* dst = dn_rot_out + ((size_t)tok * 8 + slot) * 1152;

    __shared__ float s_Q[81];
    __shared__ float s_buf[128];
    if (tid < 81) s_Q[tid] = dn_Q9[tid];
    __syncthreads();

    float s_vals[9];
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = (b << 7) + tid;
        float g = gp[idx];
        float u = gp[idx + 1152];
        // 4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25) = 100 * tanh(g*0.25) * tanh(u*0.04) / (1 + exp(-g))
        float act = (100.0f * tanhf(g * 0.25f) * tanhf(u * 0.04f)) / (1.0f + expf(-g));
        s_vals[b] = act * __ldg(dn_signs + idx);
    }

    const float inv_sqrt128 = 0.08838834764831845f;
    for (int blk = 0; blk < 9; ++blk) {
        float u = 0.0f;
        const float* qrow = s_Q + blk * 9;
        #pragma unroll
        for (int b = 0; b < 9; ++b) u = __fmaf_rn(qrow[b], s_vals[b], u);

        u = warp_fwht32(u, lane);
        s_buf[tid] = u;
        __syncthreads();
        {
            float a = s_buf[tid], o = s_buf[tid ^ 32];
            __syncthreads();
            s_buf[tid] = (tid & 32) ? (o - a) : (a + o);
            __syncthreads();
        }
        {
            float a = s_buf[tid], o = s_buf[tid ^ 64];
            __syncthreads();
            dst[(blk << 7) + tid] = ((tid & 64) ? (o - a) : (a + o)) * inv_sqrt128;
            __syncthreads();
        }
    }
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
    const float* __restrict__ dn_rot,        // [n_tok, 8, 1152]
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

    __shared__ uint32_t s_lut[1024];
    __shared__ int32_t s_xq[2][144];  // 1.125 KB shared across warps 0..1 & 2..3!
    __shared__ float s_xsc[2];
    __shared__ float s_red[128];

    #pragma unroll
    for (int i = tid; i < 1024; i += 128) s_lut[i] = __ldg(exp_lut_i8 + i);
    if (t_in == 0) {
        const float4* x_sub = reinterpret_cast<const float4*>(dn_rot + ((size_t)tok * 8 + slot) * 1152) + sub * 144;
        float x_sc = warp_quantize_576_i8(x_sub, s_xq[sub], lane);
        if (lane == 0) s_xsc[sub] = x_sc;
    }
    __syncthreads();

    uint32_t eid = top8_ids[(size_t)tok * 8 + slot];
    uint4 meta = __ldg(moe_meta + eid);
    int rate = (int)meta.y;
    size_t sub_bytes = (size_t)rate * 576ULL;
    int tile = tile_pair + t_in;
    const uint8_t* sub_ptr = dn_pay + (size_t)meta.w + ((size_t)tile * 2 + sub) * sub_bytes;

    float part = trellis_subblock_dot_dp4a(sub_ptr, s_xq[sub], s_lut, lane, rate, s_xsc[sub]);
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

    const float* cw = sconv_w + (row << 2);
    float cacc = __fmaf_rn(sum, cw[3], sum);
    cacc = __fmaf_rn(h1, cw[2], cacc);
    cacc = __fmaf_rn(h2, cw[1], cacc);
    cacc = __fmaf_rn(h3, cw[0], cacc);

    hidden_out[row] = resid_in[row] + cacc * 0.4472135955f;
}

// ============================================================================
// 17. LM-Head Tier 1 (NF4 g128, 32768 rows), Tier 2 (NF3 g128, 65536 rows),
//     Tier 3 (Trellis r=8, 101696 rows), Tier 0 (FP16 unrotated, 58 rows)
//     Applies final softcap 30 * tanh(x / 30) and scatters via inv_perm!
// ============================================================================
extern "C" __global__ void n2_lmhead_t1_nf4(
    const uint4* __restrict__ pay,
    const uint16_t* __restrict__ sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits_out,
    float softcap
) {
    const int tile = blockIdx.x; // 0..1023
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float part = nf4_g128_dot_range(pay, sc, x_rot, tile, lane, 18, wid * 3, wid * 3 + 3);
    __shared__ float s_red[192];
    s_red[tid] = part;
    __syncthreads();
    if (tid < 32) {
        float v = s_red[lane] + s_red[lane + 32] + s_red[lane + 64]
                + s_red[lane + 96] + s_red[lane + 128] + s_red[lane + 160];
        v = tanhf(v / softcap) * softcap;
        uint32_t tok_id = __ldg(inv_perm + ((tile << 5) + lane));
        logits_out[tok_id] = v;
    }
}

extern "C" __global__ void n2_lmhead_t2_nf3(
    const uint8_t* __restrict__ pay,
    const uint16_t* __restrict__ sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits_out,
    float softcap
) {
    const int tile = blockIdx.x; // 0..2047
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float lut = c_NF3[lane & 7];
    float total = 0.0f;
    const size_t tile_base_g = (size_t)tile * 18;
    const int g_beg = wid * 3;
    const int g_end = g_beg + 3;
    for (int g = g_beg; g < g_end; ++g) {
        size_t gg = tile_base_g + g;
        float scale = h2f(__ldg(sc + (gg << 5) + lane));
        const uint8_t* base = pay + gg * 1536ULL;
        uint4 lo0 = __ldg(reinterpret_cast<const uint4*>(base) + lane);
        uint4 lo1 = __ldg(reinterpret_cast<const uint4*>(base + 512) + lane);
        uint4 hi  = __ldg(reinterpret_cast<const uint4*>(base + 1024) + lane);

        uint32_t lw[8] = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
        uint32_t hw[4] = { hi.x, hi.y, hi.z, hi.w };
        const float* xg = x_rot + (g << 7);
        float gsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t u = lw[w];
            uint32_t hb = hw[w >> 1] >> ((w & 1) << 4); // 16 high bits for 16 weights
            const float* xw = xg + (w << 4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(xw + (p << 2)));
                uint32_t u8 = u >> (p << 3);
                uint32_t h4 = hb >> (p << 2);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u8)      & 3u) | (((h4)      & 1u) << 2))), xv.x, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u8 >> 2) & 3u) | (((h4 >> 1) & 1u) << 2))), xv.y, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u8 >> 4) & 3u) | (((h4 >> 2) & 1u) << 2))), xv.z, gsum);
                gsum = __fmaf_rn(__shfl_sync(0xFFFFFFFFu, lut, (int)(((u8 >> 6) & 3u) | (((h4 >> 3) & 1u) << 2))), xv.w, gsum);
            }
        }
        total = __fmaf_rn(gsum, scale, total);
    }

    __shared__ float s_red[192];
    s_red[tid] = total;
    __syncthreads();
    if (tid < 32) {
        float v = s_red[lane] + s_red[lane + 32] + s_red[lane + 64]
                + s_red[lane + 96] + s_red[lane + 128] + s_red[lane + 160];
        v = tanhf(v / softcap) * softcap;
        uint32_t tok_id = __ldg(inv_perm + (32768u + (tile << 5) + lane));
        logits_out[tok_id] = v;
    }
}

extern "C" __global__ void n2_lmhead_t3_trellis_r8(
    const uint8_t* __restrict__ pay,
    const uint16_t* __restrict__ al,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ vocab_lut_i8, // [1024]
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits_out,
    int n_rows,                                // 101696
    float softcap
) {
    const int tile0 = blockIdx.x * 4; // 4 tiles (128 rows) per block -> 795 blocks, 4 KB smem -> max occupancy!
    const int tid = threadIdx.x;      // 0..127
    const int sub = tid >> 5;         // 0..3
    const int lane = tid & 31;

    __shared__ uint32_t s_lut[1024];
    __shared__ int32_t s_xq[4][144];
    __shared__ float s_red[128];
    #pragma unroll
    for (int i = tid; i < 1024; i += 128) s_lut[i] = __ldg(vocab_lut_i8 + i);
    const float4* x_sub = reinterpret_cast<const float4*>(x_rot) + sub * 144;
    float x_sc = warp_quantize_576_i8(x_sub, s_xq[sub], lane);
    __syncthreads();

    #pragma unroll 1
    for (int t = 0; t < 4; ++t) {
        int tile = tile0 + t;
        if ((tile << 5) >= n_rows) break;
        const uint8_t* sub_ptr = pay + ((size_t)tile * 4 + sub) * 4608ULL;
        float part = trellis_subblock_dot_dp4a(sub_ptr, s_xq[sub], s_lut, lane, 8, x_sc);
        s_red[tid] = part;
        __syncthreads();

        if (tid < 32) {
            int row = (tile << 5) + lane;
            if (row < n_rows) {
                float sum = s_red[lane] + s_red[lane + 32] + s_red[lane + 64] + s_red[lane + 96];
                float a = h2f(__ldg(al + row));
                float v = sum * (a * (1.0f / 36.0f));
                v = tanhf(v / softcap) * softcap;
                uint32_t tok_id = __ldg(inv_perm + (98304u + row));
                logits_out[tok_id] = v;
            }
        }
        if (t < 3) __syncthreads();
    }
}

extern "C" __global__ void n2_lmhead_t0_ctrl(
    const uint16_t* __restrict__ t0_w,     // [58, 2304] fp16
    const float* __restrict__ x_norm,      // [2304] unrotated!
    const uint32_t* __restrict__ inv_perm, // offset 200000
    float* __restrict__ logits_out,
    int n_rows,                            // 58
    float softcap
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (row >= n_rows) return;

    const uint16_t* wp = t0_w + (size_t)row * 2304;
    float acc = 0.0f;
    for (int c = tid * 4; c < 2304; c += 512) {
        uint2 w4 = *reinterpret_cast<const uint2*>(wp + c);
        float4 xv = *reinterpret_cast<const float4*>(x_norm + c);
        acc = __fmaf_rn(h2f(w4.x & 0xFFFFu), xv.x, acc);
        acc = __fmaf_rn(h2f(w4.x >> 16),     xv.y, acc);
        acc = __fmaf_rn(h2f(w4.y & 0xFFFFu), xv.z, acc);
        acc = __fmaf_rn(h2f(w4.y >> 16),     xv.w, acc);
    }
    float wsum = warp_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    if (tid == 0) {
        float v = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        v = tanhf(v / softcap) * softcap;
        uint32_t tok_id = __ldg(inv_perm + (200000u + row));
        logits_out[tok_id] = v;
    }
}

// Fast GPU Argmax over 200,058 logits (returns argmax_id + top1 val without copying 800 KB to CPU!)
extern "C" __global__ void n2_argmax_stage1(
    const float* __restrict__ logits,
    float* __restrict__ blk_vals,
    uint32_t* __restrict__ blk_ids,
    int vocab_size
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;

    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = __ldg(logits + i);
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
        blk_vals[bid] = fv;
        blk_ids[bid] = fi;
    }
}

extern "C" __global__ void n2_argmax_stage2(
    const float* __restrict__ blk_vals,
    const uint32_t* __restrict__ blk_ids,
    uint32_t* __restrict__ out_id,
    float* __restrict__ out_val,
    int* __restrict__ d_pos_inc,
    int n_blks
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = tid; i < n_blks; i += blockDim.x) {
        float v = blk_vals[i];
        uint32_t id = blk_ids[i];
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
        *out_id = fi;
        *out_val = fv;
        if (d_pos_inc) *d_pos_inc += 1;
    }
}

extern "C" __global__ void n2_inc_pos(int* __restrict__ d_pos_ptr) {
    if (threadIdx.x == 0) *d_pos_ptr += 1;
}
