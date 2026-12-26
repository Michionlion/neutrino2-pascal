// Kernels of the picture encoder (see n2_vision.h). Activations are FP32, weights BF16 as in the file.
#include "n2_launch.h"
#ifdef __HIP__
#include "polaris_device.h"
#endif
typedef unsigned short bf16;
#define DEV __device__ __forceinline__

DEV float f32(unsigned x) { return __uint_as_float(x << 16); }
DEV float warp_sum_all(float v) {
    for (int o = 16; o; o >>= 1) v = v + __shfl_xor_sync(~0u, v, o);
    return v;
}

// out[m, n] = X[m, :] . W[n, :] + bias[n] for M rows of X and N rows of W, optionally followed by GELU. With add, it is multiplied by gamma[n]
// and added to what is in out. bias and gamma may be 0. A block computes BM x BN results, a thread RM x RN of them, reading BK values of K at a time.
template<int RM, int RN, int BM, int BN, int BK>
DEV void linear(const float* __restrict__ X, const bf16* __restrict__ W, const bf16* __restrict__ bias, const bf16* __restrict__ gamma,
                float* __restrict__ out, int M, int N, int K, int ldo, int gelu, int add) {
    constexpr int WS = BN + 1, THREADS = BM / RM * (BN / RN), LANES = BN / RN;
    __shared__ float xs[BM * BK], ws[BK * WS];                      // [row, k] and [k, row of W]; WS keeps the lanes of a warp on different banks
    const int tid = threadIdx.x, tn = tid % LANES, tm = tid / LANES * RM;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll 1
        for (int i = tid; i < BM * BK; i += THREADS) {              // a warp loads 32 consecutive values of a row
            const int m = m0 + i / BK, k = k0 + i % BK;
            xs[i] = m < M && k < K ? X[(size_t)m * K + k] : 0.0f;
        }
#pragma unroll 1
        for (int i = tid; i < BN * BK / 2; i += THREADS) {          // and here 16 pairs of two rows
            const int r = i / (BK / 2), n = n0 + r, k = i % (BK / 2) * 2;
            unsigned w = 0;
            if (n < N && k0 + k < K) w = *(const unsigned*)(W + (size_t)n * K + k0 + k);
            ws[k * WS + r] = f32(w & 0xffff);
            ws[(k + 1) * WS + r] = f32(w >> 16);
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < BK; ++k) {
            float a[RM], b[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) a[i] = xs[(tm + i) * BK + k];
#pragma unroll
            for (int j = 0; j < RN; ++j) b[j] = ws[k * WS + tn + j * LANES];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < RN; ++j) {
        const int n = n0 + tn + j * LANES;
        if (n >= N) break;
        const float b = bias ? f32(bias[n]) : 0.0f, g = gamma ? f32(gamma[n]) : 1.0f;
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            if (m0 + tm + i >= M) break;
            float v = acc[i][j] + b;
            if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
            float* o = out + (size_t)(m0 + tm + i) * ldo + n;
            *o = add ? __fmaf_rn(g, v, *o) : v;
        }
    }
}
extern "C" __global__ void N2_LAUNCH_BOUNDS(256) n2v_linear(const float* X, const bf16* W, const bf16* bias, const bf16* gamma, float* out,
                                                              int M, int N, int K, int ldo, int gelu, int add) {
    linear<8, 4, 64, 128, 32>(X, W, bias, gamma, out, M, N, K, ldo, gelu, add);
}

// Layer norm of rows of 1,024 values, one block per row. out may be x.
extern "C" __global__ void N2_LAUNCH_BOUNDS(256) n2v_norm(const float* x, const bf16* w, const bf16* b, float* out) {
    __shared__ float part[8];
    const int tid = threadIdx.x;
    const size_t row = (size_t)blockIdx.x * 1024;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x[row + tid + i * 256];
    auto total = [&](float s) {
        s = warp_sum_all(s);
        __syncthreads();
        if (tid % 32 == 0) part[tid / 32] = s;
        __syncthreads();
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t = t + part[i];
        return t;
    };
    const float mean = total(v[0] + v[1] + v[2] + v[3]) * (1.0f / 1024);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] - mean;
    const float var = total(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) * (1.0f / 1024);
    const float inv = 1.0f / sqrtf(var + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[row + tid + i * 256] = v[i] * inv * f32(w[tid + i * 256]) + f32(b[tid + i * 256]);
}

// Turn the 512 pairs of each row by the patch's place: at[row] = x | y << 16, turn[place][f] = (cos, sin). The first half of a head's 32 pairs
// follows x, the second y.
extern "C" __global__ void N2_LAUNCH_BOUNDS(256) n2v_rope(float2* v, const unsigned* at, const float2* turn) {
    const unsigned p = at[blockIdx.x];
#pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const int place = i & 16 ? p >> 16 : p & 0xffff;
        const float2 t = turn[place * 16 + (i & 15)];
        float2* o = v + (size_t)blockIdx.x * 512 + i;
        const float2 a = *o;
        *o = make_float2(a.x * t.x - a.y * t.y, a.y * t.x + a.x * t.y);
    }
}

// Attention of T queries over all S keys, every head (64 of the 1,024 values of a row) on its own. A block has one head and 64 queries, and reads
// 32 keys at a time. The softmax is kept relative to the largest score so far.
extern "C" __global__ void N2_LAUNCH_BOUNDS(128, 3) n2v_attention(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                                                 float* __restrict__ out, int T, int S) {
    constexpr int D = 64, NQ = 64, NK = 32;
    __shared__ float qs[D * (NQ + 1)];      // [dim, query]
    __shared__ float ks[D * (NK + 1)];      // [dim, key], then the values as [key, dim]
    __shared__ float ps[NK * (NQ + 1)];     // [key, query]
    const int tid = threadIdx.x, tk = tid % 8, tq = tid / 8 * 4;     // 4 queries, and every eighth key or dimension
    const int head = blockIdx.x * D, q0 = blockIdx.y * NQ;
#pragma unroll 1
    for (int i = tid; i < D * NQ; i += 128) {
        const int q = i / D, d = i % D;
        qs[d * (NQ + 1) + q] = q0 + q < T ? Q[(size_t)(q0 + q) * 1024 + head + d] : 0.0f;
    }
    float acc[4][8], top[4], sum[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        top[i] = -1e30f; sum[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    }
    for (int k0 = 0; k0 < S; k0 += NK) {
        const int nk = S - k0;
#pragma unroll 1
        for (int i = tid; i < D * NK; i += 128) {
            const int k = i / D, d = i % D;
            ks[d * (NK + 1) + k] = k < nk ? K[(size_t)(k0 + k) * 1024 + head + d] : 0.0f;
        }
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;
#pragma unroll 4
        for (int d = 0; d < D; ++d) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = qs[d * (NQ + 1) + tq + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = ks[d * (NK + 1) + tk + j * 8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = __fmaf_rn(a[i], b[j], s[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mx = top[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = tk + j * 8 < nk ? s[i][j] * 0.125f : -1e30f;      // 1 / sqrt(64)
                mx = fmaxf(mx, s[i][j]);
            }
#pragma unroll
            for (int o = 4; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
            const float shrink = expf(top[i] - mx);
            top[i] = mx;
            sum[i] = sum[i] * shrink;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] * shrink;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = expf(s[i][j] - mx);
                sum[i] = sum[i] + p;
                ps[(tk + j * 8) * (NQ + 1) + tq + i] = p;
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < D * NK; i += 128) {
            const int k = i / D, d = i % D;
            ks[k * (D + 1) + d] = k < nk ? V[(size_t)(k0 + k) * 1024 + head + d] : 0.0f;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < NK; ++k) {
            float a[4], b[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = ps[k * (NQ + 1) + tq + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = ks[k * (D + 1) + tk + j * 8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int o = 4; o; o >>= 1) sum[i] = sum[i] + __shfl_xor_sync(~0u, sum[i], o);
        const float inv = 1.0f / sum[i];
        if (q0 + tq + i < T)
#pragma unroll
            for (int j = 0; j < 8; ++j) out[(size_t)(q0 + tq + i) * 1024 + head + tk + j * 8] = acc[i][j] * inv;
    }
}
