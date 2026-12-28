"""CPU checks of the Polaris router and packed experts for one token and groups of 3 to 16 and 32.

Compiles the kernel source with the host C++ compiler. Fibers stand in for the 256 threads of a block, and inline gfx803
instructions become their integer definitions. The original selector checks routing and an independent decoder checks each row.
This checks arithmetic, row and token indices and reduction order. Check the generated ISA and timing separately.
After changing the router or packed expert code, run python3 -m unittest tests.test_moe_packed (no GPU required).
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parent.parent / "src"
CXX = os.environ.get("CXX", "g++")
SHIM = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <ucontext.h>
#include <vector>
#define __device__
#define __global__
#define __launch_bounds__(n)
#define __shared__ static
#define __forceinline__ inline
#define __restrict__
#define __builtin_expect(a, b) (a)
#define __builtin_amdgcn_sched_barrier(x)
#define __builtin_amdgcn_make_buffer_rsrc(base, stride, size, flags) __amdgpu_buffer_rsrc_t{(const uint8_t*)base, size}
#define __builtin_amdgcn_raw_buffer_load_b128 raw_read<uint4>
#define __builtin_amdgcn_raw_buffer_load_b64 raw_read<uint2>
#define __builtin_amdgcn_raw_buffer_load_b32 raw_read<uint32_t>
#define __builtin_amdgcn_raw_buffer_load_b16 raw_read<uint16_t>
#include "n2_launch.h"
struct __amdgpu_buffer_rsrc_t { const uint8_t* data; unsigned bytes; };
template <class T> T raw_read(__amdgpu_buffer_rsrc_t p, unsigned at, unsigned step, int) {
    assert(at + step + sizeof(T) <= p.bytes);
    T v; memcpy(&v, p.data + at + step, sizeof v); return v;
}
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; }; struct uint4 { uint32_t x, y, z, w; }; struct int2 { int x, y; }; struct int4 { int x, y, z, w; };
int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
uint2 make_uint2(uint32_t a, uint32_t b) { return {a, b}; }
int2 make_int2(int a, int b) { return {a, b}; }
template <class T> T __ldg(const T* p) { return *p; }
template <class T, class U> T bits(U v) { T r; static_assert(sizeof r == sizeof v); memcpy(&r, &v, sizeof r); return r; }
float __int_as_float(int v) { return bits<float>(v); }
float __uint_as_float(uint32_t v) { return bits<float>(v); }
uint32_t __float_as_uint(float v) { return bits<uint32_t>(v); }
float __fmul_rn(float a, float b) { return a * b; }
float h2f(uint16_t h) { return std::ldexp(float((h & 1023) + 1024), (h >> 10 & 31) - 25); }    // positive and normal
int __float_as_int(float v) { return bits<int>(v); }
int __float2int_rn(float v) { return std::lrint(v); }
int max(int a, int b) { return a > b ? a : b; }
int min(int a, int b) { return a < b ? a : b; }
int __dp4a(int a, int b, int c) { for (int i = 0; i < 32; i += 8) c += int8_t(a >> i) * int8_t(b >> i); return c; }
uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, int s) { return uint32_t(((uint64_t(hi) << 32) | lo) >> (s & 31)); }
uint32_t __builtin_amdgcn_perm(uint32_t s0, uint32_t s1, uint32_t sel) {
    const uint64_t v = (uint64_t(s0) << 32) | s1;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const int b = (sel >> (8 * i)) & 255;
        if (b > 7 && b != 12) std::abort();
        if (b < 8) r |= uint32_t((v >> (8 * b)) & 255) << (8 * i);
    }
    return r;
}
// Discard the metadata byte before sign-extending the two MAD operands.
int64_t i24(uint32_t v) { return int32_t(v << 8) >> 8; }
int mad_i24(uint32_t a, uint32_t b, uint32_t c) { return int(uint32_t(i24(a) * i24(b)) + c); }

int fault;
struct { int x, y; } threadIdx, blockIdx, blockDim;
constexpr int MAX = 256;
ucontext_t scheduler, fiber[MAX];
bool done[MAX], waiting[MAX];
void (*body)();
void enter() { body(); done[threadIdx.x] = true; }
void wave_sync() { swapcontext(&fiber[threadIdx.x], &scheduler); }
void __syncthreads() { waiting[threadIdx.x] = true; wave_sync(); }
// A wave can finish its ballots while a neighboring wave skips them on split chunks.
int accepted, rejected;
uint64_t __ballot(int v) {
    static uint64_t votes[MAX / 64];
    const int lane = threadIdx.x & 63;
    uint64_t& mask = votes[threadIdx.x / 64];
    const uint64_t bit = uint64_t(1) << lane;
    if (v) mask |= bit; else mask &= ~bit;
    wave_sync();
    const uint64_t r = mask;
    wave_sync();
    if (!lane) ++(r ? rejected : accepted);
    return r;
}
template <class T> T broadcast(T value, int source) {
    static T data[MAX];
    data[threadIdx.x] = value; wave_sync();
    T r = data[source]; wave_sync();
    return r;
}
// A wave has one scalar buffer descriptor shared by two logical warps.
#define __builtin_amdgcn_readfirstlane(v) broadcast((v), threadIdx.x & ~63)
template <class T> T __shfl_sync(unsigned, T v, int index) { return broadcast(v, (threadIdx.x & ~31) + (index & 31)); }
template <class T> T __shfl_xor_sync(unsigned mask, T v, int bit) { return __shfl_sync(mask, v, threadIdx.x ^ bit); }
unsigned __builtin_amdgcn_sad_u8(unsigned a, unsigned b, unsigned sum) {
    for (int i = 0; i < 32; i += 8) sum += std::abs(int(a >> i & 255) - int(b >> i & 255));
    return sum;
}
int __syncthreads_or(int v) {
    static int any;
    any |= v; __syncthreads();
    const int r = any; __syncthreads();
    any = 0; __syncthreads();
    return r;
}
// Let one 64-lane wave reach the next block barrier before the others.
// A ballot, shuffle or readfirstlane synchronizes only its own wave.
void block(int threads, int x, void (*f)(), int y = 1) {
    static std::vector<char> stacks(MAX * 65536);
    body = f; blockDim.x = threads; blockIdx = {x, y};
    for (int t = 0; t < threads; ++t) {
        done[t] = waiting[t] = false;
        getcontext(&fiber[t]);
        fiber[t].uc_stack.ss_sp = &stacks[t * 65536]; fiber[t].uc_stack.ss_size = 65536; fiber[t].uc_link = &scheduler;
        makecontext(&fiber[t], enter, 0);
    }
    for (int phase = 0, live = threads; live; ++phase) {
        for (int wave = 0; wave < threads; wave += 64) {
            for (bool active = true; active;) {
                active = false;
                for (int i = wave; i < wave + 64; ++i) {
                    const int t = phase & 1 ? threads - 1 - i : i;
                    if (done[t] || waiting[t]) continue;
                    threadIdx.x = t;
                    swapcontext(&scheduler, &fiber[t]);
                    live -= done[t];
                    active |= !done[t] && !waiting[t];
                }
            }
        }
        std::fill_n(waiting, threads, false);
    }
}
template <int NW, int NSUB, bool X> void moe_pair_sums(const uint8_t*, int, const int4*, const int*, int, const uint32_t*, float*) { std::abort(); }
"""
MAIN = r"""
// Bit b of a lane's sub-block stream, first bit = highest bit of the first word.
int stream_bit(const uint8_t* p, int rate, int lane, int b) {
    const int k = b / (16 * rate), at = b % (16 * rate), word = at / 32, whole = rate / 2;
    const uint8_t* c = p + k * 64 * rate;
    if (word >= whole) {                        // the last 16 bits of an odd rate
        uint16_t v; memcpy(&v, c + whole * 128 + lane * 2, 2);
        return (v >> (15 - at % 32)) & 1;
    }
    const int n = rate == 8 ? 4 : word < 2 ? 2 : 1, first = rate == 8 ? 0 : word / 2 * 2;    // stored as vectors of n words
    uint32_t v; memcpy(&v, c + first * 128 + (lane * n + word - first) * 4, 4);
    return (v >> (31 - at % 32)) & 1;
}
alignas(4) int8_t book[1024][4];
// Independent of the kernel's reader: take each 16-bit state bit by bit, then hash, look up, rotate and negate.
void decode(const uint8_t* p, int rate, int lane, int8_t* out) {
    const int n = 144 * rate;
    for (int s = 0; s < 144; ++s) {
        uint32_t h = 0;
        for (int i = 0; i < 16; ++i) h = h * 2 + stream_bit(p, rate, lane, ((s + 1) * rate - 16 + i + n) % n);
        h ^= h >> 8;
        h = h * 34997 & 65535; h ^= h >> 7;
        h = h * 56109 & 65535;
        const int8_t* c = book[(h & 1023) ^ (h >> 9)];
        for (int b = 0; b < 4; ++b) *out++ = (h >> (10 + b)) & 1 ? -c[(b + (h >> 14)) & 3] : c[(b + (h >> 14)) & 3];
    }
}

constexpr int H = 2304, EID = 5, LIMIT = 39399, OFFSET = 4096;
std::mt19937 rng(20261226);
int nsub, segments[1] = {3}, order_matters, splits, plain;
int4 info[3];
std::vector<int> entries;
std::vector<int4> x;
std::vector<float> packed, out;
std::vector<uint8_t> pay;
std::vector<uint16_t> al;
uint4 meta[128];

template <int NT, int NSUB> void run(int cnt, int rate, int mode, const std::vector<int8_t>& w, bool owner = false) {
    nsub = NSUB;
    // Segment zero is never launched. A 32-token run uses two neighboring
    // segments with 16 independent packed inputs apiece. Only the first
    // one owns output rows. Shuffle the token and slot for each entry.
    info[1] = {EID, cnt == 32 ? 16 : cnt, 3, cnt == 32 ? 1 : 0};
    info[2] = {EID, 16, 19, 2};
    std::vector<int> tokens(40);
    for (int i = 0; i < 40; ++i) tokens[i] = i;
    std::shuffle(tokens.begin(), tokens.end(), rng);
    entries.assign(3 + cnt, 0);
    for (int t = 0; t < cnt; ++t) entries[3 + t] = tokens[t] * 8 + rng() % 8;
    x.assign(40 * 8 * NSUB * N2_XQ, {});
    std::normal_distribution<float> normal(0, 41);
    float scale[32][4];
    for (int t = 0; t < cnt; ++t) for (int s = 0; s < NSUB; ++s) {
        int4* src = &x[((NSUB == 4 ? entries[3 + t] >> 3 : entries[3 + t]) * NSUB + s) * N2_XQ];
        int8_t* v = reinterpret_cast<int8_t*>(src);
        const int8_t* u = &w[((t * 37 % 32) * NSUB + s) * 576];      // a row of the first block
        if (mode == 3) {
            if (s == 0 && t == (owner ? 15 : cnt - 1)) {
                std::fill_n(v, 8, -50);         // 8 * 82 * -50 = -32800, needs four-product dots
                std::fill_n(v + 64, 4, 127);    // 4 * 82 * 127 = 41656, needs two-product dots
                std::fill_n(v + 76, 4, 127);    // same, in the second codeword of the next pair
                std::fill_n(v + 128, 4, -49);
                std::fill_n(v + 132, 4, -50);   // limit 106 equals the rounded sum, safe to combine
                // The dot fits (25256), but the four low products sum to 41656 and would carry.
                for (int i = 192; i < 200; ++i) v[i] = i & 2 ? 127 : -50;
            }
        } else for (int i = 0; i < 576; i += 4) for (int norm = LIMIT + 1, pass = 0; norm > LIMIT; ++pass) {
            norm = 0;
            for (int b = i; b < i + 4; ++b) {
                if (!pass) v[b] = mode == 0 ? std::max(-127, std::min(127, (int)normal(rng))) : mode == 1 ? (u[b] < 0) == (t & 1) ? 127 : -127 : t & 1 ? -u[b] : u[b];
                else v[b] -= (v[b] > 0) - (v[b] < 0);
                norm += v[b] * v[b];
            }
            if (mode == 1 && i / 64 % 3 == s % 3) break;     // these chunks keep the largest dots and split, the rest shrink to the bound
        }
        // Three of four tokens show one sub-block's integer dot exactly. The others mix scales so that the order of the sums matters.
        scale[t][s] = t % 4 == 3 || cnt - t == 1 ? std::ldexp(1.0f + (rng() % 1000) / 1000.0f, s % 2 ? -18 : -(int)(rng() % 3)) : (t + mode) % NSUB == s;
        src[36].x = bits<int>(scale[t][s]);
    }
    packed.assign(3 * NSUB * NT * n2_launch::MoEPack, NAN);
    for (int y = 1; y <= (cnt == 32 ? 2 : 1); ++y) {
        for (int b = 0; b < NSUB * 9; ++b)
            block(NT * 16, b, [] { n2_moe_pack(nsub, segments, info, entries.data(), x.data(), packed.data(), LIMIT); }, y);
        for (int s = 0; s < NSUB; ++s) {
            const int* rows = reinterpret_cast<const int*>(&packed[(y * NSUB + s) * n2_launch::MoEPack * NT]);
            for (int k = 0; k < 9; ++k) ++(rows[n2_launch::MoEFlags * NT + k] ? splits : plain);
            if (!fault && mode == 3 && s == 0 && cnt == 32) {
                // Chunk 1 has 4 * 127^2 in each pair, giving a limit of 32.
                for (int q = 0; q < 4; ++q) {
                    const int tag = (owner ? y == 1 : y == 2) ? 0 : 127;
                    for (int t = 0; t < NT; ++t) assert((rows[(32 + 2 * q) * NT + t] >> 24) == tag);
                }
            }
            for (int t = info[y].y; t < NT; ++t) {
                for (int r = 0; r < n2_launch::MoEFlags; ++r) assert(rows[r * NT + t] == rows[r * NT]);
                assert(rows[n2_launch::MoEScales * NT + t] == bits<int>(scale[0][s]));
            }
        }
    }

    const float untouched = -12345.0f;
    out.assign(40 * 8 * H, untouched);
    meta[EID] = {NSUB == 4 ? (uint32_t)rate : 0, NSUB == 2 ? (uint32_t)rate : 0, NSUB == 4 ? OFFSET : 0u, NSUB == 2 ? OFFSET : 0u};
    constexpr int ROWS = 256 / NSUB, last = H / ROWS - 1;
    if (cnt == 32) {
        block(256, last, [] { moe_grouped<NT, 8, NSUB, NSUB == 2>(pay.data(), al.data(), meta, segments, info, entries.data(),
            reinterpret_cast<const int4*>(packed.data()), reinterpret_cast<const uint32_t*>(book), out.data()); }, 2);
        for (float v : out) if (v != untouched) { printf("wrong output from the inactive partner\n"); exit(1); }
    }
    for (int b : {0, last / 2, last})
        block(256, b, [] { moe_grouped<NT, 8, NSUB, NSUB == 2>(pay.data(), al.data(), meta, segments, info, entries.data(),
            reinterpret_cast<const int4*>(packed.data()), reinterpret_cast<const uint32_t*>(book), out.data()); });
    for (int b : {0, last / 2, last}) for (int row = b * ROWS; row < (b + 1) * ROWS; ++row) for (int t = 0; t < cnt; ++t) {
        const int e = entries[3 + t];
        float part[4] = {};
        for (int s = 0; s < NSUB; ++s) {
            const int8_t* v = reinterpret_cast<int8_t*>(&x[((NSUB == 4 ? e >> 3 : e) * NSUB + s) * N2_XQ]);
            const int8_t* u = &w[(row * NSUB + s) * 576];
            int dot = 0;
            for (int i = 0; i < 576; ++i) dot += u[i] * v[i];
            part[s] = (float)dot * scale[t][s];
        }
        const float a = h2f(al[EID * H + row]) * (1.0f / 36.0f);
        float sum = part[0] + part[1];
        if (NSUB == 4) { order_matters += (sum + part[2]) + part[3] != sum + (part[2] + part[3]); sum = sum + part[2] + part[3]; }
        float& got = out[e * H + row];
        if (bits<int>(got) != bits<int>(sum * a)) {
            printf("wrong output: sub-blocks %d count %d rate %d mode %d token %d row %d: %a, expected %a\n", NSUB, cnt, rate, mode, t, row, got, sum * a);
            exit(1);
        }
        got = untouched;
    }
    for (float v : out) if (v != untouched) { printf("wrong output: stray write at count %d\n", cnt); exit(1); }
}

// Only lane 63 of the first wave has large codewords. The last
// active token in the selected segment sets the bound. Padding duplicates the zero first token.
void guarded_dots() {
    constexpr int NSUB = 4, rate = 8;
    memset(book, 82, sizeof book);
    memset(book[0], 1, 4);
    pay.assign(OFFSET + 72 * NSUB * rate * 576, 0);
    uint8_t* p = &pay[OFFSET + NSUB * rate * 576];   // second tile, first sub-block
    // A leading byte of 11 selects two codewords with four +82 weights each.
    for (int k = 0; k < 4; ++k) p[k * rate * 64 + 31 * 16 + 3] = 11;
    p[rate * 64 + 31 * 16 + 1] = 11;  // codewords 2 and 3 of chunk 1
    std::vector<int8_t> w(H * NSUB * 576, 1);
    decode(p, rate, 31, &w[63 * NSUB * 576]);
    for (int cnt : {13, 14, 15, 16, 32}) for (int owner = 0; owner <= (cnt == 32); ++owner) {
        accepted = rejected = splits = plain = 0;
        run<16, NSUB>(cnt, rate, 3, w, owner);
        // Two eight-product rejections at lane 63. In the paired path,
        // each of the three blocks also rejects both tagged pairs.
        const int groups = cnt == 32 ? 2 : 1;
        assert(splits == 1 && plain == groups * 4 * 9 - 1);
        assert(rejected == (cnt == 32 ? 8 : 2));
        assert(accepted + rejected == groups * 3 * (4 * 9 - (cnt != 32)) * 8);
    }
    printf("PASS eight-product guard and both fallbacks at counts 13-16 and 32\n");
}

template <int NSUB> void projection() {
    for (int rate = 4; rate <= 8; ++rate) {
        pay.resize(OFFSET + 72 * NSUB * rate * 576);
        for (uint8_t& b : pay) b = rng();
        std::vector<int8_t> w(H * NSUB * 576);
        constexpr int ROWS = 256 / NSUB, last = H / ROWS - 1;
        for (int b : {0, last / 2, last}) for (int row = b * ROWS; row < (b + 1) * ROWS; ++row) for (int s = 0; s < NSUB; ++s)
            decode(&pay[OFFSET + (row / 32 * NSUB + s) * rate * 576], rate, row % 32, &w[(row * NSUB + s) * 576]);
        for (int mode = 0; mode < 3; ++mode) {
            for (int cnt = 3; cnt <= 16; ++cnt)
                if (cnt <= 8) run<8, NSUB>(cnt, rate, mode, w); else run<16, NSUB>(cnt, rate, mode, w);
            run<16, NSUB>(32, rate, mode, w);
        }
    }
}

// Quantize two independent 576-element vectors together. Integer inputs with
// peaks 127 and 254 give exact scales 1 and 2 for the scalar reference.
void single_token() {
    static float4 values[2][144];
    static int4 q[2][n2_launch::DecodeXQ];
    static uint32_t lut[N2_TRELLIS_LUT];
    static uint8_t data[2 * 576 * 8];
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
        stage_trellis_lut<256>(lut, reinterpret_cast<const uint32_t*>(book));
    for (int trial = 0; trial < 10; ++trial) {
        for (int sub : {0, 1}) {
            auto& group = values[sub];
            auto sample = [&] {
                if (trial == 0) return 0.f;
                if (trial == 1) return rng() & 1 ? 127.f : -127.f;
                return float(int(rng() % 255) - 127);
            };
            for (auto& v : group) v = {sample(), sample(), sample(), sample()};
            if (trial) group[0].x = trial & 1 ? -127.f : 127.f;
            // Alternate which half-wave has the larger peak to catch a shared scale.
            if (trial == 8 + sub) for (auto& v : group) v = {2*v.x, 2*v.y, 2*v.z, 2*v.w};
        }
        block(64, 0, [] {
            const int sub = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int4 scale = quantize_576<true>(values[sub], q[sub], lane);
            if (!lane) q[sub][n2_launch::DecodeXQ - 1] = scale;
        });
        for (int rate = 4; rate <= 8; ++rate) {
            for (auto& b : data) b = rng();
            static float dots[2][32];
            block(64, rate, [] {
                const int rate = blockIdx.x, sub = threadIdx.x / 32, lane = threadIdx.x % 32;
                const auto* sp = data + sub * 576 * rate;
                dots[sub][lane] = trellis_subblock_rate1<true>(
                    sp, q[sub], q[sub][n2_launch::DecodeXQ - 1], lut, nullptr, lane, rate);
            });
            for (int sub : {0, 1}) for (int lane = 0; lane < 32; ++lane) {
                const auto* sp = data + sub * 576 * rate;
                int8_t w[576];
                decode(sp, rate, lane, w);
                int ref = 0;
                for (int i = 0; i < 144; ++i) {
                    const auto v = values[sub][i];
                    ref += int(v.x) * w[4*i] + int(v.y) * w[4*i+1] + int(v.z) * w[4*i+2] + int(v.w) * w[4*i+3];
                }
                if (dots[sub][lane] != ref) {
                    printf("wrong output at rate %d, group %d, lane %d\n", rate, sub, lane);
                    exit(1);
                }
            }
        }
    }
    printf("PASS single-token packed dots at rates 4-8\n");
}

// Compare the entire Polaris block with the original 32-lane selector.
// Move ties through the top eight. The last case ties all 128 experts.
void check_router() {
    static float raw[128], biased[128], weights[8], ref_weights[8];
    static uint32_t ids[8], ref_ids[8];
    for (int e = 0; e <= 128; ++e) {
        for (int i = 0; i < 128; ++i) {
            raw[i] = e ? std::ldexp(float(i + 1), -7 - i % 25) : 0.f;
            biased[(e + i) % 128] = float(e % 8 + 1 - i);
        }
        biased[(e + 64) % 128] = INFINITY;  // Invalid keys must outrank even +inf to trigger fallback.
        for (float score : {std::nextafter(1.f, INFINITY), -0.f, 0.f, INFINITY, -INFINITY,
                            NAN, -NAN, -1e31f, -1e30f, std::nextafter(-1e30f, INFINITY)}) {
            if (e == 128) std::fill_n(biased, 128, score);
            else biased[e] = score;
            block(64, 0, [] {
                if (threadIdx.x < 32) router_top8(raw, biased, ref_ids, ref_weights, threadIdx.x);
            });
            fallback_lanes = 0;
            std::fill_n(ids, 8, 128); std::fill_n(weights, 8, NAN);
            block(256, 0, [] { router_rank(raw, biased, ids, weights); });
            if (fallback_lanes != (score > -1e30f ? 0 : 32) ||
                memcmp(ids, ref_ids, sizeof ids) || memcmp(weights, ref_weights, sizeof weights)) {
                printf("wrong output: router expert %d score %a, %d fallback lanes\n", e, score, fallback_lanes);
                exit(1);
            }
        }
    }
    printf("PASS router IDs, weights and fallback at all 128 experts\n");
}

int main(int argc, char** argv) {
    fault = argc > 1 ? std::atoi(argv[1]) : 0;
    al.assign(128 * H, 0x4000);
    if (!fault) check_router();
    guarded_dots();
    // A codebook with FV5.1's largest squared norm, which gives its cutoff of 39399.
    for (auto& c : book) for (int n = 1 << 20; n > 27251;) { n = 0; for (int8_t& v : c) { v = int(rng() % 255) - 127; n += v * v; } }
    const int8_t widest[4] = {107, -105, 69, 4};
    memcpy(book[7], widest, 4);
    for (uint16_t& v : al) v = 0x4000 + rng() % 0x1000;
    single_token();
    projection<4>();
    projection<2>();
    printf("PASS counts 3-16 and 32, %d split and %d plain chunks, order matters in %d sums\n", splits, plain, order_matters);
    return !(splits && plain && order_matters);
}
"""


def between(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def device_code(text):
    code = "\n".join((
        between(text, "void router_top8(", "\n}") + "\n}",
        # Count calls from the ranker. Exceptional scores can leave the same winners.
        "int fallback_lanes;\n#define router_top8(...) (++fallback_lanes, router_top8(__VA_ARGS__))",
        between(text, "void router_rank(", "\n}") + "\n}\n#undef router_top8",
        between(text, "#define N2_XQ ", "// Load a quantized sub-block"),
        between(text, "// Polaris V_PERM uses", "#else\nconstexpr int TRELLIS_SEL_BITS = 4;"),
        between(text, "constexpr int N2_TRELLIS_LUT", '// 13. MoE Gate-Up'),
        between(text, "constexpr int N2_MOE_NT", "\n"),
        between(text, "// Transpose 8 or 16 tokens", "\n#endif"),
        between(text, "// NW warps per block.", "#else\n// Blackwell uses u8 by s8 tensor cores"),
    ))
    # Require the complete instruction, signedness and operands to match the
    # emulation. A new assembly form needs its own reference expression.
    definitions = {
        'asm("v_mul_i32_i24 %0, %2, %1" : "=v"(hash) : "v"(h), "s"(-9427 * 512));':
            'hash = uint32_t(i24(h) * (-9427 * 512));',
        'asm("v_and_b32_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_1" : "=v"(top) : "v"(hash), "v"(masks));':
            'top = (hash >> 16) & (masks >> 16);',
        'asm("v_bfe_u32 %0, %1, 7, 12" : "=v"(lo) : "v"(hash));':
            'lo = (hash >> 7) & 0xfffu;',
        'asm("v_mul_u32_u24 %0, %2, %1" : "=v"(v) : "v"(x), "s"(M));':
            'v = (x & 0xffffffu) * M;',
        'asm("v_mul_i32_i24_sdwa %0, %1, sext(%2) dst_unused:UNUSED_PAD src0_sel:BYTE_%3 src1_sel:BYTE_%3" : "=v"(v) : "v"(a), "v"(b), "n"(I));':
            'v = ((a >> (8*I)) & 255) * int8_t(b >> (8*I));',
        'asm("v_mul_u32_u24_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_0" : "=v"(h) : "v"(h), "v"(masks));':
            'h = (h >> 16) * (masks & 0xffffu);',
        'asm("v_xor_b32_sdwa %0, %1, %1 dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:DWORD" : "=v"(v) : "v"(st));':
            'v = st ^ ((st >> 8) & 255);',
        'asm("v_xor_b32_sdwa %0, %1, %1 dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:DWORD" : "=v"(h[j]) : "v"(st));':
            'h[j] = st ^ ((st >> 8) & 255);',
        'asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(r) : "v"(w), "s"(x), "v"(acc));':
            'r = mad_i24(w, x, acc);',
        'asm("v_add_u32_sdwa %0, vcc, sext(%1), %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:DWORD" : "=v"(r) : "v"(dot), "v"(acc) : "vcc");':
            'r = (dot >> 16) + acc;',
        'asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(v) : "v"(w), "v"(x), "s"(32768));':
            'v = mad_i24(w, x, 32768);',
        'asm("v_xor_b32_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3" : "=v"(offset) : "v"((p.y - 1024) << 2), "v"(previous));':
            'offset = ((p.y - 1024) << 2) ^ (uint32_t(previous) >> 24);',
        'asm("v_mul_u32_u24 %0, %1, %2" : "=v"(p) : "v"(w), "v"(x));':
            'p = (w & 0xffffffu) * (x & 0xffffffu);',
        'asm("v_sub_u32 %0, vcc, %2, %1" : "=v"(neg) : "v"(pair.x), "s"(0x01010100) : "vcc");':
            'neg = 0x01010100u - pair.x;',
        'asm("v_and_b32 %0, %2, %1" : "=v"(lo) : "v"(w), "s"(0x00ff00ff));':
            'lo = w & 0x00ff00ffu;',
        'asm("v_add_u32_sdwa %0, vcc, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_1" : "=v"(sum) : "v"(p), "v"(q) : "vcc");':
            'sum = (p >> 16) + (q >> 16);',
        'asm("" : "+v"(words[0].x), "+v"(words[0].y), "+v"(words[1].x), "+v"(words[1].y));':
            '',
        'asm("" : "+v"(a0), "+v"(a1));':
            '',
    }

    def emulate(match):
        instruction = " ".join(match[0].split())
        if instruction not in definitions:
            raise ValueError(f"unrecognized expert instruction {instruction}")
        return definitions[instruction]

    code = re.sub(r'\basm\(".*?\);(?=\s*(?:\n|//))', emulate, code, flags=re.S)
    code = code.replace("__builtin_assume(", "assert(")
    # Mark just the barrier that publishes the staged codebook.
    code = re.sub(r"(n2_launch::MoEPack;\s*)__syncthreads\(\)", r"\1/* LUT */ __syncthreads()", code)
    for width in ("NT", "ACTIVE"):
        code = code.replace(f"using Row = int __attribute__((ext_vector_type({width})));",
                            f"struct Row {{ int v[{width}]; int operator[](int i) const {{ return v[i]; }} }};")
    assert "asm(" not in code and "ext_vector_type" not in code
    return code


@unittest.skipUnless(sys.platform == "linux" and shutil.which(CXX), "needs a Linux C++ compiler and ucontext")
class MoePackedTest(unittest.TestCase):
    def test_every_count(self):
        code = device_code((SRC / "n2_kernels.cu").read_text())
        # Compile once. Select one broken expression per process and verify
        # the reference comparison catches it. With fault=0 all originals run.
        faults = (
            ("lost selector bit", "(lo ^ top) >> 2", "(lo ^ (top & ~4u)) >> 2"),
            ("wrong half-wave", "(uint32_t)ptr - lo", "0u"),
            ("lost first sign", "trellis_abs_signs(p0, x.x)", "trellis_abs_signs(p0, (k || j) ? x.x : x.x & ~0x08000000)"),
            ("unit scale", "am * (1.0f / 127.0f)", "1.0f"),
            ("wave-wide inverse scale", "127.0f / am", "127.0f / __builtin_amdgcn_readfirstlane(am)"),
            ("wrong sign strip", "(lane + 2) & (k == 4 ? 15 : 31)", "(lane + 1) & (k == 4 ? 15 : 31)"),
            ("dropped last token", "cnt > ACTIVE", "cnt > ACTIVE + 1"),
            ("narrow split at five tokens", "NT == N2_MOE_MID && cnt <= 4", "NT == N2_MOE_MID && cnt <= 5"),
            ("ignored upper half of ballot", "__ballot(a.norm + b.norm > limit)", "uint32_t(__ballot(a.norm + b.norm > limit))"),
            ("ignored upper half of paired ballot", "__ballot(a.norm + b.norm > bound)", "uint32_t(__ballot(a.norm + b.norm > bound))"),
            ("rounded weights down", "norm + TRELLIS_NORM_UNIT - 1", "norm"),
            ("never split", "__builtin_expect(!split, 1)", "true"),
            ("ignored partner split", "max(norm, other) > max_x_norm2", "si.w != 2 && max(norm, other) > max_x_norm2"),
            ("ignored owner split", "limit << 24", "(si.w == 1 && !limit ? 127 : limit) << 24"),
            ("wrong partner entries", "entries[j * NT + t]", "entries[t]"),
            ("duplicate partner", "si.w == 2", "false"),
            ("missing codebook barrier", "/* LUT */ __syncthreads()", "(void)0"),
            ("reassociated sum", "sum + __uint_as_float(p[rows]) + __uint_as_float(p[2 * rows])",
             "sum + (__uint_as_float(p[rows]) + __uint_as_float(p[2 * rows]))"),
            ("swapped row", "scratch + t * (threads - rows) + tid", "scratch + t * (threads - rows) + (tid ^ 32)"),
        )
        for i, (name, original, broken) in enumerate(faults, 1):
            self.assertEqual(code.count(original), 1, name)
            code = code.replace(original, f"(fault == {i} ? ({broken}) : ({original}))")
        with tempfile.TemporaryDirectory() as directory:
            source, program = Path(directory) / "check.cpp", Path(directory) / "check"
            source.write_text("#include <cmath>\n" + SHIM + code + MAIN)
            subprocess.run([CXX, "-std=c++17", "-O2", "-ffp-contract=off", "-fwrapv", "-fno-strict-aliasing",
                            "-w", "-D__HIP__", f"-I{SRC}", source, "-o", program], check=True)
            subprocess.run([program], check=True)
            for i, (name, _, _) in enumerate(faults, 1):
                with self.subTest(name):
                    result = subprocess.run([program, str(i)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("wrong output", result.stdout)


if __name__ == "__main__":
    unittest.main()
