"""CPU checks of the packed Polaris expert kernels for single-token decode and groups of 3 to 16.

Compiles the kernel source with the host C++ compiler. Fibers stand in for the 256 threads of a block, and inline gfx803
instructions become their integer definitions. An independent decoder supplies the expected bits of each row.
This checks arithmetic, row and token indices and reduction order. Check the generated ISA and timing separately.
After changing the packed expert code, run python3 -m unittest tests.test_moe_packed (no GPU required).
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
int64_t i24(uint32_t v) { return int32_t(v << 8) >> 8; }
int mad_i24(uint32_t a, uint32_t b, uint32_t c) { return int(uint32_t(i24(a) * i24(b)) + c); }

int fault;
struct { int x, y; } threadIdx, blockIdx, blockDim;
constexpr int MAX = 256;
ucontext_t scheduler, fiber[MAX];
bool done[MAX];
void (*body)();
void enter() { body(); done[threadIdx.x] = true; }
void __syncthreads() { swapcontext(&fiber[threadIdx.x], &scheduler); }
template <class T> T broadcast(T value, int source) {
    static T data[MAX];
    data[threadIdx.x] = value; __syncthreads();
    T r = data[source]; __syncthreads();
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
// Every live fiber runs up to its next barrier before any passes it. Odd phases run backwards to expose missing barriers.
void block(int threads, int x, void (*f)()) {
    static std::vector<char> stacks(MAX * 65536);
    body = f; blockDim.x = threads; blockIdx = {x, 1};
    for (int t = 0; t < threads; ++t) {
        done[t] = false;
        getcontext(&fiber[t]);
        fiber[t].uc_stack.ss_sp = &stacks[t * 65536]; fiber[t].uc_stack.ss_size = 65536; fiber[t].uc_link = &scheduler;
        makecontext(&fiber[t], enter, 0);
    }
    for (int phase = 0, live = threads; live; ++phase) {
        live = 0;
        for (int i = 0; i < threads; ++i) {
            const int t = phase & 1 ? threads - 1 - i : i;
            if (done[t]) continue;
            threadIdx.x = t;
            swapcontext(&scheduler, &fiber[t]);
            live += !done[t];
        }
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
int nsub, segments[1] = {2}, order_matters, splits, plain;
int4 info[2];
std::vector<int> entries;
std::vector<int4> x;
std::vector<float> packed, out;
std::vector<uint8_t> pay;
std::vector<uint16_t> al;
uint4 meta[128];

template <int NT, int NSUB> void run(int cnt, int rate, int mode, const std::vector<int8_t>& w) {
    nsub = NSUB;
    // Segment 1 of 2, a shuffled choice of tokens and slots, and a list offset. Segment 0 is never launched.
    info[1] = {EID, cnt, 3, 0};
    std::vector<int> tokens(24);
    for (int i = 0; i < 24; ++i) tokens[i] = i;
    std::shuffle(tokens.begin(), tokens.end(), rng);
    entries.assign(3 + cnt, 0);
    for (int t = 0; t < cnt; ++t) entries[3 + t] = tokens[t] * 8 + rng() % 8;
    x.assign(24 * 8 * NSUB * N2_XQ, {});
    std::normal_distribution<float> normal(0, 41);
    float scale[16][4];
    for (int t = 0; t < cnt; ++t) for (int s = 0; s < NSUB; ++s) {
        int4* src = &x[((NSUB == 4 ? entries[3 + t] >> 3 : entries[3 + t]) * NSUB + s) * N2_XQ];
        int8_t* v = reinterpret_cast<int8_t*>(src);
        const int8_t* u = &w[((t * 37 % 32) * NSUB + s) * 576];      // a row of the first block
        for (int i = 0; i < 576; i += 4) for (int norm = LIMIT + 1, pass = 0; norm > LIMIT; ++pass) {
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
    packed.assign(2 * NSUB * NT * n2_launch::MoEPack, NAN);
    for (int b = 0; b < NSUB * 9; ++b)
        block(NT * 16, b, [] { n2_moe_pack(nsub, segments, info, entries.data(), x.data(), packed.data(), LIMIT); });
    for (int s = 0; s < NSUB; ++s) for (int k = 0; k < 9; ++k)
        ++(bits<int>(packed[((NSUB + s) * n2_launch::MoEPack + n2_launch::MoEFlags) * NT + k]) ? splits : plain);

    const float untouched = -12345.0f;
    out.assign(24 * 8 * H, untouched);
    meta[EID] = {NSUB == 4 ? (uint32_t)rate : 0, NSUB == 2 ? (uint32_t)rate : 0, NSUB == 4 ? OFFSET : 0u, NSUB == 2 ? OFFSET : 0u};
    constexpr int ROWS = 256 / NSUB, last = H / ROWS - 1;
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

template <int NSUB> void projection() {
    for (int rate = 4; rate <= 8; ++rate) {
        pay.resize(OFFSET + 72 * NSUB * rate * 576);
        for (uint8_t& b : pay) b = rng();
        std::vector<int8_t> w(H * NSUB * 576);
        constexpr int ROWS = 256 / NSUB, last = H / ROWS - 1;
        for (int b : {0, last / 2, last}) for (int row = b * ROWS; row < (b + 1) * ROWS; ++row) for (int s = 0; s < NSUB; ++s)
            decode(&pay[OFFSET + (row / 32 * NSUB + s) * rate * 576], rate, row % 32, &w[(row * NSUB + s) * 576]);
        for (int mode = 0; mode < 3; ++mode) for (int cnt = 3; cnt <= 16; ++cnt)
            if (cnt <= 8) run<8, NSUB>(cnt, rate, mode, w); else run<16, NSUB>(cnt, rate, mode, w);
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

int main(int argc, char** argv) {
    fault = argc > 1 ? std::atoi(argv[1]) : 0;
    // A codebook with FV5.1's largest squared norm, which gives its cutoff of 39399.
    for (auto& c : book) for (int n = 1 << 20; n > 27251;) { n = 0; for (int8_t& v : c) { v = int(rng() % 255) - 127; n += v * v; } }
    const int8_t widest[4] = {107, -105, 69, 4};
    memcpy(book[7], widest, 4);
    al.resize(128 * H);
    for (uint16_t& v : al) v = 0x4000 + rng() % 0x1000;
    single_token();
    projection<4>();
    projection<2>();
    printf("PASS counts 3-16, %d split and %d plain chunks, order matters in %d sums\n", splits, plain, order_matters);
    return !(splits && plain && order_matters);
}
"""


def between(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def device_code(text):
    code = "\n".join((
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
        'asm("v_mul_u32_u24 %0, %2, %1" : "=v"(v) : "v"(x), "s"(M));':
            'v = (x & 0xffffffu) * M;',
        'asm("v_mul_i32_i24_sdwa %0, %1, sext(%2) dst_unused:UNUSED_PAD src0_sel:BYTE_%3 src1_sel:BYTE_%3" : "=v"(v) : "v"(a), "v"(b), "n"(I));':
            'v = ((a >> (8*I)) & 255) * int8_t(b >> (8*I));',
        'asm("v_mul_u32_u24_sdwa %0, %1, %2 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:DWORD" : "=v"(h) : "v"(h), "v"(34997));':
            'h = (h >> 16) * 34997u;',
        'asm("v_and_b32 %0, %2, %1" : "=v"(top) : "v"(h >> 9), "s"(0x1fc));':
            'top = (h >> 9) & 0x1fcu;',
        'asm("v_and_b32 %0, %2, %1" : "=v"(lo) : "v"(h), "s"(0xffc));':
            'lo = h & 0xffcu;',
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
    code = code.replace("using Row = int __attribute__((ext_vector_type(ACTIVE)));",
                        "struct Row { int v[ACTIVE]; int operator[](int i) const { return v[i]; } };")
    assert "asm(" not in code and "ext_vector_type" not in code
    return code


@unittest.skipUnless(sys.platform == "linux" and shutil.which(CXX), "needs a Linux C++ compiler and ucontext")
class MoePackedTest(unittest.TestCase):
    def test_every_count(self):
        code = device_code((SRC / "n2_kernels.cu").read_text())
        # Compile once. Select one broken expression per process and verify
        # the reference comparison catches it. With fault=0 all originals run.
        faults = (
            ("wrong half-wave", "(uint32_t)ptr - lo", "0u"),
            ("lost first sign", "trellis_abs_signs(p0, x.x)", "trellis_abs_signs(p0, (k || j) ? x.x : x.x & ~0x08000000)"),
            ("unit scale", "am * (1.0f / 127.0f)", "1.0f"),
            ("wave-wide inverse scale", "127.0f / am", "127.0f / __builtin_amdgcn_readfirstlane(am)"),
            ("wrong sign strip", "(lane + 2) & (k == 4 ? 15 : 31)", "(lane + 1) & (k == 4 ? 15 : 31)"),
            ("dropped last token", "cnt > ACTIVE", "cnt > ACTIVE + 1"),
            ("narrow split at five tokens", "NT == N2_MOE_MID && cnt <= 4", "NT == N2_MOE_MID && cnt <= 5"),
            ("never split", "__builtin_expect(!split, 1)", "true"),
            ("reassociated sum", "sum[t] + __uint_as_float(p[rows]) + __uint_as_float(p[2 * rows])",
             "sum[t] + (__uint_as_float(p[rows]) + __uint_as_float(p[2 * rows]))"),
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
