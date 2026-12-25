// n2_kv_tail.h - K/V rows that do not fit in VRAM.
//
// The global-attention passes keep their first `vram_rows` positions on the GPU. Later positions live in pinned host memory and
// are streamed back for every forward pass, two staging buffers deep: while the sliding-window passes between two global passes
// run, a second stream copies the rows the next global pass needs. Nothing is approximated, and contexts that fit in
// `vram_rows` never touch this path.
#pragma once
#include <algorithm>
#include <climits>
#include "cuda_drv.h"

struct KvTail {
    static constexpr int PASSES = 8;        // global-attention passes
    GpuContext* gpu = nullptr;
    int vram_rows = INT_MAX;
    size_t row = 0, sc = 0;                 // bytes per position: K (or V) data, and its scales
    size_t tail_cap = 0;                    // positions per staging buffer
    CUstream copy = nullptr;
    CUdeviceptr buf[2] = { 0, 0 };
    CUevent ready[2] = {}, used[2] = {}, stored = nullptr;
    uint8_t* host = nullptr;                // [PASSES][K | V | K scales | V scales], tail_cap positions each; all of it reserved at startup
    int fetched = -1;                       // context length the first two passes were prefetched for

    static size_t staging_bytes(int max_seq, int vram_rows, size_t row, size_t sc) { return (size_t)(max_seq - vram_rows) * 2 * (row + sc) * 2; }

    // staging: staging_bytes() of VRAM
    void init(GpuContext& g, int max_seq, int rows, size_t row_bytes, size_t sc_bytes, CUdeviceptr staging) {
        gpu = &g; vram_rows = rows; row = row_bytes; sc = sc_bytes; tail_cap = (size_t)(max_seq - rows);
        buf[0] = staging; buf[1] = staging + tail_cap * 2 * (row + sc);
        void* h = nullptr; g.alloc_mapped_host(host_bytes(), &h, "K/V that does not fit in VRAM (a smaller --ctx needs less)");
        host = static_cast<uint8_t*>(h);
        g.cu.check(g.cu.cuStreamCreate(&copy, 1 /* non-blocking */), "tail stream");
        for (CUevent* e : { &ready[0], &ready[1], &used[0], &used[1], &stored }) g.cu.check(g.cu.cuEventCreate(e, 2 /* no timing */), "tail event");
    }
    bool on() const { return gpu != nullptr; }
    // From the next kernel on, the compute stream uses the staging buffers for something else.
    void lend() {
        for (CUevent e : ready) gpu->cu.check(gpu->cu.cuStreamWaitEvent(gpu->stream, e, 0), "tail lend");
        fetched = -1;
    }
    void sync() { if (on()) gpu->cu.check(gpu->cu.cuStreamSynchronize(copy), "tail sync"); }
    ~KvTail() {
        if (!copy) return;
        gpu->cu.cuStreamSynchronize(copy);      // the buffers are freed next
        for (CUevent e : { ready[0], ready[1], used[0], used[1], stored }) if (e) gpu->cu.cuEventDestroy_v2(e);
        gpu->cu.cuStreamDestroy_v2(copy);
    }
    size_t host_bytes() const { return (size_t)PASSES * tail_cap * 2 * (row + sc); }
    size_t part(size_t n, int i) const { return i < 2 ? n * row * i : n * (2 * row + sc * (i - 2)); }    // offset of K, V, K scales, V scales
    // Staged array i of pass g, indexed by absolute position.
    CUdeviceptr staged(int g, int i) const { return buf[g & 1] + part(tail_cap, i) - (uint64_t)vram_rows * (i < 2 ? row : sc); }

    // Array i's row at position r of pass g, in host memory.
    uint8_t* at(int g, int i, int r) const { return host + (size_t)g * tail_cap * 2 * (row + sc) + part(tail_cap, i) + (size_t)(r - vram_rows) * (i < 2 ? row : sc); }
    // Call fn(i, host pointer, bytes) for the four arrays' rows [a, b) of pass g.
    template <class F> void arrays(int g, int a, int b, F&& fn) { for (int i = 0; i < 4; ++i) fn(i, at(g, i, a), (size_t)(b - a) * (i < 2 ? row : sc)); }
    // Save rows [pos, pos + n) of pass g from the chunk's staged K/V (row 0 = position pos). Runs on the compute stream.
    void store(int g, int pos, int n, const CUdeviceptr (&src)[4]) {
        if (!on()) return;
        const int a = std::max(pos, vram_rows);
        if (a < pos + n) arrays(g, a, pos + n, [&](int i, uint8_t* h, size_t bytes) {
            gpu->cu.check(gpu->cu.cuMemcpyDtoHAsync_v2(h, src[i] + (uint64_t)(a - pos) * (i < 2 ? row : sc), bytes, gpu->stream), "tail store");
        });
    }
    void fetch(int g, int len) {
        auto& cu = gpu->cu;
        cu.check(cu.cuStreamWaitEvent(copy, used[g & 1], 0), "tail wait");
        arrays(g, vram_rows, len, [&](int i, uint8_t* h, size_t bytes) {
            cu.check(cu.cuMemcpyHtoDAsync_v2(staged(g, i) + (uint64_t)vram_rows * (i < 2 ? row : sc), h, bytes, copy), "tail fetch");
        });
        cu.check(cu.cuEventRecord(ready[g & 1], copy), "tail ready");
    }
    // Start copying what the first two global passes of the next forward (at context length len) need.
    void prefetch(int len) {
        if (!on() || len <= vram_rows || fetched == len) return;
        auto& cu = gpu->cu;
        cu.check(cu.cuEventRecord(stored, gpu->stream), "tail stored");
        cu.check(cu.cuStreamWaitEvent(copy, stored, 0), "tail stored");
        fetch(0, len); fetch(1, len);
        fetched = len;
    }
    // Around the attention kernel of global pass g.
    void before_attention(int g, int len) { if (on() && len > vram_rows) gpu->cu.check(gpu->cu.cuStreamWaitEvent(gpu->stream, ready[g & 1], 0), "tail wait"); }
    void after_attention(int g, int len) {
        if (!on() || len <= vram_rows) return;
        gpu->cu.check(gpu->cu.cuEventRecord(used[g & 1], gpu->stream), "tail used");
        if (g + 2 < PASSES) fetch(g + 2, len);
    }
};
