#pragma once
#include <hip/hip_runtime.h>

// The packed model and reductions use groups of 32. Two independent groups
// run in lockstep in each gfx803 wave. The callers only read active lanes.
template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned, T v, int src) { return __shfl(v, src, 32); }

// The butterfly partners are fixed after unrolling. DPP swaps adjacent
// lanes or pairs and rotates a 16-lane row by eight. DS swizzles handle
// the other two strides within each independent group of 32.
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned, T v, int m) {
    if constexpr (sizeof(T) == 4) {
        const int x = __builtin_bit_cast(int, v);
        if (__builtin_constant_p(m)) switch (m) {
        case 1:  return __builtin_bit_cast(T, __builtin_amdgcn_mov_dpp(x, 0xb1, 15, 15, false));
        case 2:  return __builtin_bit_cast(T, __builtin_amdgcn_mov_dpp(x, 0x4e, 15, 15, false));
        case 4:  return __builtin_bit_cast(T, __builtin_amdgcn_ds_swizzle(x, 4 << 10 | 31));
        case 8:  return __builtin_bit_cast(T, __builtin_amdgcn_mov_dpp(x, 0x128, 15, 15, false));
        case 16: return __builtin_bit_cast(T, __builtin_amdgcn_ds_swizzle(x, 16 << 10 | 31));
        }
    }
    return __shfl_xor(v, m, 32);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned, T v, int d, int width = 32) { return __shfl_down(v, d, width); }
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned, T v, int d) { return __shfl_up(v, d, 32); }

__device__ __forceinline__ unsigned __ballot_sync(unsigned mask, int pred) {
    return (unsigned)(__ballot(pred) >> (__lane_id() & 32)) & mask;
}

// Order reads and writes to the group's region of LDS, including when
// only one group is active. A workgroup barrier would deadlock there.
__device__ __forceinline__ void __syncwarp() {
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
    __builtin_amdgcn_wave_barrier();
}

// Only lane zero reads warp_sum. Exchange the two 16-lane rows of each
// group, then finish the same reduction tree with row-local DPP shifts.
__device__ __forceinline__ float warp_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 16 << 10 | 31));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x100 + 8, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x100 + 4, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x100 + 2, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x100 + 1, 15, 15, false));
    return v;
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return (float)__builtin_bit_cast(_Float16, h);
}
__device__ __forceinline__ uint16_t f2h(float f) {
    return __builtin_bit_cast(uint16_t, (_Float16)f);
}

// The four signed byte products fit exactly in gfx803's integer MADs.
__device__ __forceinline__ int __dp4a(int a, int b, int acc) {
    #pragma unroll
    for (int i = 0; i < 32; i += 8) acc += (int8_t)(a >> i) * (int8_t)(b >> i);
    return acc;
}
