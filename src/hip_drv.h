#pragma once
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <stdexcept>
#include <string>

// The engine uses the CUDA Driver API's names and byte-addressed 64-bit pointers.
// Bind the operations it uses directly to HIP, converting addresses only at this boundary.
using CUresult = hipError_t;
using CUdeviceptr = uint64_t;
using CUmodule = hipModule_t;
using CUfunction = hipFunction_t;
using CUstream = hipStream_t;
using CUevent = hipEvent_t;
using CUgraph = hipGraph_t;
using CUgraphExec = hipGraphExec_t;
static_assert(sizeof(CUdeviceptr) == sizeof(hipDeviceptr_t));

constexpr auto CUDA_SUCCESS = hipSuccess;
constexpr auto CUDA_ERROR_NOT_READY = hipErrorNotReady;
constexpr auto CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = hipStreamCaptureModeThreadLocal;
constexpr auto CU_STREAM_NON_BLOCKING = hipStreamNonBlocking;
constexpr auto CU_EVENT_DEFAULT = hipEventDefault;
constexpr auto CU_EVENT_BLOCKING_SYNC = hipEventBlockingSync;
constexpr auto CU_EVENT_DISABLE_TIMING = hipEventDisableTiming;
constexpr auto CU_MEMHOSTALLOC_PORTABLE = hipHostMallocPortable;
constexpr auto CU_MEMHOSTALLOC_DEVICEMAP = hipHostMallocMapped;

struct HipDriver {
    static void check(CUresult rc, const char* what) {
        if (rc != hipSuccess)
            throw std::runtime_error(std::string("HIP error in ") + what + ": " +
                                     hipGetErrorString(rc) + " (code " + std::to_string(rc) + ")");
    }

    static hipDeviceProp_t init(int index) {
        int count = 0;
        check(hipGetDeviceCount(&count), "hipGetDeviceCount");
        if (index < 0 || index >= count)
            throw std::runtime_error("--device " + std::to_string(index) + ": there are " +
                                     std::to_string(count) + " HIP GPUs, numbered from 0");
        hipDeviceProp_t p{};
        check(hipGetDeviceProperties(&p, index), "hipGetDeviceProperties");
        if (std::string(p.gcnArchName) != "gfx803" || p.warpSize != 64)
            throw std::runtime_error(std::string("Polaris requires gfx803 wave64, found ") + p.gcnArchName);
        check(hipSetDevice(index), "hipSetDevice");
        check(hipSetDeviceFlags(hipDeviceScheduleBlockingSync | hipDeviceMapHost), "hipSetDeviceFlags");
        return p;
    }

    static constexpr auto cuModuleLoadData = hipModuleLoadData;
    static constexpr auto cuModuleUnload = hipModuleUnload;
    static constexpr auto cuModuleGetFunction = hipModuleGetFunction;
    static constexpr auto cuLaunchKernel = hipModuleLaunchKernel;
    static constexpr auto cuStreamCreate = hipStreamCreateWithFlags;
    static constexpr auto cuStreamDestroy_v2 = hipStreamDestroy;
    static constexpr auto cuStreamSynchronize = hipStreamSynchronize;
    static constexpr auto cuStreamQuery = hipStreamQuery;
    static constexpr auto cuStreamWaitEvent = hipStreamWaitEvent;
    static constexpr auto cuEventCreate = hipEventCreateWithFlags;
    static constexpr auto cuEventDestroy_v2 = hipEventDestroy;
    static constexpr auto cuEventRecord = hipEventRecord;
    static constexpr auto cuEventSynchronize = hipEventSynchronize;
    static constexpr auto cuEventElapsedTime = hipEventElapsedTime;

    bool has_graphs = true;
    static constexpr auto cuStreamBeginCapture_v2 = hipStreamBeginCapture;
    static constexpr auto cuStreamEndCapture = hipStreamEndCapture;
    decltype(&hipGraphInstantiateWithFlags) cuGraphInstantiateWithFlags = hipGraphInstantiateWithFlags;
    static constexpr auto cuGraphInstantiate_v2 = hipGraphInstantiate;
    static constexpr auto cuGraphLaunch = hipGraphLaunch;
    static constexpr auto cuGraphExecDestroy = hipGraphExecDestroy;
    static constexpr auto cuGraphDestroy = hipGraphDestroy;

    static constexpr auto cuMemGetInfo_v2 = hipMemGetInfo;
    static constexpr auto cuMemFreeHost = hipHostFree;
    static CUresult cuMemHostAlloc(void** host, size_t n, unsigned flags) {
        return hipHostMalloc(host, n, flags);
    }
    static CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* out, void* host, unsigned flags) {
        void* p = nullptr;
        auto rc = hipHostGetDevicePointer(&p, host, flags);
        *out = reinterpret_cast<CUdeviceptr>(p);
        return rc;
    }
    static CUresult cuMemAlloc_v2(CUdeviceptr* out, size_t n) {
        void* p = nullptr;
        auto rc = hipMalloc(&p, n);
        *out = reinterpret_cast<CUdeviceptr>(p);
        return rc;
    }
    static void* ptr(CUdeviceptr p) { return reinterpret_cast<void*>(p); }
    static CUresult cuMemFree_v2(CUdeviceptr p) { return hipFree(ptr(p)); }
    static CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void* src, size_t n) {
        return hipMemcpy(ptr(dst), src, n, hipMemcpyHostToDevice);
    }
    static CUresult cuMemcpyDtoH_v2(void* dst, CUdeviceptr src, size_t n) {
        return hipMemcpy(dst, ptr(src), n, hipMemcpyDeviceToHost);
    }
    static CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void* src, size_t n, CUstream s) {
        return hipMemcpyAsync(ptr(dst), src, n, hipMemcpyHostToDevice, s);
    }
    static CUresult cuMemcpyDtoHAsync_v2(void* dst, CUdeviceptr src, size_t n, CUstream s) {
        return hipMemcpyAsync(dst, ptr(src), n, hipMemcpyDeviceToHost, s);
    }
    static CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
        return hipMemcpyAsync(ptr(dst), ptr(src), n, hipMemcpyDeviceToDevice, s);
    }
    static CUresult cuMemsetD8Async(CUdeviceptr dst, unsigned char value, size_t n, CUstream s) {
        return hipMemsetD8Async(ptr(dst), value, n, s);
    }
    static CUresult cuMemsetD32Async(CUdeviceptr dst, unsigned value, size_t n, CUstream s) {
        return hipMemsetD32Async(ptr(dst), static_cast<int>(value), n, s);
    }
};
