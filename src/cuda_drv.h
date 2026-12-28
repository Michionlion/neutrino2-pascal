#pragma once
#include "n2_launch.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <thread>

#ifdef N2_POLARIS
#include "hip_drv.h"
#else
// Minimal CUDA Driver API types (zero CUDA Toolkit headers needed at compile or runtime!)
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUgraph;
typedef void* CUgraphExec;
typedef void* CUgraphNode;
typedef uint64_t CUdeviceptr;

enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_NOT_READY = 600,
    CU_STREAM_CAPTURE_MODE_GLOBAL = 0,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
    CU_STREAM_CAPTURE_MODE_RELAXED = 2,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
    CU_CTX_SCHED_BLOCKING_SYNC = 0x04,
    CU_CTX_MAP_HOST = 0x08,
    CU_MEMHOSTALLOC_PORTABLE = 0x01,
    CU_MEMHOSTALLOC_DEVICEMAP = 0x02,
    CU_MEMHOSTALLOC_WRITECOMBINED = 0x04,
    CU_STREAM_NON_BLOCKING = 0x01,
    CU_EVENT_DEFAULT = 0x00,
    CU_EVENT_BLOCKING_SYNC = 0x01,
    CU_EVENT_DISABLE_TIMING = 0x02,
};

struct CudaDriver {
#ifdef _WIN32
    HMODULE dll = nullptr;
#else
    void* dll = nullptr;
#endif

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDriverGetVersion)(int*) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemHostGetDevicePointer_v2)(CUdeviceptr*, void*, unsigned int) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD32_v2)(CUdeviceptr, unsigned int, size_t) = nullptr;
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
#ifdef N2_BLACKWELL
    CUresult (*cuStreamCreateWithPriority)(CUstream*, unsigned int, int) = nullptr;
#endif
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamQuery)(CUstream) = nullptr;
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;

    // CUDA Graphs (Driver API 10.0+ — eliminates Windows WDDM kernel launch overhead!)
    CUresult (*cuStreamBeginCapture_v2)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (*cuGraphInstantiate_v2)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;
    bool has_graphs = false;

    template<typename T>
    void load_sym(T& fn, const char* name, bool optional = false) {
#ifdef _WIN32
        fn = reinterpret_cast<T>(GetProcAddress(dll, name));
#else
        fn = reinterpret_cast<T>(dlsym(dll, name));
#endif
        if (!fn && !optional) {
            throw std::runtime_error(std::string("Missing CUDA driver symbol: ") + name);
        }
    }

    void init() {
        if (dll) return;
#ifdef _WIN32
        dll = LoadLibraryA("nvcuda.dll");
        if (!dll) {
            throw std::runtime_error(
                "Could not load nvcuda.dll. Please install/update your NVIDIA GeForce driver.");
        }
#else
        const char* candidates[] = {
            "libcuda.so.1",
            "/usr/lib/wsl/lib/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "libcuda.so"
        };
        for (const char* path : candidates) {
            dll = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (dll) break;
        }
        if (!dll) {
            throw std::runtime_error(
                "Could not load libcuda.so.1. Please install/update your NVIDIA Linux driver.");
        }
#endif
        load_sym(cuInit, "cuInit");
        load_sym(cuDriverGetVersion, "cuDriverGetVersion");
        load_sym(cuDeviceGetCount, "cuDeviceGetCount");
        load_sym(cuDeviceGet, "cuDeviceGet");
        load_sym(cuDeviceGetName, "cuDeviceGetName");
        load_sym(cuDeviceGetAttribute, "cuDeviceGetAttribute");
        load_sym(cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2");
        load_sym(cuCtxCreate_v2, "cuCtxCreate_v2");
        load_sym(cuCtxDestroy_v2, "cuCtxDestroy_v2");
        load_sym(cuCtxSynchronize, "cuCtxSynchronize");
        load_sym(cuCtxSetCurrent, "cuCtxSetCurrent");
        load_sym(cuMemGetInfo_v2, "cuMemGetInfo_v2");
        load_sym(cuMemAlloc_v2, "cuMemAlloc_v2");
        load_sym(cuMemFree_v2, "cuMemFree_v2");
        load_sym(cuMemHostAlloc, "cuMemHostAlloc");
        load_sym(cuMemFreeHost, "cuMemFreeHost");
        load_sym(cuMemHostGetDevicePointer_v2, "cuMemHostGetDevicePointer_v2");
        load_sym(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2");
        load_sym(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2");
        load_sym(cuMemcpyDtoD_v2, "cuMemcpyDtoD_v2");
        load_sym(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2");
        load_sym(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2");
        load_sym(cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync_v2");
        load_sym(cuMemsetD8_v2, "cuMemsetD8_v2");
        load_sym(cuMemsetD8Async, "cuMemsetD8Async");
        load_sym(cuMemsetD32_v2, "cuMemsetD32_v2");
        load_sym(cuMemsetD32Async, "cuMemsetD32Async");
        load_sym(cuModuleLoadData, "cuModuleLoadData");
        load_sym(cuModuleLoadDataEx, "cuModuleLoadDataEx", true);
        load_sym(cuModuleUnload, "cuModuleUnload");
        load_sym(cuModuleGetFunction, "cuModuleGetFunction");
        load_sym(cuLaunchKernel, "cuLaunchKernel");
        load_sym(cuStreamCreate, "cuStreamCreate");
#ifdef N2_BLACKWELL
        load_sym(cuStreamCreateWithPriority, "cuStreamCreateWithPriority", true);
#endif
        load_sym(cuStreamDestroy_v2, "cuStreamDestroy_v2");
        load_sym(cuStreamSynchronize, "cuStreamSynchronize");
        load_sym(cuStreamQuery, "cuStreamQuery");
        load_sym(cuStreamWaitEvent, "cuStreamWaitEvent");
        load_sym(cuEventCreate, "cuEventCreate");
        load_sym(cuEventDestroy_v2, "cuEventDestroy_v2");
        load_sym(cuEventRecord, "cuEventRecord");
        load_sym(cuEventSynchronize, "cuEventSynchronize");
        load_sym(cuEventElapsedTime, "cuEventElapsedTime");
        load_sym(cuGetErrorString, "cuGetErrorString", true);

        load_sym(cuStreamBeginCapture_v2, "cuStreamBeginCapture_v2", true);
        load_sym(cuStreamEndCapture, "cuStreamEndCapture", true);
        load_sym(cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags", true);
        load_sym(cuGraphInstantiate_v2, "cuGraphInstantiate_v2", true);
        load_sym(cuGraphLaunch, "cuGraphLaunch", true);
        load_sym(cuGraphExecDestroy, "cuGraphExecDestroy", true);
        load_sym(cuGraphDestroy, "cuGraphDestroy", true);
        has_graphs = (cuStreamBeginCapture_v2 && cuStreamEndCapture && cuGraphLaunch &&
                      cuGraphExecDestroy && cuGraphDestroy &&
                      (cuGraphInstantiateWithFlags || cuGraphInstantiate_v2));

        check(cuInit(0), "cuInit");
    }

    void check(CUresult rc, const char* what) const {
        if (rc != CUDA_SUCCESS) {
            const char* msg = "unknown CUDA error";
            if (cuGetErrorString) cuGetErrorString(rc, &msg);
            char buf[512];
            snprintf(buf, sizeof(buf), "CUDA error in %s: %s (code %d)", what, msg ? msg : "?", rc);
            throw std::runtime_error(buf);
        }
    }
};
#endif

struct GpuInfo {
    int device_index = 0;
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int driver_version = 0;
    size_t total_vram = 0;
    size_t free_vram = 0;
    double est_bw_gbs = 0.0;

    std::string arch() const {
#ifdef N2_POLARIS
        return "gfx803";
#else
        return "sm_" + std::to_string(cc_major) + std::to_string(cc_minor);
#endif
    }
};

struct GpuContext {
#ifdef N2_POLARIS
    HipDriver cu;
#else
    CudaDriver cu;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    bool owns_context = true;
#endif
    CUstream stream = nullptr;
    CUmodule mod = nullptr;                 // the model\'s kernels
    std::vector<CUmodule> modules;
    GpuInfo info;

    // Strict VRAM budget enforcement (for GTX 1060 6GB mobile guarantee & 4070 Ti simulation!)
    uint64_t vram_cap_bytes = 0;       // 0 = unlimited
    static constexpr uint64_t VRAM_HEADROOM_MIB = 176;
    uint64_t vram_allocated = 0;
    uint64_t vram_peak = 0;
    uint64_t host_pinned_allocated = 0;

    struct AllocRec { CUdeviceptr ptr; size_t sz; std::string tag; };
    struct HostRec { void* host; CUdeviceptr dev; size_t sz; std::string tag; };
    bool sealed = false;               // startup is over: any further allocation is a bug (see Neutrino2Engine::warm_up)
    std::vector<AllocRec> allocs;
    std::vector<HostRec> host_allocs;

    void init(int dev_idx = 0, uint64_t cap_mib = 0) {
#ifdef N2_POLARIS
        const auto p = cu.init(dev_idx);
        info.device_index = dev_idx;
        info.name = p.name;
        info.sm_count = p.multiProcessorCount;
        cu.check(hipDriverGetVersion(&info.driver_version), "hipDriverGetVersion");
        // ROCm reports the GDDR5 command clock on Polaris (four transfers per cycle).
        info.est_bw_gbs = p.memoryClockRate * 4.0 * (p.memoryBusWidth / 8.0) / 1e6;
#else
        cu.init();
        int count = 0;
        cu.check(cu.cuDeviceGetCount(&count), "cuDeviceGetCount");
        if (count <= 0) throw std::runtime_error("No NVIDIA CUDA GPU detected.");
        if (dev_idx < 0 || dev_idx >= count)
            throw std::runtime_error("--device " + std::to_string(dev_idx) + ": there are " + std::to_string(count) + " CUDA GPUs, numbered from 0");

        info.device_index = dev_idx;
        cu.check(cu.cuDriverGetVersion(&info.driver_version), "cuDriverGetVersion");
        cu.check(cu.cuDeviceGet(&dev, dev_idx), "cuDeviceGet");
        char name_buf[256] = {};
        cu.check(cu.cuDeviceGetName(name_buf, sizeof(name_buf), dev), "cuDeviceGetName");
        info.name = name_buf;
        cu.check(cu.cuDeviceGetAttribute(&info.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "cc_major");
        cu.check(cu.cuDeviceGetAttribute(&info.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "cc_minor");
        cu.check(cu.cuDeviceGetAttribute(&info.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "sm_count");
        cu.check(cu.cuDeviceTotalMem_v2(&info.total_vram, dev), "cuDeviceTotalMem");

        int mem_khz = 0, bus_bits = 0;
        cu.cuDeviceGetAttribute(&mem_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
        cu.cuDeviceGetAttribute(&bus_bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
        if (mem_khz > 0 && bus_bits > 0) {
            info.est_bw_gbs = (double)mem_khz * 1e3 * 2.0 * ((double)bus_bits / 8.0) / 1e9;
        }

        // The CPU sleeps while it waits. In a laptop it shares a cooler with the GPU, and a core that spins costs the GPU its clocks.
        cu.check(cu.cuCtxCreate_v2(&ctx, CU_CTX_SCHED_BLOCKING_SYNC | CU_CTX_MAP_HOST, dev), "cuCtxCreate");
#endif
        cu.check(cu.cuMemGetInfo_v2(&info.free_vram, &info.total_vram), "cuMemGetInfo");
        cu.check(cu.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");

        if (cap_mib > 0) {
            vram_cap_bytes = cap_mib * 1024ULL * 1024ULL;
        } else {
            // Use what is free now, minus room for the kernels' code and the driver's own allocations
            vram_cap_bytes = info.free_vram > (1024ULL << 20) ? info.free_vram - (VRAM_HEADROOM_MIB << 20) : info.free_vram;
        }
    }

    // Borrow the owner's context and model module. Streams, graphs, temporary
    // modules (e.g. vision) and allocations belong to this session alone.
    void attach(const GpuContext& owner, uint64_t budget, [[maybe_unused]] bool prefer_decode = false) {
#ifdef N2_POLARIS
        if (stream || !owner.stream || !owner.mod || !budget) throw std::logic_error("invalid session attachment");
        info = owner.info;
        make_current();  // HIP's current device is per thread.
#else
        if (ctx || !owner.ctx || !owner.mod || !budget) throw std::logic_error("invalid session attachment");
        cu = owner.cu;
        dev = owner.dev;
        info = owner.info;
        owns_context = false;
        ctx = owner.ctx;
#endif
        mod = owner.mod;
        vram_cap_bytes = budget;
        CUstream s = nullptr;
#ifdef N2_BLACKWELL
        // A scheduling hint within this context. CUDA clamps -1 to the
        // supported range. Ordinary slot and prefill streams stay at zero.
        if (prefer_decode && cu.cuStreamCreateWithPriority)
            cu.check(cu.cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, -1), "grouped decode stream");
        else
#endif
            cu.check(cu.cuStreamCreate(&s, CU_STREAM_NON_BLOCKING), "slot stream");
        stream = s;
    }

    void load_module(const unsigned char* native, size_t native_sz, const unsigned char* ptx, size_t ptx_sz) {
        mod = open_module(native, native_sz, ptx, ptx_sz);
    }

    CUmodule open_module(const unsigned char* native, size_t native_sz, const unsigned char* ptx, size_t ptx_sz) {
        CUmodule m = nullptr;
#ifdef N2_POLARIS
        if (!native || !native_sz) throw std::runtime_error("Missing embedded gfx803 code object.");
        cu.check(cu.cuModuleLoadData(&m, native), "hipModuleLoadData(gfx803)");
        modules.push_back(m);
        return m;
#else
        // Use the native module on the selected target. Keep PTX for newer devices.
        const int cc = 10 * info.cc_major + info.cc_minor;
        if (BLACKWELL && cc < 120)
            throw std::runtime_error("Blackwell build requires sm_120 or newer. Use the Pascal build on earlier GPUs.");
        if (cc == (BLACKWELL ? 120 : 61) && native && native_sz > 0) {
            CUresult rc = cu.cuModuleLoadData(&m, native);
            if (rc == CUDA_SUCCESS) { modules.push_back(m); return m; }
        }
        if (ptx && ptx_sz > 0) {
            // Ensure null-terminated PTX string
            std::vector<char> ptx_buf(ptx_sz + 1, 0);
            memcpy(ptx_buf.data(), ptx, ptx_sz);
            cu.check(cu.cuModuleLoadData(&m, ptx_buf.data()), "cuModuleLoadData(PTX)");
            modules.push_back(m);
            return m;
        }
        throw std::runtime_error("Failed to load embedded CUDA module.");
#endif
    }

    // One slot per launch shape. An attempted capture without an executable falls
    // back to ordinary launches for the rest of the session.
    struct Graph {
        GpuContext* owner = nullptr;
        CUgraphExec exec = nullptr;
        size_t launches = 0;
        Graph() = default;
        Graph(const Graph&) = delete;
        Graph& operator=(const Graph&) = delete;
        ~Graph() { if (exec) owner->cu.cuGraphExecDestroy(exec); }
    };

    template<class Emit>
    bool replay(Graph& slot, Emit emit) {
        if (!cu.has_graphs) return false;
        if (!slot.owner) {
            slot.owner = this;
            cu.check(cu.cuStreamSynchronize(stream), "pre-capture sync");
            if (cu.cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return false;
            CUgraph g = nullptr;
            try { emit(); }
            catch (...) {
                cu.cuStreamEndCapture(stream, &g);
                if (g) cu.cuGraphDestroy(g);
                throw;
            }
            CUresult rc = cu.cuStreamEndCapture(stream, &g);
            if (rc == CUDA_SUCCESS && g) {
                // A driver may set a non-null handle even when instantiation fails.
                CUgraphExec exec = nullptr;
                rc = cu.cuGraphInstantiateWithFlags ? cu.cuGraphInstantiateWithFlags(&exec, g, 0ULL)
                                                    : cu.cuGraphInstantiate_v2(&exec, g, nullptr, nullptr, 0);
                if (rc == CUDA_SUCCESS) slot.exec = exec;
            }
            if (g) cu.cuGraphDestroy(g);
        }
        if (!slot.exec) return false;
        const CUresult rc = cu.cuGraphLaunch(slot.exec, stream);
        if (rc != CUDA_SUCCESS) {
            // The failing stream may have done work. Propagate this error and
            // use ordinary launches for subsequent requests on this slot.
            cu.cuGraphExecDestroy(slot.exec);
            slot.exec = nullptr;
            cu.check(rc, "graph launch");
        }
        ++slot.launches;
        return true;
    }

    // Needed once on every other thread that uses the engine: allocations act on the calling thread's context.
    CUresult set_current() {
#ifdef N2_POLARIS
        return hipSetDevice(info.device_index);
#else
        return cu.cuCtxSetCurrent(ctx);
#endif
    }
    void make_current() { cu.check(set_current(), "set current GPU"); }

    // After some errors (an illegal access, a launch timeout) every later call in the context fails too.
    bool lost() { return set_current() != CUDA_SUCCESS || cu.cuStreamSynchronize(stream) != CUDA_SUCCESS; }

    // Wait until everything in the stream is done.
    void wait(CUstream s, const char* what) {
#ifndef _WIN32      // Short naps are over sooner after the end than the driver's sleep. On Windows they are too long.
        CUresult r;
        while ((r = cu.cuStreamQuery(s)) == CUDA_ERROR_NOT_READY) std::this_thread::sleep_for(std::chrono::microseconds(20));
        cu.check(r, what);
#else
        cu.check(cu.cuStreamSynchronize(s), what);
#endif
    }

    CUfunction get_fn(const char* name, CUmodule from = nullptr) {
        CUfunction fn = nullptr;
        cu.check(cu.cuModuleGetFunction(&fn, from ? from : mod, name), name);
        return fn;
    }

    bool can_alloc(size_t bytes) const {
        if (vram_cap_bytes == 0) return true;
        return (vram_allocated + bytes) <= vram_cap_bytes;
    }

    void check_open(const char* tag) const { if (sealed) throw std::runtime_error(std::string("allocation after startup: ") + tag); }

    CUdeviceptr alloc(size_t bytes, const char* tag = "buf") {
        check_open(tag);
        if (bytes == 0) bytes = 256;
        // Align to 256 bytes
        bytes = (bytes + 255ULL) & ~255ULL;
        if (vram_cap_bytes > 0 && (vram_allocated + bytes) > vram_cap_bytes) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                "VRAM budget exceeded allocating %s (%.1f MiB): used=%.1f MiB + req=%.1f MiB > cap=%.1f MiB",
                tag, bytes / 1048576.0, vram_allocated / 1048576.0, bytes / 1048576.0,
                vram_cap_bytes / 1048576.0);
            throw std::runtime_error(msg);
        }
        CUdeviceptr p = 0;
        cu.check(cu.cuMemAlloc_v2(&p, bytes), tag);
        try { allocs.push_back({p, bytes, tag}); }
        catch (...) { cu.cuMemFree_v2(p); throw; }
        vram_allocated += bytes;
        if (vram_allocated > vram_peak) vram_peak = vram_allocated;
        return p;
    }

    // Zero-copy pinned host memory mapped into GPU address space (for graceful overflow on cluttered 6GB laptops!)
    CUdeviceptr alloc_mapped_host(size_t bytes, void** out_host, const char* tag = "host_map") {
        check_open(tag);
        if (bytes == 0) bytes = 256;
        bytes = (bytes + 255ULL) & ~255ULL;
        void* hptr = nullptr;
        cu.check(cu.cuMemHostAlloc(&hptr, bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE), tag);
        CUdeviceptr dptr = 0;
        const CUresult rc = cu.cuMemHostGetDevicePointer_v2(&dptr, hptr, 0);
        if (rc != CUDA_SUCCESS) {
            cu.cuMemFreeHost(hptr);
            cu.check(rc, "cuMemHostGetDevicePointer");
        }
        try { host_allocs.push_back({hptr, dptr, bytes, tag}); }
        catch (...) { cu.cuMemFreeHost(hptr); throw; }
        host_pinned_allocated += bytes;
        if (out_host) *out_host = hptr;
        return dptr;
    }

    void free_all() {
#ifdef N2_POLARIS
        if (!stream) return;
        (void)set_current();
#else
        if (!ctx) return;
#endif
        if (stream) cu.cuStreamSynchronize(stream);
        for (auto& a : allocs) cu.cuMemFree_v2(a.ptr);
        allocs.clear();
        for (auto& h : host_allocs) cu.cuMemFreeHost(h.host);
        host_allocs.clear();
        vram_allocated = 0;
        host_pinned_allocated = 0;
        for (CUmodule m : modules) cu.cuModuleUnload(m);
        modules.clear(); mod = nullptr;
        if (stream) { cu.cuStreamDestroy_v2(stream); stream = nullptr; }
#ifndef N2_POLARIS
        if (owns_context) cu.cuCtxDestroy_v2(ctx);
        ctx = nullptr;
#endif
    }

    ~GpuContext() { free_all(); }
};
