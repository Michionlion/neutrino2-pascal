// CPU-only regression tests of the common GPU context. Use the dynamically
// bound CUDA entry points as test doubles, without loading a GPU driver.
#include "cuda_drv.h"
#include <cassert>

int main() {
    GpuContext gpu;
    auto& cu = gpu.cu;
    static int attempts, launches, destroyed, released;
    cu.cuStreamSynchronize = [](CUstream) { return 0; };
    cu.cuStreamBeginCapture_v2 = [](CUstream, int) { ++attempts; return 0; };
    cu.cuStreamEndCapture = [](CUstream, CUgraph* g) { *g = (CUgraph)&attempts; return 0; };
    cu.cuGraphDestroy = [](CUgraph) { ++destroyed; return 0; };
    cu.cuGraphLaunch = [](CUgraphExec, CUstream) { ++launches; return 0; };
    cu.cuGraphExecDestroy = [](CUgraphExec) { ++released; return 0; };
    cu.cuGraphInstantiateWithFlags = [](CUgraphExec* e, CUgraph, unsigned long long) {
        *e = (CUgraphExec)&launches;
        return 2;   // out of memory, with a non-null handle
    };
    int emits = 0;
    auto emit = [&] { ++emits; };
    {
        GpuContext::Graph failed, working;
        assert(!gpu.replay(failed, emit) && emits == 0);   // graphs unavailable
        cu.has_graphs = true;
        for (int i = 0; i < 4; ++i) if (!gpu.replay(failed, emit)) emit();
        assert(emits == 5 && attempts == 1 && destroyed == 1 && !launches);
        cu.cuGraphInstantiateWithFlags = nullptr;
        cu.cuGraphInstantiate_v2 = [](CUgraphExec* e, CUgraph, CUgraphNode*, char*, size_t) {
            *e = (CUgraphExec)&launches;
            return 0;
        };
        for (int i = 0; i < 4; ++i) assert(gpu.replay(working, emit));
        assert(emits == 6 && attempts == 2 && destroyed == 2 && launches == 4);
        assert(!gpu.replay(failed, emit) && attempts == 2);
        cu.cuGraphLaunch = [](CUgraphExec, CUstream) { ++launches; return 400; };
        try { gpu.replay(working, emit); assert(false); } catch (const std::runtime_error&) {}
        assert(working.launches == 4 && launches == 5 && released == 1 && emits == 6);
        for (int i = 0; i < 2; ++i) if (!gpu.replay(working, emit)) emit();
        assert(launches == 5 && attempts == 2 && emits == 8);
    }
    assert(released == 1);

    static int freed;
    cu.cuMemHostAlloc = [](void** p, size_t, unsigned) { *p = &freed; return 0; };
    cu.cuMemHostGetDevicePointer_v2 = [](CUdeviceptr*, void*, unsigned) { return 2; };
    cu.cuMemFreeHost = [](void* p) { assert(p == &freed); ++freed; return 0; };
    try { gpu.alloc_mapped_host(256, nullptr); assert(false); } catch (const std::runtime_error&) {}
    assert(freed == 1 && gpu.host_allocs.empty() && !gpu.host_pinned_allocated);
    puts("graph capture, direct fallback and mapped allocation rollback passed");
}
