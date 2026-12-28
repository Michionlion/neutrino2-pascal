// Standalone Blackwell/Polaris test of two decode streams over one set of weights, driven by one host thread.
// No HTTP, prefix sharing, drafting or K/V spill.
#include "n2_engine.h"
#include <charconv>

#if !defined(N2_BLACKWELL) && !defined(N2_POLARIS)
#error Build test_slots.cpp with --target blackwell or --target polaris
#endif

namespace {
using Engine = Neutrino2Engine;
using Tokens = std::vector<uint32_t>;
using Logits = std::vector<float>;
constexpr int Context = POLARIS ? 8192 : 16384, Chunk = 512;
// Exercise both short and regular Q8 decode on Polaris without repeating a long prefill 13 times.
constexpr int LongPrompt = POLARIS ? 257 : 2049;
constexpr uint64_t MiB = 1ULL << 20, Reserve = 2048 * MiB, Limit = 12288 * MiB;

void require(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

uint64_t slot_budget() {
    return Engine::estimate_kv_and_scratch_bytes(Context, KV_Q8) + Engine::chunk_scratch_bytes(Chunk);
}

uint64_t model_budget(uint64_t available, uint64_t file_bytes) {
    const uint64_t total = available > Reserve ? std::min(Limit, available - Reserve) : 0;
    const uint64_t slots = 2 * slot_budget();
    // Counting the entire weights file is conservative because embeddings stay on the CPU.
    require(total > slots && file_bytes <= total - slots, "insufficient VRAM for resident model, two contexts and 2 GiB reserve");
    return total - slots;
}

// An engine with its own stream, buffers, graphs and events in the owner's context.
struct Slot : Engine {
    // Attach after construction so even a partial startup drains on the way out.
    void attach(const GpuContext& owner, const Neutrino2Weights& model) {
        attach_session(owner, model, Context, KV_Q8, Chunk, slot_budget());
    }
};

void check_isolation(const Slot& a, const Slot& b, const Neutrino2Weights& model) {
    require(a.W.embeddings == model.embeddings && b.W.embeddings == model.embeddings, "embeddings were copied");
    require(a.gpu.stream != b.gpu.stream && a.d_pos != b.d_pos &&
            a.passes[5].k_cache != b.passes[5].k_cache && a.C.start != b.C.start &&
            a.h_argmax_id != b.h_argmax_id && a.embed_read != b.embed_read, "bad slot isolation");
}

Tokens prompt(size_t n) {
    Tokens ids(n, 3575);
    ids[0] = 200001;
    ids[1] = 200004;
    // Distinct contents as well as lengths. Cycle public README token IDs in the long prompt.
    constexpr uint32_t words[] = { 2, 220, 38320, 2877, 12, 17, 170720, 196976, 63, 1282, 62, 70063, 63, 8 };
    if (n == LongPrompt) for (size_t i = 2; i < n; ++i) ids[i] = words[(i - 2) % std::size(words)];
    return ids;
}

struct Request {
    Slot& slot;
    const Tokens& prompt;
    Tokens ids{};
    Logits first{}, last{};
    size_t direct_start = 0, decode_start = 0;
};

Logits snapshot(Slot& slot, uint32_t id) {
    Logits v(Engine::VOCAB);
    // The preceding greedy read already synchronized this nonblocking stream.
    auto& cu = slot.gpu.cu;
    cu.check(cu.cuMemcpyDtoH_v2(v.data(), slot.head_out.logits, v.size() * sizeof(float)), "read logits");
    require(std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); }), "nonfinite logit");
    require(id == size_t(std::max_element(v.begin(), v.end()) - v.begin()), "GPU argmax disagrees with logits");
    return v;
}

bool identical(const Logits& a, const Logits& b) {
    return a.size() == Engine::VOCAB && a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

void compare(const Request& ref, const Request& test) {
    const auto suffix = " for prompt length " + std::to_string(ref.prompt.size());
    require(identical(ref.first, test.first), "prefill logits differ" + suffix);
    require(ref.ids == test.ids, "greedy IDs differ" + suffix);
    require(identical(ref.last, test.last), "final decode logits differ" + suffix);
}

// Turns: a slot's token is read before the other slot starts, as when requests share one engine.
// Queued: both are submitted at once, but the GPU finishes the first before it starts the second.
// Together: both are submitted at once and may overlap.
// Queued adds an event and orders the second upload as well as the decode.
enum Mode { Turns, Queued, Together };
constexpr const char* Modes[] = { "turns", "queued", "together" };

// Read the prompts one after the other, then time only the greedy decode steps.
double measure(std::initializer_list<Request*> jobs, int steps, Mode mode) {
    for (auto* r : jobs) {
        auto& s = r->slot;
        require(steps > 0 && steps < s.max_seq && r->prompt.size() <= size_t(s.max_seq - steps), "context exceeded");
        r->ids.reserve(steps + 1);
        r->ids.push_back(s.prefill(r->prompt));
        r->first = snapshot(s, r->ids.back());
        r->direct_start = s.graph_direct.launches;
        r->decode_start = s.graph_decode.launches;
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        Slot* before = nullptr;
        for (auto* r : jobs) {
            auto& s = r->slot;
            auto& cu = s.gpu.cu;
            if (mode == Queued && before) {
                // Moving this event to the end of the step only makes the embedding ring wait longer.
                cu.check(cu.cuEventRecord(before->embed_read, before->gpu.stream), "end of step");
                cu.check(cu.cuStreamWaitEvent(s.gpu.stream, before->embed_read, 0), "queue behind the other slot");
            }
            s.forward_1tok(r->ids.back(), true, nullptr, false);
            (void)cu.cuStreamQuery(s.gpu.stream);       // Windows may hold work back until somebody asks for it
            if (mode == Turns) r->ids.push_back(s.read_head(nullptr));
            before = &s;
        }
        if (mode != Turns) for (auto* r : jobs) r->ids.push_back(r->slot.read_head(nullptr));
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (auto* r : jobs) {
        auto& s = r->slot;
        r->last = snapshot(s, r->ids.back());
        int32_t pos = -1;
        auto& cu = s.gpu.cu;
        cu.check(cu.cuMemcpyDtoH_v2(&pos, s.d_pos, sizeof(pos)), "read position");
        require(pos == s.pos && size_t(pos) == r->prompt.size() + steps && s.kv_tokens.size() == size_t(pos)
                && std::equal(r->prompt.begin(), r->prompt.end(), s.kv_tokens.begin())
                && std::equal(r->ids.begin(), r->ids.end() - 1, s.kv_tokens.begin() + r->prompt.size()),
                "session history or GPU position mismatch");
        const int direct = POLARIS ? std::clamp(n2_launch::GqaDirectKeys - (int)r->prompt.size(), 0, steps) : 0;
        require(s.graph_direct.launches - r->direct_start == size_t(direct) &&
                s.graph_decode.launches - r->decode_start == size_t(steps - direct), "unexpected decode graph counts");
    }
    return seconds;
}

double free_mib(GpuContext& owner) {
    size_t available = 0, total = 0;
    owner.cu.check(owner.cu.cuMemGetInfo_v2(&available, &total), "check headroom");
    require(available >= Reserve, "less than 2 GiB of VRAM left");
    return available / double(MiB);
}

void benchmark(const std::string& path, int steps) {
    const auto bytes = std::filesystem::file_size(path);
    GpuContext owner;
    owner.init();
    require(owner.info.arch() == (POLARIS ? "gfx803" : "sm_120") && owner.cu.has_graphs,
            POLARIS ? "test requires gfx803 and HIP graphs" : "test requires SM120 and CUDA graphs");
    owner.vram_cap_bytes = model_budget(owner.info.free_vram, bytes);
    owner.load_module(g_n2_native, g_n2_native_len, nullptr, 0);  // native or fail
    Neutrino2Weights model;
    model.load(path, owner, 0);
    require(!model.offloaded_moe_layers && owner.host_allocs.empty(), "weight spill is unsupported");
#ifdef N2_POLARIS
    owner.cu.check(hipDeviceSynchronize(), "finish weight uploads");
#else
    owner.cu.check(owner.cu.cuCtxSynchronize(), "finish weight uploads");
#endif
    owner.sealed = true;

    Slot a, b;  // destroyed before the owner of the weights, module and context
    a.attach(owner, model);
    b.attach(owner, model);
    check_isolation(a, b, model);
    a.warm_up();
    b.warm_up();
    require(a.graph_decode.exec && b.graph_decode.exec && a.graph_decode.exec != b.graph_decode.exec,
            "two separate decode graphs required");
    if constexpr (POLARIS)
        require(a.graph_direct.exec && b.graph_direct.exec && a.graph_direct.exec != b.graph_direct.exec,
                "two separate short decode graphs required");
    printf("[slots] %s %s native driver=%d Q8 ctx=%d chunk=%d model=%.1f MiB slots=%.1f+%.1f MiB free=%.1f MiB\n",
           owner.info.name.c_str(), owner.info.arch().c_str(), owner.info.driver_version, Context, Chunk,
           owner.vram_allocated / double(MiB),
           a.gpu.vram_allocated / double(MiB), b.gpu.vram_allocated / double(MiB), free_mib(owner));

    const auto x = prompt(128), y = prompt(LongPrompt);
    Request ref_x{a, x}, ref_y{a, y};
    const double sx = measure({&ref_x}, steps, Turns), sy = measure({&ref_y}, steps, Turns);
    printf("[slots] alone, once: %.3f ms/token after %zu prompt tokens, %.3f after %zu\n", sx * 1e3 / steps, x.size(), sy * 1e3 / steps, y.size());
    require(!identical(ref_x.first, ref_y.first), "reference prompts are indistinguishable");
    // Out and back, so that a clock that rises or falls steadily favours no mode.
    constexpr Mode order[] = { Turns, Queued, Together, Together, Queued, Turns };
    for (bool swap : {false, true}) {
        double ms[3][2] = {};
        for (int i = 0; i < 6; ++i) {
            Request run_x{swap ? b : a, x}, run_y{swap ? a : b, y};
            ms[order[i]][i / 3] = measure({&run_x, &run_y}, steps, order[i]) * 1e3 / steps;
            compare(ref_x, run_x);
            compare(ref_y, run_y);
        }
        for (Mode m : { Turns, Queued, Together })
            printf("[slots] swapped=%d %-8s %.3f and %.3f ms for a token of each slot, %.2f tok/s in all\n",
                   int(swap), Modes[m], ms[m][0], ms[m][1], 4e3 / (ms[m][0] + ms[m][1]));
        auto gain = [&](Mode from, Mode to) { return (ms[from][0] + ms[from][1]) / (ms[to][0] + ms[to][1]); };
        printf("[slots] swapped=%d together vs turns %.3fx (out %.3fx, back %.3fx), queued vs turns %.3fx, together vs queued %.3fx\n",
               int(swap), gain(Turns, Together), ms[Turns][0] / ms[Together][0], ms[Turns][1] / ms[Together][1],
               gain(Turns, Queued), gain(Queued, Together));
        fflush(stdout);
    }
    printf("[slots] PASS 12 two-slot runs match the isolated runs, %d steps each, free=%.1f MiB\n", steps, free_mib(owner));
}

// Exercise actual allocation, teardown and comparison code without opening a driver.
void self_test() {
    auto rejects = [](auto action) {
        try { action(); } catch (const std::runtime_error&) { return; }
        throw std::logic_error("missing expected rejection");
    };
    rejects([] { model_budget(Reserve, 1); });
    rejects([] { model_budget(Reserve + 2 * slot_budget() + 1, 2); });
    require(model_budget(16384 * MiB, 5000 * MiB) + 2 * slot_budget() == Limit, "wrong combined budget");
    auto comparisons = [&](Slot& a, Slot& b) {
        const auto x = prompt(128);
        Request r{a, x}, t{b, x};
        rejects([&] { measure({&r}, a.max_seq, Turns); });
        r.first = r.last = t.first = t.last = Logits(Engine::VOCAB);
        r.ids = t.ids = {1, 2, 3};
        compare(r, t);
        t.ids[1]++;
        rejects([&] { compare(r, t); });
        t.ids = r.ids;
        t.last.back() = -0.0f;
        rejects([&] { compare(r, t); });
    };
#ifdef N2_POLARIS
    Slot a, b;
    comparisons(a, b);
#else
    // Only the dynamically loaded CUDA driver has replaceable entry points.
    static int contexts, modules, streams, buffers, pinned, events, graphs, handles[8];
    static CUdeviceptr next = 256;
    {
        GpuContext owner;
        owner.ctx = &contexts;
        owner.mod = &modules;
        owner.modules.push_back(owner.mod);
        auto& cu = owner.cu;
        cu.cuCtxDestroy_v2 = [](CUcontext) { ++contexts; return 0; };
        cu.cuModuleUnload = [](CUmodule) { ++modules; return 0; };
        cu.cuModuleGetFunction = [](CUfunction* f, CUmodule m, const char*) { *f = m; return 0; };
        cu.cuStreamCreate = [](CUstream* s, unsigned flags) {
            if (flags != CU_STREAM_NON_BLOCKING) return 1;
            *s = &handles[streams++]; return 0;
        };
        cu.cuStreamSynchronize = [](CUstream) { return 0; };
        cu.cuStreamDestroy_v2 = [](CUstream) { --streams; return 0; };
        cu.cuMemAlloc_v2 = [](CUdeviceptr* p, size_t n) { *p = next; next += n; ++buffers; return 0; };
        cu.cuMemFree_v2 = [](CUdeviceptr) { --buffers; return 0; };
        cu.cuMemHostAlloc = [](void** p, size_t n, unsigned) { *p = new char[n]; ++pinned; return 0; };
        cu.cuMemHostGetDevicePointer_v2 = [](CUdeviceptr* d, void* p, unsigned) { *d = uintptr_t(p); return 0; };
        cu.cuMemFreeHost = [](void* p) { delete[] static_cast<char*>(p); --pinned; return 0; };
        cu.cuMemsetD32Async = [](CUdeviceptr, unsigned, size_t, CUstream) { return 0; };
        cu.cuMemsetD8Async = [](CUdeviceptr, unsigned char, size_t, CUstream) { return 0; };
        cu.cuEventCreate = [](CUevent* e, unsigned) { *e = &handles[4 + events++]; return 0; };
        cu.cuEventDestroy_v2 = [](CUevent) { --events; return 0; };
        cu.cuGraphExecDestroy = [](CUgraphExec) { --graphs; return 0; };
#ifdef N2_BLACKWELL
        {
            GpuContext fallback;
            fallback.attach(owner, MiB, true);
            require(streams == 1 && fallback.stream == &handles[0], "priority fallback failed");
        }
        static int preferred;
        cu.cuStreamCreateWithPriority = [](CUstream* s, unsigned flags, int priority) {
            if (flags != CU_STREAM_NON_BLOCKING || priority != -1) return 1;
            ++preferred;
            *s = &handles[streams++]; return 0;
        };
        {
            GpuContext group;
            group.attach(owner, MiB, true);
            require(preferred == 1 && streams == 1, "missing grouped decode priority");
        }
        cu.cuStreamCreateWithPriority = [](CUstream*, unsigned, int) { return 2; };
        rejects([&] { GpuContext failed; failed.attach(owner, MiB, true); });
        require(!streams && !contexts && !modules, "failed priority stream damaged the owner");
#endif
        Neutrino2Weights model;
        model.embeddings = std::make_shared<CpuEmbedTable>();
        for (int l = 0; l < 24; ++l) model.layers[l].is_sliding = l % 6 != 5;
        {
            Slot a, b;
            a.attach(owner, model);
            b.attach(owner, model);
            check_isolation(a, b, model);
            for (auto* s : {&a, &b}) {
                s->graph_decode.owner = &s->gpu;
                s->graph_decode.exec = &handles[6 + graphs++];
            }
            printf("[slots] mocked Q8@%d per slot %.2f MiB device, %.2f MiB pinned, budget %.2f MiB\n",
                   Context, a.gpu.vram_allocated / double(MiB), a.gpu.host_pinned_allocated / double(MiB), slot_budget() / double(MiB));
            cu.cuEventCreate = [](CUevent*, unsigned) { return 2; };
            rejects([&] { Slot failed; failed.attach(owner, model); });
            require(streams == 2 && pinned == 2 && events == 2 && graphs == 2, "failed slot leaked resources");
            comparisons(a, b);
        }
        require(!contexts && !modules && !streams && !buffers && !pinned && !events && !graphs, "slot cleanup failed");
    }
    require(contexts == 1 && modules == 1, "shared resource cleanup failed");
#endif
    puts("[slots] host tests passed");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        if (argc != 3 && argc != 5) throw std::runtime_error("usage: test_slots --self-test | --weights FILE [--steps 1..256]");
        require(std::string(argv[1]) == "--weights", "expected --weights FILE");
        int steps = 32;
        if (argc == 5) {
            require(std::string(argv[3]) == "--steps", "expected --steps N");
            const char* end = argv[4] + std::strlen(argv[4]);
            auto r = std::from_chars(argv[4], end, steps);
            require(r.ec == std::errc{} && r.ptr == end && steps >= 1 && steps <= 256, "expected --steps 1..256");
        }
        benchmark(argv[2], steps);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[slots] FAIL %s\n", e.what());
        return 1;
    }
}
