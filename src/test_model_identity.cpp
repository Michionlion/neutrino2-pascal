// CPU-only test that the cache identity covers every tensor the engine and the drafter load.
// The driver's entry points are test doubles, the model files are synthetic.
#include "fv51_weights.h"
#include "n2_draft.h"
#include <filesystem>
#include <random>
#include <set>

namespace fs = std::filesystem;
static int failed = 0;
static void check(bool ok, const std::string& what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) ++failed; }

struct FakeGpu : GpuContext {
    static inline uint64_t uploaded = 0, uploads_done = 0;     // bytes handed over, and those sure to have arrived
    static inline bool lost = false;
    FakeGpu() {
        static CUdeviceptr next = 4096;
        cu.cuMemAlloc_v2 = [](CUdeviceptr* p, size_t n) { *p = next; next += n; return 0; };
        cu.cuMemHostAlloc = [](void** p, size_t n, unsigned) { *p = calloc(1, n); return 0; };
        cu.cuMemHostGetDevicePointer_v2 = [](CUdeviceptr* d, void* p, unsigned) { *d = (CUdeviceptr)p; return 0; };
        cu.cuMemcpyHtoD_v2 = [](CUdeviceptr, const void*, size_t n) { uploaded += n; return 0; };
        cu.cuModuleGetFunction = [](CUfunction*, CUmodule, const char*) { return 0; };
        cu.cuStreamSynchronize = [](CUstream s) { if (lost) return 719; if (!s) uploads_done = uploaded; return 0; };
    }
    ~FakeGpu() { for (auto& h : host_allocs) free(h.host); }     // no context, so the base class frees nothing
};

// "MAGIC" | manifest length | {"entries": [...]} | tensors, all zero until flip().
struct Model {
    struct Tensor { std::string name; uint64_t bytes, at; };
    std::vector<Tensor> tensors;
    fs::path path;

    void write(const char* magic, const std::string& note = "") {
        std::string js = "{\"note\": \"" + note + "\", \"entries\": [";
        uint64_t at = 1u << 20;     // room for the manifest
        for (auto& t : tensors) {
            t.at = at; at += t.bytes;
            js += (&t == &tensors[0] ? "" : ", ") + ("{\"name\": \"" + t.name) + "\", \"offset\": " + std::to_string(t.at) + ", \"nbytes\": " + std::to_string(t.bytes) + "}";
        }
        js += "]}";
        if (js.size() + 16 > 1u << 20) throw std::logic_error("manifest too long");
        const uint64_t n = js.size();
        std::ofstream f(path, std::ios::binary);
        f.write(magic, 8).write((const char*)&n, 8) << js;
        f.close();
        fs::resize_file(path, at);
    }
    void flip(uint64_t at) const {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        char c = 0;
        f.seekg((std::streamoff)at).read(&c, 1); c ^= 1;
        f.seekp((std::streamoff)at).write(&c, 1);
    }
};

template <class Load> static void covers(Model& m, const char* magic, const std::string& what, Load load) {
    const uint64_t first = load(m.path);
    check(first && load(m.path) == first, what + ": loading it again gives the same identity");
    const fs::path other = m.path.parent_path() / "renamed.bin";
    fs::copy_file(m.path, other);
    fs::resize_file(other, fs::file_size(other) + 64);
    check(load(other) == first, what + ": another name or unused bytes at the end do not matter");
    fs::remove(other);

    // Flip a byte at the start, in the middle or at the end of each tensor. The changes add up, so all identities have to differ.
    std::set<uint64_t> seen{ first };
    size_t i = 0;
    for (const auto& t : m.tensors) {
        const uint64_t at[] = { 0, t.bytes / 2, t.bytes - 1 };
        m.flip(t.at + at[i++ % 3]);
        if (!seen.insert(load(m.path)).second) check(false, what + ": a change in " + t.name + " goes unnoticed");
    }
    check(seen.size() == m.tensors.size() + 1, what + ": each of " + std::to_string(m.tensors.size()) + " tensors counts");
    m.write(magic, "x");
    check(load(m.path) != first, what + ": the manifest counts");
}

// The session that loads the weights reads them on its own stream, which waits for no upload.
template <class Weights, class Load> static void arrives(const std::string& what, Load load) {
    {
        FakeGpu gpu;
        gpu.stream = &gpu;      // null is the stream that synchronous copies use
        Weights w;
        const uint64_t before = FakeGpu::uploaded;
        load(w, gpu);
        check(w.identity && FakeGpu::uploaded > before && FakeGpu::uploads_done == FakeGpu::uploaded, what + ": every upload has arrived when loading returns");
    }
    FakeGpu gpu;
    gpu.stream = &gpu;
    Weights w;
    bool failed_load = false;
    FakeGpu::lost = true;
    try { load(w, gpu); } catch (const std::runtime_error&) { failed_load = true; }
    FakeGpu::lost = false;
    check(failed_load && !w.identity, what + ": no identity unless the uploads arrived");
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("n2_identity_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    try {
        {
            Model m{ {}, dir / "model.bin" };
            uint64_t used = 0;
            auto load = [&](const fs::path& p, uint64_t cap = 0, int* spilled = nullptr) {
                FakeGpu gpu;
                gpu.vram_cap_bytes = cap;
                Neutrino2Weights w;
                w.load(p.string(), gpu, 0, true);
                used = gpu.vram_allocated;
                if (spilled) *spilled = w.offloaded_moe_layers;
                return w.identity;
            };
            // The loader itself says which tensors it needs.
            for (const std::string missing = "Missing tensor: ";;) {
                m.write("FV51MAC1");
                try { load(m.path); break; }
                catch (const std::runtime_error& e) {
                    const std::string s = e.what();
                    if (s.rfind(missing, 0) != 0) throw;
                    const std::string name = s.substr(missing.size());
                    // The gates are rearranged in tiles of 4 KB.
                    m.tensors.push_back({ name, name.find("gate_proj") == std::string::npos ? 32u : 4096u, 0 });
                }
            }
            const uint64_t all = load(m.path);
            int spilled = 0;
            check(load(m.path, used - 8 * 256, &spilled) == all && spilled == 4, "model: experts in RAM do not matter");
            arrives<Neutrino2Weights>("model", [&](Neutrino2Weights& w, FakeGpu& gpu) { w.load(m.path.string(), gpu, 0, true); });
            covers(m, "FV51MAC1", "model", [&](const fs::path& p) { return load(p); });
        }
        {
            Model m{ {}, dir / "draft.bin" };
            constexpr uint64_t H = DraftHead::H;
            auto add = [&](const std::string& name, uint64_t bytes) { m.tensors.push_back({ name, bytes, 0 }); };
            auto mat = [&](const std::string& name, uint64_t rows, uint64_t cols) { add(name + ".pay", rows * cols / 2); add(name + ".sc", rows * (cols / 128) * 2); };
            for (const char* n : { "tap_norm.0", "tap_norm.1", "tap_norm.2", "tap_norm.3", "input_dflare_norm", "step_bias", "gate_tgt", "gate_rec", "rec_norm", "norm.weight" }) add(n, H * 4);
            add("fuse_ch_weight", 16 * H * 4);
            for (const std::string e : { "E0.", "E1.", "E2." }) {
                for (const char* n : { "dflare_norm", "in_norm", "post_norm" }) add(e + n, H * 4);
                for (const char* n : { "q_norm", "k_norm", "k_norm_ctx" }) add(e + n, 512);
                mat(e + "attn.q_proj", 3072, H); mat(e + "attn.o_proj", H, 3072);
                for (const char* n : { "k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx" }) mat(e + "attn." + n, 1024, H);
                mat(e + "mlp.gate_proj", 9216, H); mat(e + "mlp.up_proj", 9216, H); mat(e + "mlp.down_proj", H, 9216);
            }
            m.write("FEAG3M01");
            arrives<DraftWeights>("drafter", [&](DraftWeights& w, FakeGpu& gpu) { w.upload(gpu, m.path.string()); });
            {
                FakeGpu gpu, second;
                gpu.stream = &gpu; second.stream = &second;
                DraftHead owner, d;
                bool refused = false;
                try { d.attach(second, owner, 512, 4096); } catch (const std::logic_error&) { refused = true; }
                check(refused && second.allocs.empty(), "drafter: sharing needs a loaded owner");
                const uint64_t before = FakeGpu::uploaded;
                owner.load(gpu, m.path.string(), 512, 4096);
                const uint64_t bytes = FakeGpu::uploaded - before;
                d.attach(second, owner, 512, 8192);
                check(bytes == DraftWeights::vram_bytes() && FakeGpu::uploaded == before + bytes &&
                      gpu.vram_allocated - second.vram_allocated == bytes, "drafter: an attached session saves exactly the weights");
                check(d.identity == owner.identity && d.tap_norm == owner.tap_norm && d.W[2].down.pay == owner.W[2].down.pay, "drafter: attached weights");
                auto own = [](const DraftHead& a) {
                    std::set<CUdeviceptr> s{ a.fused, a.k_raw, a.v_raw, a.x, a.h, a.emb, a.fin, a.q_raw, a.q, a.part, a.part_ml, a.o_in, a.o_out, a.g, a.u,
                                             a.dn, a.x_norm, a.x_rot, a.logits, a.top_part, a.top, a.d_args, (CUdeviceptr)a.h_emb, (CUdeviceptr)a.h_out };
                    for (const auto& l : a.L) s.insert({ l.k_ring, l.v_ring, l.own_k, l.own_v });
                    return s;
                };
                auto both = own(owner);
                const size_t each = both.size();
                both.merge(own(d));
                check(both.size() == 2 * each && !both.count(0), "drafter: state, scratch and host buffers are each session's own");
            }
            covers(m, "FEAG3M01", "drafter", [](const fs::path& p) {
                FakeGpu gpu;
                DraftHead d;
                d.load(gpu, p.string(), 512, 4096);
                return d.identity;
            });
        }
    } catch (const std::exception& e) { check(false, e.what()); }
    std::error_code ec;
    fs::remove_all(dir, ec);
    printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
