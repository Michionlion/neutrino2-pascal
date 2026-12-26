// Compare two native modules from the same backend, including both V4 draft graphs.
// test_recurrence WEIGHTS DRAFTER REFERENCE_MODULE CANDIDATE_MODULE
#include "n2_engine.h"
#include <array>
#include <climits>
#include <random>

using Words = std::vector<uint32_t>;
static constexpr int anchors[] = {
    0, 1, 31, 127, 511, 1018, 1023, 1024, 1025, 2047, 2048, 3070, 3071, 3072, 3073,
    4095, 4096, 6143, 7024, 8189, 8190, 8191, 8192, 8193, 16383, 65537, 131062,
};
static constexpr int steps = DraftHead::MAX_STEPS;
static constexpr size_t words = DraftHead::DRAFT_VOCAB + DraftHead::H + 6 * 1024 + 2;

static void load_module(Neutrino2Engine& e, const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto n = f.tellg();
    if (n <= 0 || n > INT_MAX) throw std::runtime_error("invalid native module size");
    std::vector<unsigned char> blob((size_t)n);
    f.seekg(0);
    if (!f.read((char*)blob.data(), n)) throw std::runtime_error("cannot read native module");
    e.gpu.load_module(blob.data(), blob.size(), nullptr, 0);
    e.bind_session_kernels();
}

// Populate all three windows directly so a distant anchor needs no prompt processing.
static void seed(GpuContext& gpu, DraftHead& d) {
    auto& cu = gpu.cu;
    std::mt19937 rng(321);
    for (auto& layer : d.L) {
        std::vector<uint16_t> ring(layer.cap * 1024);
        for (auto dst : { layer.k_ring, layer.v_ring }) {
            for (auto& value : ring) {
                const auto r = rng();
                value = (uint16_t)((r & 0x8000) | ((r & 0x1fff) + 0x1d00));   // finite fp16
            }
            cu.check(cu.cuMemcpyHtoD_v2(dst, ring.data(), ring.size() * sizeof(uint16_t)), "seed ring");
        }
    }
    float fin[DraftHead::H];
    for (int i = 0; i < DraftHead::H; ++i) {
        fin[i] = 0.3f * std::cos(0.15f * i);
        d.h_emb[i] = std::sin(0.08f * i);
    }
    cu.check(cu.cuMemcpyHtoD_v2(d.fin, fin, sizeof(fin)), "seed target");
    // The first draft step runs on a nonblocking stream.
    cu.check(cu.cuStreamSynchronize(nullptr), "seed uploads");
}

static Words step(Neutrino2Engine& e, DraftHead& d, int pos, int k, bool graphs) {
    auto head = [&](CUdeviceptr norm, CUdeviceptr rot, CUdeviceptr out) {
        e.project_logits(norm, rot, 1, out, DraftHead::DRAFT_VOCAB);
    };
    *d.h_out = { NAN, -1 };
    const auto first = d.step_graph[0].launches, next = d.step_graph[1].launches;
    const auto o = d.step(k, pos, e.W.head_sg, e.W.head_Q, e.W.head_inv_perm, head, graphs);
    if (d.step_graph[0].launches - first != (graphs && k == 0 ? 1u : 0u) ||
        d.step_graph[1].launches - next != (graphs && k != 0 ? 1u : 0u))
        throw std::runtime_error("unexpected graph replay at anchor " + std::to_string(pos) +
                                 " step " + std::to_string(k));
    if (!std::isfinite(o.p) || o.id < 0 || o.id >= e.VOCAB) throw std::runtime_error("invalid draft proposal");

    Words row(words);
    auto* p = row.data();
    auto read = [&](CUdeviceptr src, size_t count) {
        auto& cu = e.gpu.cu;
        cu.check(cu.cuMemcpyDtoH_v2(p, src, count * sizeof(float)), "read draft state");
        for (size_t i = 0; i < count; ++i) {
            float v;
            std::memcpy(&v, p++, sizeof(v));
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite draft state");
        }
    };
    read(d.logits, DraftHead::DRAFT_VOCAB);
    read(d.x, DraftHead::H);
    for (const auto& layer : d.L) {
        for (auto src : { layer.own_k, layer.own_v }) read(src + k * 1024 * sizeof(float), 1024);
    }
    static_assert(sizeof(o) == 2 * sizeof(uint32_t));
    std::memcpy(p, &o, sizeof(o));
    return row;
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: test_recurrence WEIGHTS DRAFTER REFERENCE_MODULE CANDIDATE_MODULE");
        Neutrino2Engine e;
        e.gpu.init();
        constexpr int batch = 16;
        e.W.load(argv[1], e.gpu, 2 * e.draft_reserve(batch), true);
        const auto scratch = e.gpu.alloc(batch * 11 * 1024 * sizeof(float), "draft scratch");
        std::vector<Words> reference(std::size(anchors) * steps);
        size_t checked = 0;
        for (int module = 0; module < 2; ++module) {
            load_module(e, argv[3 + module]);
            DraftHead d;
            d.load(e.gpu, argv[2], batch, e.VOCAB, scratch);
            seed(e.gpu, d);
            size_t index = 0;
            for (int pos : anchors) {
                // Compare eager, capture/replay, then another replay with the same inputs.
                for (int pass = 0; pass < 3; ++pass) {
                    for (int k = 0; k < steps; ++k) {
                        auto row = step(e, d, pos, k, pass != 0);
                        auto& ref = reference[index + k];
                        if (module == 0 && pass == 0) { ref.swap(row); continue; }
                        if (row != ref) {
                            const auto i = std::mismatch(ref.begin(), ref.end(), row.begin()).first - ref.begin();
                            std::fprintf(stderr, "MISMATCH module %d anchor %d step %d pass %d word %td: %08x vs %08x\n",
                                         module, pos, k, pass, i, ref[i], row[i]);
                            return 1;
                        }
                        ++checked;
                    }
                }
                index += steps;
            }
            std::printf("module %d graph launches %zu initial, %zu recurrent\n", module,
                        d.step_graph[0].launches, d.step_graph[1].launches);
        }
        std::printf("PASS %zu comparisons of %zu words, %zu anchors, %d depths\n", checked, words, std::size(anchors), steps);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
