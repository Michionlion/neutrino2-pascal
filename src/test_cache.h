#pragma once
#include "n2_engine.h"
#include <charconv>
#include <string_view>

// K, V and their scales for the committed rows in RAM. The stores run
// on the compute stream, while prefetch only reads the host arrays.
inline void append_host_kv(Neutrino2Engine& e, int begin, int end, std::vector<uint8_t>& state) {
    const int first = std::max(begin, e.tail.vram_rows);
    if (first >= end) return;
    e.gpu.wait(e.gpu.stream, "host K/V");
    // Enumerate all four arrays independently of the writer's range loop.
    for (int g = 0; g < KvTail::PASSES; ++g)
        for (int i = 0; i < 4; ++i) {
            const auto* data = e.tail.at(g, i, first);
            const size_t bytes = (end - first) * (i < 2 ? e.tail.row : e.tail.sc);
            state.insert(state.end(), data, data + bytes);
        }
}

// The two cache tests accept positional paths and sizes followed by flags.
// Reject a missing value or a stray option before loading weights or opening a GPU.
struct CacheTestArgs {
    const char* weights;
    std::string drafter;
    KvMode kv = KV_Q8;
    int rows = 0, passes = 0;
    bool require_graphs = false, gpu_checkpoints = false;

    enum Test { Verify, Prefix };
    CacheTestArgs(Test test, int argc, const char* const* argv) {
        const bool verify = test == Verify;
        int i = 1;
        auto positional = [&] { return i < argc && std::string_view(argv[i]).substr(0, 2) != "--"; };
        auto path = [&]() {
            if (!positional() || !*argv[i]) throw std::runtime_error(verify
                ? "usage: test_verify WEIGHTS DRAFTER [KV [VRAM_ROWS]] [--require-graphs] [--int8-passes N]"
                : "usage: test_prefix_cache WEIGHTS [KV [VRAM_ROWS [DRAFTER]]] [--gpu-checkpoints] [--int8-passes N]");
            return argv[i++];
        };
        weights = path();
        if (verify) drafter = path();
        if (positional() && !parse_kv_mode(argv[i++], kv)) throw std::runtime_error("invalid KV mode");
        if (positional()) {
            const std::string_view s = argv[i++];
            const auto end = s.data() + s.size();
            const auto r = std::from_chars(s.data(), end, rows);
            if (r.ec != std::errc{} || r.ptr != end || rows < -1) throw std::runtime_error("invalid VRAM_ROWS");
        }
        if (!verify && positional()) drafter = path();
        bool have_passes = false;
        for (; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--int8-passes" && !have_passes && i + 1 < argc) {
                passes = Neutrino2Engine::parse_int8_passes(argv[++i]);
                have_passes = true;
            } else if (verify && flag == "--require-graphs" && !require_graphs) require_graphs = true;
            else if (!verify && flag == "--gpu-checkpoints" && !gpu_checkpoints) gpu_checkpoints = true;
            else throw std::runtime_error("unexpected or incomplete argument: " + flag);
        }
    }
};
