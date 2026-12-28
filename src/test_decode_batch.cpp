// Independent rows of unequal length, replayed in a different order on every launch.
#include "n2_batch.h"
#include <array>
#include <memory>

namespace {
using Engine = Neutrino2Engine;
using Tokens = std::vector<uint32_t>;
using Scores = std::vector<float>;
using Clock = std::chrono::steady_clock;
constexpr int N = DecodeBatch::Width;
constexpr int Context = 4096;
constexpr int Chunk = 256;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// No GPU needed. Both the user cap and the free-memory limit must fit
// exactly one workspace, the full file, and all private sessions.
void check_plans() {
    constexpr uint64_t file = 4841920896ULL;
    constexpr uint64_t shared = DecodeBatch::Budget;
    int checks = 0;
    for (auto kv : {KV_Q8, KV_Q8Q4, KV_Q4, KV_FP16}) {
        for (int width : {1, 8, 64, 512, 1024}) {
            Engine e;
            e.max_seq = 16384;
            e.kv_mode = kv;
            e.prefill_chunk = width;
            const uint64_t per = e.session_budget();
            for (int n = 2; n <= N; ++n) {
                for (uint64_t reserve : {uint64_t(0), shared}) {
                    const uint64_t need = file + n * per + reserve;
                    for (uint64_t cap : {shared - 1, need - 1, need, need + 1}) {
                        for (uint64_t free : {Engine::SLOT_HEADROOM - 1, Engine::SLOT_HEADROOM + need - 1,
                                              Engine::SLOT_HEADROOM + need, Engine::SLOT_HEADROOM + need + 1}) {
                            e.gpu.info.free_vram = free;
                            e.gpu.vram_cap_bytes = cap;
                            e.kv_vram_rows = -1;
                            const bool fits = free >= need + Engine::SLOT_HEADROOM && cap >= need;
                            bool ok = true;
                            try { e.reserve_slots(file, n, true, reserve); }
                            catch (const std::runtime_error&) { ok = false; }
                            check(ok == fits, "wrong batch capacity decision");
                            if (ok) {
                                const uint64_t budget = std::min(cap, free - Engine::SLOT_HEADROOM);
                                check(e.gpu.vram_cap_bytes == budget - reserve - (n - 1) * per &&
                                      !e.kv_vram_rows && e.prefill_chunk == width, "wrong owner allowance");
                            }
                            ++checks;
                        }
                    }
                }
            }
        }
    }
    printf("[rows] PASS %d shared and independent slot plans\n", checks);
}

Tokens prompt(int row, int n) {
    Tokens tokens{200001, 200004};
    std::mt19937 rng(75 + row);
    while ((int)tokens.size() < n) tokens.push_back(10 + rng() % 150000);
    return tokens;
}

// Snapshot every live row, including the wrapped part of each sliding ring.
// Rows beyond the prefix in a partly filled ring have no defined contents.
std::vector<uint8_t> live_state(Engine& e) {
    std::vector<std::pair<CUdeviceptr, size_t>> spans;
    size_t total = 0;
    auto add = [&](CUdeviceptr p, size_t bytes) {
        spans.emplace_back(p, bytes);
        total += bytes;
    };
    for (const auto& kv : e.passes) {
        for (auto p : {kv.k_sconv, kv.v_sconv}) add(p, 1024 * 3 * sizeof(float));
        for (auto p : {kv.o_sconv, kv.mlp_sconv}) add(p, 2304 * 3 * sizeof(float));
        const size_t rows = std::min(e.pos, kv.cap);
        const size_t bytes = kv.mode == KV_FP16 ? 2048 : kv.mode == KV_Q8 ? 1024 : 512;
        for (auto p : {kv.k_cache, kv.v_cache}) add(p, rows * bytes);
        if (kv.mode != KV_FP16) for (auto p : {kv.k_sc, kv.v_sc}) add(p, rows * 32);
    }
    e.gpu.wait(e.gpu.stream, "before state check");
    std::vector<uint8_t> out(total);
    size_t offset = 0;
    for (auto [p, bytes] : spans) {
        e.gpu.cu.check(e.gpu.cu.cuMemcpyDtoH_v2(out.data() + offset, p, bytes), "state check");
        offset += bytes;
    }
    return out;
}

struct Session {
    Engine engine;
    Tokens tokens;
    uint32_t next;
    int depth = 0;
    std::vector<Scores> expected;
    Tokens choices;
    void start(int row, int n, int steps) {
        tokens = prompt(row, n);
        auto& e = engine;
        uint32_t cur = e.prefill(tokens);
        expected.clear();
        choices = {cur};
        depth = 0;
        for (int i = 0; i < steps; ++i) {
            expected.emplace_back(Engine::VOCAB);
            cur = e.forward_1tok(cur, true, expected.back().data());
            choices.push_back(cur);
        }
        next = e.prefill(tokens);
        check(next == choices.front(), "prefill changed");
    }
    void compare(int row, int width, uint32_t id) {
        auto& e = engine;
        Scores scores(Engine::VOCAB);
        auto gpu_id = e.read_head(scores.data());
        const auto& ref = expected.at(depth);
        if (memcmp(ref.data(), scores.data(), ref.size()*sizeof(float))) {
            int j = 0;
            while (j < Engine::VOCAB && !memcmp(&ref[j], &scores[j], sizeof(float))) ++j;
            fprintf(stderr, "row %d T=%d step %d pos %d index %d %.9g vs %.9g\n", row, width, depth, e.pos, j, ref[j], scores[j]);
            throw std::runtime_error("full logits differ");
        }
        tokens.push_back(next);
        int pos = -1;
        auto& cu = e.gpu.cu;
        cu.check(cu.cuMemcpyDtoH_v2(&pos, e.d_pos, sizeof(pos)), "position");
        check(e.kv_tokens == tokens && pos == e.pos && pos == (int)tokens.size() && e.last_start == pos - 1, "history/position");
        check(id == gpu_id && id == choices.at(++depth), "argmax mismatch");
        next = id;
    }
    // Replay from an empty prefix with the same number of individual steps.
    // Do this before retiring a client, including the one evicted mid-run.
    size_t verify_state() {
        auto& e = engine;
        auto saved = live_state(e);
        const size_t prefix = tokens.size() - depth;
        uint32_t cur = e.prefill(Tokens(tokens.begin(), tokens.begin() + prefix));
        for (size_t i = prefix; i < tokens.size(); ++i) {
            check(tokens[i] == cur, "individual replay input differs");
            cur = e.forward_1tok(cur, true);
        }
        check(cur == next && e.kv_tokens == tokens && e.pos == (int)tokens.size(), "individual replay differs");
        check(saved == live_state(e), "live K/V, scales or convolution histories differ");
        return saved.size();
    }
};

void run(const char* path, KvMode mode, bool graph, int steps) {
    auto sessions = std::make_unique<Session[]>(N);
    auto& first = sessions[0].engine;
    first.prefill_chunk = first.max_chunk = Chunk;
    first.init(path, Context, mode, 0, 0, true, N);
    for (int i = 0; i < N; ++i) {
        auto& e = sessions[i].engine;
        if (i) e.attach_session(first.gpu, first.W, Context, mode, Chunk, first.session_budget());
        e.use_cuda_graphs = graph;
        e.warm_up();
    }
    DecodeBatch batch;
    batch.attach(first);
    printf("[rows] %s graphs=%d batch workspace %.2f MiB\n", kv_mode_name(mode), graph, batch.bytes()/1048576.0);
    fflush(stdout);

    // Every session has its own reference, including ring wrap and a fresh
    // admission. Gaps leave some sessions idle while others advance.
    constexpr int lengths[] = {3, 1023, 1024, 1025, 17, 128, 2049, 47};
    constexpr int schedule[] = {8,2,3,4,5,6,7,8,1,7,6,5,4,3,2,8};
    for (int i = 0; i < N; ++i) sessions[i].start(i, lengths[i], (int)std::size(schedule) + 1);
    Engine* rows[N];
    uint32_t in[N], out[N];
    int round = 0, tested = 0;
    size_t checked = 0;
    for (int n : schedule) {
        if (round == 8) {
            checked += sessions[6].verify_state();
            sessions[6].start(9, 9, 10);
        }
        for (int t = 0; t < n; ++t) {
            Session& s = sessions[(round + t*3) % N];
            rows[t] = &s.engine;
            in[t] = s.next;
        }
        auto before = batch.launches(n);
        if (n == 1) out[0] = rows[0]->forward_1tok(in[0], true);
        else batch.step(rows, in, out, n);
        check(batch.launches(n) - before == size_t(graph && n > 1), "unexpected graph count");
        for (int t = 0; t < n; ++t) {
            const int row = (round + t*3) % N;
            sessions[row].compare(row, n, out[t]);
            ++tested;
        }
        ++round;
    }
    for (int i = 0; i < N; ++i) {
        auto& s = sessions[i];
        s.compare(i, 1, s.engine.forward_1tok(s.next, true));
        ++tested;
    }
    for (int i = 0; i < N; ++i) checked += sessions[i].verify_state();
    printf("[rows] PASS %zu live K/V, scale and convolution bytes in %d sessions\n", checked, N + 1);
    rows[0] = rows[1] = &first;
    bool refused = false;
    try { batch.step(rows, in, out, 2); }
    catch (const std::logic_error&) { refused = true; }
    check(refused, "duplicate row accepted");
    printf("[rows] PASS %d x %d logits, argmax and history/position, rotating widths 1..8\n", tested, Engine::VOCAB);
    fflush(stdout);
    if (!steps) return;
    for (int width : {1,2,3,4,5,6,7,8}) {
        for (int t = 0; t < width; ++t) {
            rows[t] = &sessions[t].engine;
            in[t] = rows[t]->prefill(prompt(t, 128));
        }
        auto one = [&]() {
            if (width == 1) out[0] = first.forward_1tok(in[0], true);
            else batch.step(rows, in, out, width);
            std::copy_n(out, width, in);
        };
        for (int i = 0; i < 4; ++i) one();
        auto begin = Clock::now();
        for (int i = 0; i < steps; ++i) one();
        double sec = std::chrono::duration<double>(Clock::now() - begin).count();
        printf("[rows] T=%d %d steps %.3f ms/step %.2f tok/s\n", width, steps, 1e3*sec/steps, width*steps/sec);
        fflush(stdout);
    }
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            check_plans();
            return 0;
        }
        KvMode mode;
        check(argc == 5 && parse_kv_mode(argv[2], mode), "usage: test_decode_batch WEIGHTS KV GRAPHS STEPS");
        int steps = std::stoi(argv[4]);
        check(steps >= 0 && steps <= 1024, "expected 0..1024 steps");
        run(argv[1], mode, std::stoi(argv[3]) != 0, steps);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[rows] FAIL %s\n", e.what());
        return 1;
    }
}
