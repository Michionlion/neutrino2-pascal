// GPU test of two slots that draft with one copy of the V4 drafter's weights (Blackwell and Polaris).
// The target checks every proposal, so a damaged drafter leaves the replies intact and only makes them slower. This test
// therefore compares the drafter itself, bit for bit, with the same request on the first slot before the second one exists.
// test_draft_slots WEIGHTS DRAFTER [TESTS_DIR]        run from the project root, or pass the path of tests/
// test_draft_slots --self-test [TESTS_DIR]            no GPU: the comparison and the coverage checks
#include "n2_engine.h"
#include <barrier>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>

#if !defined(N2_BLACKWELL) && !defined(N2_POLARIS)
#error Build test_draft_slots.cpp with --target blackwell or --target polaris
#endif

namespace {
using Engine = Neutrino2Engine;
using Tokens = std::vector<uint32_t>;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

constexpr int Context = 2048, Chunk = 512;
constexpr int Turn = 25, Rounds = 33;           // rounds before the follow-up prompt, and in all
constexpr size_t Row = 1024 * sizeof(uint16_t); // K or V of one position in a draft ring
constexpr int proposals(int r) { return 1 + r % DraftHead::MAX_STEPS; }    // every width a verification can have
constexpr bool forced(int r) { return r % 5 == 4; }                        // spoil a proposal, so that the target rejects it
static_assert(forced(Turn - 1));                // the follow-up starts from what a rejection left behind

void require(bool ok, const std::string& error) { if (!ok) throw std::runtime_error(error); }

struct Round {
    int pos = 0, accepted = 0;                  // accepted: tokens committed, the current one included
    uint32_t cur = 0, next = 0;
    std::vector<DraftHead::Out> drafts;         // what the drafter chose, with its confidence
    std::vector<std::pair<std::string, Bytes>> state;
    Clock::time_point begin, end;
};
struct Trace {
    std::vector<Round> rounds;
    Bytes rings;                                // all six, with zeros in rows that no token has reached
    std::string stray;                          // the first change in those rows, if any
    Tokens tokens;                              // the slot's history at the end
};

// The first difference, or nothing.
std::string difference(const Trace& a, const Trace& b) {
    if (a.rounds.size() != b.rounds.size()) return "number of rounds";
    for (size_t r = 0; r < a.rounds.size(); ++r) {
        const Round &x = a.rounds[r], &y = b.rounds[r];
        const std::string at = " in round " + std::to_string(r) + " at position " + std::to_string(x.pos);
        if (x.pos != y.pos || x.cur != y.cur) return "input" + at;
        if (x.drafts.size() != y.drafts.size()) return "number of proposals" + at;
        for (size_t k = 0; k < x.drafts.size(); ++k)
            if (std::memcmp(&x.drafts[k], &y.drafts[k], sizeof(DraftHead::Out))) return "proposal " + std::to_string(k) + at;
        if (x.accepted != y.accepted) return "accepted length" + at;
        if (x.next != y.next) return "target's token" + at;
        if (x.state.size() != y.state.size()) return "amount of state" + at;
        for (size_t i = 0; i < x.state.size(); ++i) if (x.state[i] != y.state[i]) return x.state[i].first + at;
    }
    if (a.tokens != b.tokens) return "token history";
    if (!b.stray.empty()) return b.stray;
    if (a.rings != b.rings) return "draft rings at the end";
    return "";
}

// A run that never got to the interesting cases must not pass.
void check_coverage(const Trace& t, const std::string& name) {
    require(t.rounds.size() == size_t(Rounds), name + ": rounds are missing");
    int rejected = 0, spoiled = 0, recovered = 0;
    for (int r = 0; r < Rounds; ++r) {
        const Round& x = t.rounds[r];
        require(x.drafts.size() == size_t(proposals(r)), name + ": the drafter was skipped in round " + std::to_string(r));
        if (rejected && x.accepted > 1) ++recovered;
        if (x.accepted <= proposals(r)) { ++rejected; spoiled += forced(r); }
    }
    require(spoiled > 0, name + ": no spoiled proposal was rejected");
    require(recovered > 0, name + ": no proposal was accepted after a rejection");
    printf("[draft-slots] %s: positions %d to %zu, %d of %d rounds with a rejection, %d accepted a proposal after one\n",
           name.c_str(), t.rounds[0].pos, t.tokens.size(), rejected, Rounds, recovered);
}
int fully_accepted(const Trace& t) {
    int n = 0;
    for (const Round& r : t.rounds) n += r.accepted == int(r.drafts.size()) + 1;
    return n;
}

Tokens read_ids(const std::string& path, size_t n) {
    std::ifstream f(path);
    std::string s;
    require(f && std::getline(f, s), "cannot read " + path);
    std::replace(s.begin(), s.end(), ',', ' ');
    std::istringstream in(s);
    Tokens ids;
    for (uint32_t v; ids.size() < n && in >> v;) ids.push_back(v);
    require(ids.size() == n && std::all_of(ids.begin(), ids.end(), [](uint32_t v) { return v < uint32_t(Engine::VOCAB); }),
            "unexpected prompt in " + path);
    return ids;
}
struct Prompts { Tokens code, readme; };
Prompts read_prompts(const std::string& dir) {
    // The second prompt ends just before the two 1,024-token draft rings wrap.
    return { read_ids(dir + "/draft/code.txt", 67), read_ids(dir + "/ids_readme.txt", 1010) };
}

// One request on one slot, a round at a time.
struct Request {
    Engine& e;
    const Tokens& prompt;
    unsigned char fill;                         // what the rings hold before the request, different in every slot and run
    Trace trace{};
    uint32_t cur = 0, toks[Engine::SMALL_T] = {};
    std::vector<size_t> launches{};

    std::vector<size_t> count() const {
        std::vector<size_t> n;
        for (const auto& g : e.draft.step_graph) n.push_back(g.launches);
        for (int t = 2; t <= Engine::SMALL_T; ++t) n.push_back(e.graph_spec[t].launches);
        return n;
    }
    void read(void* to, CUdeviceptr from, size_t bytes) {
        e.gpu.cu.check(e.gpu.cu.cuMemcpyDtoHAsync_v2(to, from, bytes, e.gpu.stream), "read draft state");
    }

    void start() {
        auto set = [&](CUdeviceptr p, size_t n) { e.gpu.cu.check(e.gpu.cu.cuMemsetD8Async(p, fill, n, e.gpu.stream), "fill draft state"); };
        for (const auto& l : e.draft.L) for (auto ring : { l.k_ring, l.v_ring }) set(ring, l.cap * Row);
        set(e.draft.fin, Engine::HIDDEN * sizeof(float));
        launches = count();
        cur = e.prefill(prompt);
        require(e.pos == int(prompt.size()), "wrong length after the prompt");
    }
    // The next user message, on top of what the last rejection left.
    void follow_up() {
        Tokens ids = e.kv_tokens;
        const size_t had = ids.size();
        ids.push_back(cur);
        ids.insert(ids.end(), prompt.begin(), prompt.begin() + 40);
        size_t reused = 0;
        cur = e.prefill(ids, nullptr, true, &reused);
        require(reused == had && e.pos == int(ids.size()), "the follow-up did not continue the live conversation");
    }
    // Draft step k as in Neutrino2Engine::speculate(), but always the full number of steps and never by copying from the text.
    void propose(int r, int k) {
        if (k == 0) {
            Round x;
            x.begin = Clock::now();
            x.pos = e.pos;
            x.cur = toks[0] = cur;
            trace.rounds.push_back(std::move(x));
        }
        auto head = [&](CUdeviceptr norm, CUdeviceptr rot, CUdeviceptr logits) { e.lm_head(norm, rot, 1, { logits }, 0, true); };
        *e.draft.h_out = { NAN, -1 };
        e.W.embeddings->lookup_normed(toks[k], e.draft.h_emb, 1e-6f);
        const auto o = e.draft.step(k, e.pos - 1, e.W.head_sg, e.W.head_Q, e.W.head_inv_perm, head, e.use_cuda_graphs);
        require(std::isfinite(o.p) && o.id >= 0 && o.id < Engine::VOCAB, "invalid proposal");
        trace.rounds.back().drafts.push_back(o);
        toks[k + 1] = uint32_t(o.id);
        if (k + 1 == proposals(r) && forced(r)) toks[1 + k / 2] ^= 1;
    }
    void check(int r) {
        Round& x = trace.rounds.back();
        const int K = proposals(r);
        e.verify(toks, K + 1, [&](int) { return e.read_head(nullptr); });
        x.accepted = e.spec_accepted;
        x.next = cur = e.spec_next;
        require(x.accepted >= 1 && x.accepted <= K + 1 && e.pos == x.pos + x.accepted, "wrong commit");
        auto field = [&](const std::string& name, CUdeviceptr from, size_t bytes) {
            x.state.emplace_back(name, Bytes(bytes));
            read(x.state.back().second.data(), from, bytes);
        };
        field("fused input", e.draft.fin, Engine::HIDDEN * sizeof(float));
        for (int i = 0; i < 3; ++i) {
            const auto& l = e.draft.L[i];
            const std::string layer = " of draft layer " + std::to_string(i);
            for (int p = x.pos; p < e.pos; ++p) {
                field("K row " + std::to_string(p) + layer, l.k_ring + (p % l.cap) * Row, Row);
                field("V row " + std::to_string(p) + layer, l.v_ring + (p % l.cap) * Row, Row);
            }
            field("proposals' K" + layer, l.own_k, K * 1024 * sizeof(float));
            field("proposals' V" + layer, l.own_v, K * 1024 * sizeof(float));
        }
        e.gpu.wait(e.gpu.stream, "draft state");
        x.end = Clock::now();
    }
    void finish() {
        for (int i = 0; i < 3; ++i) for (auto ring : { e.draft.L[i].k_ring, e.draft.L[i].v_ring }) {
            const size_t at = trace.rings.size(), all = e.draft.L[i].cap * Row, live = std::min(size_t(e.pos) * Row, all);
            trace.rings.resize(at + all);
            read(trace.rings.data() + at, ring, all);
            e.gpu.wait(e.gpu.stream, "draft rings");
            const auto rest = trace.rings.begin() + at + live;
            const auto bad = std::find_if(rest, trace.rings.end(), [&](uint8_t b) { return b != fill; });
            if (bad != trace.rings.end() && trace.stray.empty())
                trace.stray = "a write to unused row " + std::to_string((bad - trace.rings.begin() - at) / Row) + " of draft layer " + std::to_string(i);
            std::fill(rest, trace.rings.end(), uint8_t(0));
        }
        int32_t pos = -1;
        read(&pos, e.d_pos, sizeof(pos));
        e.gpu.wait(e.gpu.stream, "position");
        trace.tokens = e.kv_tokens;
        require(pos == e.pos && trace.tokens.size() == size_t(pos), "host and GPU disagree on the number of tokens");
        // Falling back to direct launches would hide the graphs from the comparison.
        std::vector<size_t> want(launches.size());
        if (e.use_cuda_graphs) for (int r = 0; r < Rounds; ++r) { ++want[0]; want[1] += proposals(r) - 1; ++want[1 + proposals(r)]; }
        const auto now = count();
        for (size_t i = 0; i < want.size(); ++i)
            require(now[i] - launches[i] == want[i], (i < 2 ? "draft graph " + std::to_string(i) : "verification graph " + std::to_string(i)) + " ran " +
                    std::to_string(now[i] - launches[i]) + " times, expected " + std::to_string(want[i]));
    }
};

// Turns: one host thread. The slots alternate after every draft step and both draft before either is checked, so what a slot keeps
// from one step to the next has to survive the other's.
// Together: a host thread per slot, as in the server. Both start every round at the same time.
enum Mode { Turns, Together };
constexpr const char* Modes[] = { "turns", "together" };

int run(std::vector<Request*> jobs, Mode mode, bool graphs) {
    for (auto* j : jobs) j->e.use_cuda_graphs = graphs;
    if (mode == Turns) {
        for (auto* j : jobs) j->start();
        for (int r = 0; r < Rounds; ++r) {
            if (r == Turn) for (auto* j : jobs) j->follow_up();
            for (int k = 0; k < proposals(r); ++k) for (auto* j : jobs) j->propose(r, k);
            for (auto* j : jobs) j->check(r);
        }
        for (auto* j : jobs) j->finish();
        return 0;
    }
    std::barrier<> line(ptrdiff_t(jobs.size()));
    std::vector<std::exception_ptr> errors(jobs.size());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < jobs.size(); ++i) threads.emplace_back([&, i] {
        try {
            Request& j = *jobs[i];
            j.e.gpu.make_current();
            line.arrive_and_wait();
            j.start();
            for (int r = 0; r < Rounds; ++r) {
                if (r == Turn) j.follow_up();
                line.arrive_and_wait();
                for (int k = 0; k < proposals(r); ++k) j.propose(r, k);
                j.check(r);
            }
            j.finish();
        } catch (...) { errors[i] = std::current_exception(); }
        line.arrive_and_drop();                 // never leaves the other thread waiting
    });
    for (auto& t : threads) t.join();
    for (auto& x : errors) if (x) std::rethrow_exception(x);
    int overlaps = 0;
    for (int r = 0; r < Rounds; ++r) {
        const Round &a = jobs[0]->trace.rounds[r], &b = jobs[1]->trace.rounds[r];
        overlaps += std::max(a.begin, b.begin) < std::min(a.end, b.end);
    }
    require(overlaps >= Rounds / 2, "the slots did not work at the same time");
    return overlaps;
}

std::set<CUdeviceptr> weights(const DraftWeights& d) {
    std::set<CUdeviceptr> s{ d.tap_norm, d.fuse_w, d.fuse_out_norm, d.step_bias, d.gate_tgt, d.gate_rec, d.rec_norm, d.norm_w };
    for (const auto& w : d.W) {
        s.insert({ w.in_norm, w.post_norm, w.q_norm, w.k_norm, w.k_norm_ctx });
        for (const auto& m : { w.q, w.k, w.v, w.kc, w.vc, w.o, w.gate, w.up, w.down }) s.insert({ m.pay, m.sc });
    }
    return s;
}
uint64_t weights_hash(Engine& owner) {
    const auto ptrs = weights(owner.draft);
    StateStore::Hash h;
    uint64_t bytes = 0;
    Bytes buf;
    for (const auto& a : owner.gpu.allocs) if (ptrs.count(a.ptr)) {
        buf.resize(a.sz);
        owner.gpu.cu.check(owner.gpu.cu.cuMemcpyDtoH_v2(buf.data(), a.ptr, a.sz), "read draft weights");
        h.update(buf.data(), buf.size());
        bytes += a.sz;
    }
    require(bytes == DraftWeights::vram_bytes(), "unexpected size of the drafter's weights");
    return h.finish();
}

// What the slots may share and what they must not. Returns the first fault, or nothing.
std::string sharing_fault(const Engine& owner, const Engine& other) {
    auto holds = [](const GpuContext& g, CUdeviceptr p) {
        for (const auto& a : g.allocs) if (p >= a.ptr && p < a.ptr + a.sz) return true;
        for (const auto& a : g.host_allocs) if (p >= a.dev && p < a.dev + a.sz) return true;
        return false;
    };
    if (weights(owner.draft) != weights(other.draft) || owner.draft.identity != other.draft.identity) return "different weights";
    for (auto p : weights(owner.draft)) if (!holds(owner.gpu, p) || holds(other.gpu, p)) return "the first slot does not own the weights";
    for (const Engine* e : { &owner, &other }) {
        const DraftHead& d = e->draft;
        std::vector<CUdeviceptr> own{ d.fused, d.k_raw, d.v_raw, d.x, d.h, d.emb, d.fin, d.q_raw, d.q, d.part, d.part_ml, d.o_in, d.o_out, d.g, d.u, d.dn,
                                      d.x_norm, d.x_rot, d.logits, d.top_part, d.top, d.d_args, e->C.taps, e->d_pos, e->spec_buf.descs, e->spec_buf.k_raw };
        for (const auto& l : d.L) own.insert(own.end(), { l.k_ring, l.v_ring, l.own_k, l.own_v });
        for (auto p : own) if (!holds(e->gpu, p) || holds(e == &owner ? other.gpu : owner.gpu, p)) return "a slot uses a buffer that is not its own";
        for (const auto& g : d.step_graph) if (!g.exec || g.owner != &e->gpu) return "a slot has no draft graph of its own";
        for (int t = 2; t <= Engine::SMALL_T; ++t) if (!e->graph_spec[t].exec || e->graph_spec[t].owner != &e->gpu) return "a slot has no verification graph of its own";
    }
    if (!owner.gpu.stream || !other.gpu.stream || owner.gpu.stream == other.gpu.stream) return "the slots share a stream";
    if (owner.draft.step_graph[0].exec == other.draft.step_graph[0].exec) return "the slots share a graph";
    return "";
}

void test(const std::string& path, const std::string& drafter, const std::string& dir) {
    const Prompts text = read_prompts(dir);
    // Startup in the server's order and with its budgets. The first slot is destroyed last.
    Engine a, b;
    a.prefill_chunk = Chunk;
    a.extra_reserve = Engine::draft_reserve(Chunk);
    a.init(path, Context, KV_Q8, 0, 0, true, 2);
    require(a.gpu.cu.has_graphs, "test requires GPU graphs");
    a.load_drafter(drafter);
    a.warm_up();
    const uint64_t before = weights_hash(a);

    unsigned char fill = 0x21;                  // repeated, a small finite fp16 value
    Request code{ a, text.code, fill++ }, readme{ a, text.readme, fill++ };
    for (auto* j : { &code, &readme }) {
        run({ j }, Turns, true);
        require(j->trace.stray.empty(), "reference: " + j->trace.stray);
        Request eager{ a, j->prompt, fill++ };
        run({ &eager }, Turns, false);
        const auto d = difference(j->trace, eager.trace);
        require(d.empty(), "alone, graphs and direct launches differ: " + d);
    }
    check_coverage(code.trace, "code prompt");
    check_coverage(readme.trace, "README prompt");
    require(fully_accepted(code.trace) + fully_accepted(readme.trace) > 0, "no round had all its proposals accepted");
    require(readme.trace.rounds[0].pos < 1024 && readme.trace.rounds[Turn - 1].pos >= 1024, "the short draft rings did not wrap");
    require(!difference(code.trace, readme.trace).empty(), "the prompts cannot be told apart");
    puts("[draft-slots] alone: graphs and direct launches agree");

    b.attach_session(a.gpu, a.W, Context, KV_Q8, a.prefill_chunk, a.attached_budget());
    b.attach_drafter(a.draft);
    b.warm_up();
    const auto fault = sharing_fault(a, b);
    require(fault.empty(), fault);
    size_t available = 0, total = 0;
    a.gpu.cu.check(a.gpu.cu.cuMemGetInfo_v2(&available, &total), "free memory");
    printf("[draft-slots] %s %s driver=%d Q8 ctx=%d chunk=%d, slots %.1f + %.1f MiB, shared drafter %.1f MiB, free %.1f MiB\n",
           a.gpu.info.name.c_str(), a.gpu.info.arch().c_str(), a.gpu.info.driver_version, Context, a.prefill_chunk,
           a.gpu.vram_allocated / 1048576.0, b.gpu.vram_allocated / 1048576.0, DraftWeights::vram_bytes() / 1048576.0, available / 1048576.0);
    require(available >= Engine::SLOT_HEADROOM, "less than 2 GiB of VRAM left");
    fflush(stdout);

    int runs = 0;
    for (bool swap : { false, true }) for (Mode mode : { Turns, Together }) for (bool graphs : { false, true }) {
        Request x{ swap ? b : a, text.code, fill++ }, y{ swap ? a : b, text.readme, fill++ };
        const std::string name = std::string(Modes[mode]) + (graphs ? ", graphs" : ", direct") + (swap ? ", code prompt on the attached slot" : ", code prompt on the first slot");
        const int overlaps = run({ &x, &y }, mode, graphs);
        for (auto [ref, got, what] : { std::tuple{ &code, &x, "code" }, std::tuple{ &readme, &y, "README" } }) {
            const auto d = difference(ref->trace, got->trace);
            require(d.empty(), name + ": " + what + " prompt differs from its isolated run: " + d);
        }
        printf("[draft-slots] ok %s", name.c_str());
        if (mode == Together) printf(", %d of %d rounds overlap", overlaps, Rounds);
        puts("");
        fflush(stdout);
        ++runs;
    }
    require(weights_hash(a) == before, "the shared weights have changed");

    // The same checks have to notice a slot that writes into the other's ring.
    const CUdeviceptr own = b.draft.L[1].k_ring;
    b.draft.L[1].k_ring = a.draft.L[1].k_ring;
    const auto noticed = sharing_fault(a, b);
    Request x{ a, text.code, fill++ }, y{ b, text.readme, fill++ };
    run({ &x, &y }, Turns, false);
    b.draft.L[1].k_ring = own;
    const auto d = difference(code.trace, x.trace);
    require(!noticed.empty() && !d.empty(), "a ring shared on purpose went unnoticed");
    printf("[draft-slots] ok a ring shared on purpose is noticed: %s\n", d.c_str());
    printf("[draft-slots] PASS %d two-slot runs match the isolated runs, %d rounds each\n", runs, Rounds);
}

void self_test(const std::string& dir) {
    const Prompts text = read_prompts(dir);
    require(text.code != text.readme, "equal prompts");
    Trace good;
    int pos = 1010;
    for (int r = 0; r < Rounds; ++r) {
        Round x;
        x.pos = pos;
        x.accepted = forced(r) ? 1 : 2;
        x.drafts.assign(size_t(proposals(r)), DraftHead::Out{ 0.5f, 7 });
        x.state = { { "fused input", Bytes(8) }, { "K row", Bytes(8) } };
        good.rounds.push_back(x);
        pos += x.accepted;
    }
    good.rings = Bytes(64);
    good.tokens = Tokens(pos, 1);
    check_coverage(good, "self-test");
    require(difference(good, good).empty() && fully_accepted(good) > 0, "equal traces differ");
    auto differs = [&](auto change) {
        Trace t = good;
        change(t);
        require(!difference(good, t).empty(), "a changed trace compares equal");
    };
    differs([](Trace& t) { t.rounds.pop_back(); });
    differs([](Trace& t) { t.rounds[3].cur = 1; });
    differs([](Trace& t) { t.rounds[3].drafts[1].id = 8; });
    differs([](Trace& t) { t.rounds[3].drafts[1].p = std::nextafter(0.5f, 1.0f); });
    differs([](Trace& t) { ++t.rounds[3].accepted; });
    differs([](Trace& t) { t.rounds[3].next = 1; });
    differs([](Trace& t) { t.rounds[3].state[1].second[7] = 1; });
    differs([](Trace& t) { t.tokens.back() = 2; });
    differs([](Trace& t) { t.rings.back() = 1; });
    differs([](Trace& t) { t.stray = "row"; });
    auto uncovered = [&](auto change) {
        Trace t = good;
        change(t);
        try { check_coverage(t, "self-test"); } catch (const std::runtime_error&) { return; }
        throw std::logic_error("missing cases went unnoticed");
    };
    uncovered([](Trace& t) { t.rounds.pop_back(); });
    uncovered([](Trace& t) { t.rounds[6].drafts.pop_back(); });
    uncovered([](Trace& t) { for (auto& r : t.rounds) r.accepted = int(r.drafts.size()) + 1; });      // nothing rejected
    uncovered([](Trace& t) { for (auto& r : t.rounds) r.accepted = 1; });                             // nothing accepted
    puts("[draft-slots] host tests passed");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool self = argc > 1 && std::string(argv[1]) == "--self-test";
        const int fixed = self ? 2 : 3;
        if (argc < fixed || argc > fixed + 1) throw std::runtime_error("usage: test_draft_slots --self-test [TESTS_DIR] | WEIGHTS DRAFTER [TESTS_DIR]");
        const std::string dir = argc > fixed ? argv[fixed] : "tests";
        if (self) self_test(dir);
        else test(argv[1], argv[2], dir);
        return 0;
    } catch (const std::exception& e) {
        fflush(stdout);
        fprintf(stderr, "[draft-slots] FAIL %s\n", e.what());
        return 1;
    }
}
