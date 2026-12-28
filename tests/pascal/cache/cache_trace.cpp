// Native cache parity. Build with build_trace.py. No forced tokens, scores or drafts.
#include "n2_prefix_cache.h"
#include <iostream>

namespace fs = std::filesystem;
using Engine = Neutrino2Engine;
using Ids = std::vector<uint32_t>;
using observe::require;

static Ids read_ids(const fs::path& path) {
    std::ifstream file(path);
    std::string line;
    require(bool(getline(file, line)), "cannot read prompt");
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream in(line);
    Ids ids;
    for (uint32_t id; in >> id;) {
        require(id < Engine::VOCAB, "token out of range");
        ids.push_back(id);
    }
    require(!ids.empty() && in.eof() && !(file >> line), "invalid prompt");
    return ids;
}

struct Example {
    fs::path base;
    Ids tokens;
    uint32_t seed;
    size_t count;
};

struct Suite {
    Engine& e;
    fs::path dir;
    uint32_t policy;
    bool mixed;
    std::unique_ptr<PrefixCache> c;
    size_t runs = 0, rows = 0, rounds = 0, proposals = 0;
    using Graphs = std::array<size_t, 10>;
    Graphs graphs() const {
        Graphs g{e.decode_graph_launches(), e.graph_body.launches};
        for (int i = 1; i <= 8; ++i) g[i+1] = e.graph_spec[i].launches;
        return g;
    }

    void reset(const std::string& store = "", int points = 2) {
        c.reset();
        e.reset_cache();
        e.copy_draft = CopyDraft{};
        c = std::make_unique<PrefixCache>(e, points);
        c->interval = 1e6;
        c->min_save = 1;
        if (!store.empty()) c->open((dir / store).string(), 3ull << 30);
    }

    // A repeated shutdown resumes on the same capture. Replayed IDs are delivered
    // again but must neither sample nor produce any new logit or verification row.
    using OnStop = std::function<void(int, size_t)>;
    Ids run(const Example& x, const std::string& label, size_t want, bool cold = false,
            const OnStop& stopped = {}, size_t system_end = 0, bool direct = false) {
        observe::Capture cap(x.base, policy, x.seed, cold);
        Ids delivered, chosen;
        Graphs delta{};
        const auto p = x.tokens.size();
        size_t restarts = 0;
        while (true) {
            std::mt19937 rng(restarts ? 87121 : x.seed);
            TokenDecoder d(e, .6f, .95f, 64, rng, ~0u);
            chosen.clear();
            d.chosen = [&](uint32_t t){ chosen.push_back(t); };
            delivered.clear();
            size_t used = SIZE_MAX;
            const auto before = graphs();
            uint32_t t = (cold || direct) ? d.start(x.tokens, !cold, &used)
                : c->start(d, x.tokens, system_end, &used, {}, x.seed);
            const auto first = graphs();
            if (mixed) require(first == before, "mixed prompt entered a reply graph");
            if (restarts) {
                require(used == p && d.pending() + 1 == cap.r.picks, "missing suspended output");
            } else {
                require(used == want && !d.pending(), label + " reused " + std::to_string(used) +
                        ", wanted " + std::to_string(want));
            }
#if N2_MIXED_CACHE
            if (mixed) require(e.prompt_rows() == p, "wrong live transition");
#endif
            delivered.push_back(t);
            const size_t cut = restarts ? 112 : 23;
            bool pause = false;
            while (delivered.size() < x.count) {
                const int left = int(x.count - delivered.size());
                t = (cold || direct) ? d.next(t, left) : c->next(d, t, left);
                delivered.push_back(t);
                if (stopped && restarts < 2 && delivered.size() >= cut && !d.replay &&
                    (!e.draft_on || d.pending() || delivered.size() >= cut + 20)) {
                    pause = true;
                    break;
                }
            }
            const auto end = graphs();
            for (size_t j = 0; j < end.size(); ++j) delta[j] += end[j] - first[j];
            if (!cold && !direct) c->finish(d, t, pause);
            if (pause) {
                const size_t committed = cap.r.picks;
                require(committed == delivered.size() + d.pending(), "committed past the delivery boundary");
                require(std::equal(delivered.begin(), delivered.end(), cap.r.ids.begin()), "partial delivery mismatch");
                require(c->store && c->store->entries.front()->unfinished(), "missing reply file");
                std::cout << "STOP " << label << " delivered=" << delivered.size() << " sampled=" << committed << '\n';
                stopped(++restarts, committed);
                continue;
            }
            require(!d.pending() && chosen == delivered, "delivery callbacks or final budget");
            require(e.kv_tokens.size() == p + x.count - 1 &&
                    std::equal(x.tokens.begin(), x.tokens.end(), e.kv_tokens.begin()) &&
                    std::equal(delivered.begin(), delivered.end()-1, e.kv_tokens.begin()+p), "wrong live token history");
            Ids recent(delivered.begin(), delivered.end()-1);
            if (recent.size() > 64) recent.erase(recent.begin(), recent.end()-64);
            require(recent == d.recent, "repetition history differs");
            cap.verify(delivered, rng);
            break;
        }
        require(!stopped || restarts == 2, "did not exercise both shutdowns");
        if (e.use_cuda_graphs && !e.tail.on()) {
            if (e.draft_on) {
                Graphs widths{};
                for (unsigned j = 0; j < cap.r.rounds; ++j) ++widths.at(cap.r.schedule.at(j).width+1);
                for (int w = 1; w <= 8; ++w) require(delta[w+1] == widths[w+1], "missing graph replay");
            } else require(delta[0] == x.count-1, "missing decode graph");
        } else if (!e.use_cuda_graphs) {
            require(delta == Graphs{}, "unexpected graph");
        }
        ++runs; rows += cap.count; rounds += cap.r.rounds; proposals += cap.r.proposals;
        std::cout << (cold ? "COLD " : "EXACT ") << label << " prompt=" << p << " hit=" << want << " rows=" << cap.count
                  << " drafts=" << cap.r.proposals << " rounds=" << cap.r.rounds << " restarts=" << restarts << '\n';
        return delivered;
    }

    void check(const Ids& prompt) {
        const auto p = prompt.size();
        const Example a{dir / "first", prompt, 11, 193};
        const auto output = run(a, "first", 0, true);
        Ids extension = prompt;
        extension.insert(extension.end(), output.begin(), output.end());
        for (uint32_t j = 0; j < 17; ++j) extension.push_back(1117 + j);
        Example b{dir / "follow", extension, 11, 33};
        Example edit{dir / "edited", extension, 11, 17};
        edit.tokens.back() += 5;
        Example changed{dir / "reseed", prompt, 12, 17};
        run(b, "follow", 0, true);
        run(edit, "edited", 0, true);
        run(changed, "reseed", 0, true);
        const size_t appended = mixed ? p-1 : p+a.count-1;
        reset();
        run(a, "new", 0);
        run(b, "append", appended);
        run(b, "retry", b.tokens.size()-1);
        run(edit, "edit-last", b.tokens.size()-1);
        run(a, "rewind", p-1);
        run(b, "direct-append", mixed ? 0 : appended, false, {}, 0, true);
        reset("chat");
        run(a, "chat", 0);
        c->save_live();
        reset("chat");
        run(b, "restart-append", appended);
        c->save_live();
        reset("chat");
        run(b, "restart-retry", b.tokens.size()-1);
        if (mixed) {
            reset("disk", 0);
            run(a, "disk-only", 0);
            c->save_live();
            reset("disk", 0);
            run(a, "disk-only-retry", p-1);
        }
        reset("suspended");
        run(a, "resume-twice", 0, false, [&](int stop, size_t sampled) {
            reset("suspended");
            require(c->affinity({a.tokens, {}}, a.seed) == p, "missing matching reply affinity");
            require(c->affinity({a.tokens, {}}, changed.seed) < p, "changed seed claimed a reply");
            if (stop == 1) {
                run(changed, "changed-seed", mixed ? p-1 : 0);
                require(c->affinity({a.tokens, {}}, a.seed) == p, "changed seed consumed reply");
                reset("suspended");
                // Later IDs are exactly equal. The new request needs those rows
                // under prompt precision. The interrupted request still needs
                // them under reply precision when it is subsequently resumed.
                run(b, "fork-before-resume", mixed ? p-1 : p+sampled-1);
                c->save_live();
            }
        });
        c->save_live();
        reset("suspended");
        require(c->affinity({a.tokens, {}}, a.seed) < p, "consumed reply still has full affinity");
        if (mixed) run(a, "retry-after-resume", p-1);
    }
};

int main(int argc, char** argv) try {
    require(argc == 8, "cache_trace WEIGHTS DRAFT_OR_DASH 0|24|48|mixed IDS OUT VRAM_ROWS GRAPHS");
    std::cout << std::unitbuf;
    const std::string mode = argv[3];
    const bool mixed = mode == "mixed", draft = std::string(argv[2]) != "-";
    const auto ids = read_ids(argv[4]);
    require(ids.size() > 1 && ids.size() + 244 <= 4096, "prompt length");
    const fs::path out = argv[5];
    require(fs::create_directories(out), "output must be a new directory");
    Engine e;
    e.int8_passes = Engine::parse_int8_passes(mixed ? "48" : mode);
#if N2_MIXED_CACHE
    e.int8_prefill_only = mixed;
#else
    require(!mixed, "stock engine has no mixed policy");
#endif
    e.kv_vram_rows = std::stoi(argv[6]);
    e.use_cuda_graphs = std::stoi(argv[7]) != 0;
    if (draft) e.extra_reserve = e.draft_reserve(e.prefill_chunk);
    e.init(argv[1], 4096, KV_Q8, 0, 0, true);
    if (draft) e.load_drafter(argv[2]);
    e.warm_up();
    require(e.int8_count() == (mixed ? 0 : e.int8_passes), "wrong response binding");
#if N2_MIXED_CACHE
    require(e.mixed_precision() == mixed && e.int8_count(Engine::Phase::Prompt) == e.int8_passes, "wrong prompt binding");
#endif
    std::cout << "BOUND " << mode << " draft=" << draft << " resident=" << e.tail.vram_rows
              << " graph=" << e.use_cuda_graphs << " vram=" << e.gpu.vram_allocated << '\n';
    const auto pinned = e.gpu.host_pinned_allocated, device = e.gpu.vram_allocated;
    Suite suite{e, out, mixed ? 4800u : (unsigned)e.int8_passes, mixed, {}};
    suite.check(ids);
    require(e.gpu.host_pinned_allocated == pinned && e.gpu.vram_allocated == device, "engine allocation changed");
    std::cout << "PASS runs=" << suite.runs << " rows=" << suite.rows << " words=" << suite.rows*Engine::VOCAB
              << " drafts=" << suite.proposals << " rounds=" << suite.rounds << '\n';
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "ERROR " << ex.what() << '\n';
    return 1;
}
