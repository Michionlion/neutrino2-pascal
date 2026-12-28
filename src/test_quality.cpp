// Teacher-forced NLL over the full vocabulary, one forward_1tok() per token, or with --chunk from the rows of a
// chunked prefill. Usage and output format: tests/quality.md
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "n2_engine.h"
#include <fstream>
#include <limits>
#include <numeric>
#include <utility>

static std::vector<uint32_t> read_ids(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string s;
    std::getline(in, s, '\0');
    if (!in.eof() || in.bad()) throw std::runtime_error("cannot read text from --ids-file " + path);
    std::vector<uint32_t> out;
    for (size_t i = 0; (i = s.find_first_not_of("[], \n\r\t", i)) != std::string::npos;) {
        uint32_t id = 0;
        const auto result = std::from_chars(s.data() + i, s.data() + s.size(), id);
        if (result.ec != std::errc{} || id >= (uint32_t)Neutrino2Engine::VOCAB)
            throw std::runtime_error("invalid token ID at byte " + std::to_string(i) + " of " + path);
        i = result.ptr - s.data();
        out.push_back(id);
    }
    return out;
}

// Never replaces a file, and removes its own unless the whole run succeeds.
struct NewFile {
    std::string path;
    FILE* f = nullptr;
    void open(const std::string& p) {
        f = std::fopen(p.c_str(), "wbx");
        if (!f) throw std::runtime_error("cannot create output file (use a new path): " + p);
        path = p;
    }
    void write(const void* data, size_t bytes) {
        if (std::fwrite(data, 1, bytes, f) != bytes) throw std::runtime_error("failed writing " + path);
    }
    void close() {
        if (f && std::fclose(std::exchange(f, nullptr)) != 0) throw std::runtime_error("failed writing " + path);
    }
    void keep() { path.clear(); }
    ~NewFile() {
        if (f) std::fclose(f);
        if (!path.empty()) std::remove(path.c_str());
    }
};

struct Score {
    double nll;                     // nats
    std::array<uint32_t, 5> top;    // best first, the lower ID first among equal logits
};

static Score score(const std::vector<float>& logits, uint32_t target, std::vector<uint32_t>& order) {
    for (size_t i = 0; i < logits.size(); ++i)
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite logit at token " + std::to_string(i));
    std::iota(order.begin(), order.end(), 0u);
    Score s;
    std::partial_sort(order.begin(), order.begin() + s.top.size(), order.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    std::copy_n(order.begin(), s.top.size(), s.top.begin());
    // Leaving the best token out of the sum keeps small losses accurate. Neither term can be negative.
    // Kahan's correction matters: 200,000 similar terms all round the same way.
    const double peak = logits[s.top[0]];
    double rest = 0, excess = 0;
    for (size_t i = 0; i < logits.size(); ++i) if (i != s.top[0]) {
        const double term = std::exp(logits[i] - peak) - excess, next = rest + term;
        excess = (next - rest) - term;
        rest = next;
    }
    s.nll = (peak - logits[target]) + std::log1p(rest);
    return s;
}

static bool same_bits(const std::vector<float>& a, const float* b) {
    return !std::memcmp(a.data(), b, a.size() * sizeof(float));
}

// The chunks prefill() will use, and RAM for the last logits of each. All of it is reserved up front, so a run that
// needs too much stops before it loads the model or creates a file.
struct Chunks {
    static constexpr uint64_t ROW = Neutrino2Engine::VOCAB * sizeof(float);
    static constexpr uint64_t DEFAULT_MIB = 512;    // enough for 128K tokens in chunks of 256
    std::vector<size_t> ends;
    std::vector<float> last;
    void plan(size_t tokens, int width, uint64_t limit_mib, bool int8) {
        for (size_t at = 0; at < tokens; ends.push_back(at)) at += Neutrino2Engine::next_chunk(at, tokens - at, width, int8);
        // --ctx is an int and limits the number of chunks, so the product cannot overflow. limit_mib << 20 was checked.
        static_assert(ROW < (UINT64_MAX >> 32));
        const uint64_t need = ends.size() * ROW, mib = (need + (1 << 20) - 1) >> 20;
        const std::string what = std::to_string(mib) + " MiB of RAM for the last logits of " + std::to_string(ends.size()) + " chunks";
        if (need > limit_mib << 20)
            throw std::runtime_error("--chunk " + std::to_string(width) + " needs " + what + ", the limit is " + std::to_string(limit_mib) +
                                     " MiB. Use wider chunks or fewer tokens, or allow it with --chunk-ram " + std::to_string(mib));
        try { last.resize(need / sizeof(float)); }
        catch (const std::bad_alloc&) { throw std::runtime_error("cannot allocate " + what); }
    }
    float* row(size_t k) { return last.data() + k * Neutrino2Engine::VOCAB; }
};

// Chunks whose last logits are not those of a prefill that keeps no other row.
struct Drift {
    size_t chunks = 0, first = 0;   // how many, and the tokens read at the end of the first one
    double max = 0;
    void compare(const float* regular, const std::vector<float>& captured, size_t read) {
        for (size_t i = 0; i < captured.size(); ++i)
            if (!std::isfinite(regular[i]) || !std::isfinite(captured[i]))
                throw std::runtime_error("nonfinite logit at token " + std::to_string(i) + " after " + std::to_string(read) + " tokens");
        if (same_bits(captured, regular)) return;
        if (!chunks++) first = read;
        for (size_t i = 0; i < captured.size(); ++i) max = std::max(max, std::fabs((double)regular[i] - captured[i]));
    }
};

// Read `inputs` like prefill() and call row(n) once for every n from `first` on, in order, with the logits after n tokens in `logits`.
// Returns the chunk sizes.
template <class Row>
static std::string read_chunks(Neutrino2Engine& eng, const std::vector<uint32_t>& inputs, size_t first, Chunks& chunks,
                               std::vector<float>& logits, Drift& drift, Row row) {
    // prefill() itself says where its chunks end.
    const std::vector<size_t>& ends = chunks.ends;
    std::vector<size_t> seen;
    ReadHooks hooks;
    hooks.progress = [&](size_t at, double) { seen.push_back(at); };
    std::vector<float> last(logits.size());
    eng.prefill(inputs, last.data(), false, nullptr, hooks);
    if (seen != ends) throw std::logic_error("the prefill did not read the planned chunks");

    // Go through the same chunks twice. A skipped K/V write must not find the row of the pass before.
    auto pass = [&](bool capture, auto done) {
        eng.reset_cache();
        eng.fill_kv(0xff);
        for (size_t k = 0, at = 0; k < ends.size(); at = ends[k++]) {
            const int n = (int)(ends[k] - at);
            ChunkRows rows;
            // prefill() leaves a single token to forward_1tok(). Its only row is the result.
            if (n == 1) eng.forward_1tok(inputs[at], true, last.data());
            else        eng.forward_chunk(inputs.data() + at, n, true, last.data(), (int)inputs.size(), {}, capture ? &rows : nullptr);
            done(k, at, n, rows);
        }
    };
    const std::vector<float> whole = last;
    pass(false, [&](size_t k, size_t, int, const ChunkRows&) { std::copy(last.begin(), last.end(), chunks.row(k)); });
    if (!same_bits(whole, last.data())) throw std::runtime_error("separate chunks do not reproduce the prefill");
    pass(true, [&](size_t k, size_t at, int n, const ChunkRows& rows) {
        drift.compare(chunks.row(k), last, at + n);
        for (int t = 0; t < n; ++t) {
            if (at + t + 1 < first) continue;
            if (n == 1) logits = last;
            else        eng.read_row(rows, t, logits.data());
            if (t == n - 1 && !same_bits(logits, last.data())) throw std::runtime_error("the captured rows do not end with the chunk's own logits");
            row(at + t + 1);
        }
    });

    std::string sizes;
    for (size_t k = 0, run = 0; k < ends.size(); ++k) {
        const auto size = [&](size_t i) { return ends[i] - (i ? ends[i - 1] : 0); };
        ++run;
        if (k + 1 < ends.size() && size(k + 1) == size(k)) continue;
        sizes += " " + std::to_string(run) + "x" + std::to_string(size(k));
        run = 0;
    }
    return sizes;
}

int main(int argc, char** argv) {
    try {
#ifdef _WIN32
        const char* up = getenv("USERPROFILE");
        std::string weights = up ? (std::string(up) + "\\.fermion\\models\\neutrino-2-mac.weights")
                                 : "models\\neutrino-2-mac.weights";
#else
        const char* hm = getenv("HOME");
        std::string weights = hm ? (std::string(hm) + "/.fermion/models/neutrino-2-mac.weights")
                                 : "models/neutrino-2-mac.weights";
#endif
        KvMode kv = KV_FP16;
        int ctx = 4096;
        uint64_t cap_mib = POLARIS || BLACKWELL ? 0 : 5350;
        size_t start = 0, limit = 0, dump_index = 0;
        int chunk = 0;      // 0 = token by token
        uint64_t chunk_ram = 0;     // MiB, 0 = default
        bool no_graph = false, allow_drift = false;
        int int8_passes = 0;
        std::string ids_path, tsv_path, dump_path;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() {
                if (++i >= argc || !*argv[i] || !std::strncmp(argv[i], "--", 2))
                    throw std::runtime_error("missing value for " + a);
                return argv[i];
            };
            auto number = [&](auto& value) {
                const char* s = next();
                const char* end = s + std::strlen(s);
                const auto result = std::from_chars(s, end, value);
                if (*s == '-' || result.ec != std::errc{} || result.ptr != end || !value)
                    throw std::runtime_error("invalid " + a);
            };
            if (a == "--weights") weights = next();
            else if (a == "--kv") {
                std::string k = next();
                if (!parse_kv_mode(k, kv)) throw std::runtime_error("unknown --kv " + k);
            }
            else if (a == "--ctx") number(ctx);
            else if (a == "--cap") number(cap_mib);
            else if (a == "--ids-file") ids_path = next();
            else if (a == "--start") number(start);
            else if (a == "--limit") number(limit);
            else if (a == "--tsv") tsv_path = next();
            else if (a == "--dump-logits") dump_path = next();
            else if (a == "--dump-index") number(dump_index);
            else if (a == "--chunk") number(chunk);
            else if (a == "--chunk-ram") number(chunk_ram);
            else if (a == "--allow-width-drift") allow_drift = true;
            else if (a == "--int8-passes") int8_passes = Neutrino2Engine::parse_int8_passes(next());
            else if (a == "--no-graph") no_graph = true;
            else throw std::runtime_error("unrecognized option: " + a);
        }
        if (ids_path.empty() || !start || tsv_path.empty())
            throw std::runtime_error("--ids-file, --start and --tsv are required");
        std::vector<uint32_t> ids = read_ids(ids_path);
        if (limit > ids.size()) throw std::runtime_error("--limit exceeds the number of token IDs");
        if (limit) ids.resize(limit);
        if (start >= ids.size()) throw std::runtime_error("--start must leave at least one token to score");
        if (ids.size() - 1 > (size_t)ctx) throw std::runtime_error("--ctx is too small for the token IDs");
        if (cap_mib > (UINT64_MAX >> 20)) throw std::runtime_error("invalid --cap");
        if (dump_path.empty() != !dump_index) throw std::runtime_error("use --dump-logits and --dump-index together");
        if (dump_index && (dump_index < start || dump_index >= ids.size()))
            throw std::runtime_error("--dump-index must be a scored position");
        if (chunk && (chunk < 2 || chunk > Neutrino2Engine::MAX_CHUNK))
            throw std::runtime_error("--chunk must be 2 to " + std::to_string(Neutrino2Engine::MAX_CHUNK) + " (leave it out to read token by token)");
        if (allow_drift && !chunk) throw std::runtime_error("--allow-width-drift needs --chunk");
        if (chunk_ram && !chunk) throw std::runtime_error("--chunk-ram needs --chunk");
        if (chunk_ram > (UINT64_MAX >> 20)) throw std::runtime_error("invalid --chunk-ram");
        Chunks chunks;
        if (chunk) chunks.plan(ids.size() - 1, chunk, chunk_ram ? chunk_ram : Chunks::DEFAULT_MIB, int8_passes != 0);

        NewFile tsv, dump;
        tsv.open(tsv_path);
        if (dump_index) dump.open(dump_path);
        const std::string header = "index\ttarget\tnll\ttop1\ttop2\ttop3\ttop4\ttop5\n";
        tsv.write(header.data(), header.size());

        Neutrino2Engine eng;
        eng.use_cuda_graphs = !no_graph;
        eng.max_chunk = eng.prefill_chunk = chunk ? chunk : 1;
        eng.int8_passes = int8_passes;
        eng.init(weights, ctx, kv, cap_mib, 0, false);
        if (chunk && eng.chunk_cap != chunk)
            throw std::runtime_error("--chunk " + std::to_string(chunk) + " does not fit, there is room for " +
                                     std::to_string(std::max(eng.chunk_cap, 1)) + " (see --cap and --ctx)");

        std::vector<float> logits(Neutrino2Engine::VOCAB);
        std::vector<uint32_t> order(logits.size());
        double sum = 0;
        size_t correct = 0;
        size_t next = start;
        auto write_row = [&](size_t j) {        // `logits` follow ids[0..j-1]
            if (j != next++) throw std::logic_error("row " + std::to_string(j) + " is out of order");
            Score s;
            try { s = score(logits, ids[j], order); }
            catch (const std::exception& e) { throw std::runtime_error("index " + std::to_string(j) + ": " + e.what()); }
            sum += s.nll;
            correct += s.top[0] == ids[j];
            char row[160];
            const int n = std::snprintf(row, sizeof(row), "%zu\t%u\t%.16e\t%u\t%u\t%u\t%u\t%u\n",
                                        j, ids[j], s.nll, s.top[0], s.top[1], s.top[2], s.top[3], s.top[4]);
            tsv.write(row, (size_t)n);
            if (j == dump_index) {
                static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && std::endian::native == std::endian::little);
                dump.write(logits.data(), logits.size() * sizeof(float));
            }
        };
        std::string how = "token by token";
        if (chunk) {
            Drift drift;
            how = "chunks" + read_chunks(eng, { ids.begin(), ids.end() - 1 }, start, chunks, logits, drift, write_row);
            char text[160];
            std::snprintf(text, sizeof(text), "%zu chunks end with other logits than a regular prefill, first after %zu tokens, max |diff| %.6g",
                          drift.chunks, drift.first, drift.max);
            if (drift.chunks && !allow_drift)
                throw std::runtime_error(std::string(text) + ". Use --allow-width-drift only for kernels that round differently in wide chunks.");
            printf("[quality] %s\n", drift.chunks ? text : "Every chunk ends with the logits of a regular prefill");
        } else {
            for (size_t i = 0; i + 1 < start; ++i) eng.forward_1tok(ids[i], false);
            for (size_t j = start; j < ids.size(); ++j) {
                eng.forward_1tok(ids[j - 1], true, logits.data());
                write_row(j);
            }
        }
        if (next != ids.size()) throw std::logic_error("missing rows");
        tsv.close();
        dump.close();
        tsv.keep();
        dump.keep();

        const size_t count = ids.size() - start;
        StateStore::Hash hash;
        hash.update(ids.data(), ids.size() * sizeof(uint32_t));
        printf("[quality] %s K/V, ctx %d, start %zu, %zu positions (%zu..%zu), %s\n",
               kv_mode_name(kv), ctx, start, count, start, ids.size() - 1, how.c_str());
        if (int8_passes) printf("[quality] INT8 attention projections in the last %d passes\n", int8_passes);
        printf("[quality] Mean NLL %.12g nats, perplexity %.12g, top-1 accuracy %.2f%% (%zu/%zu)\n",
               sum / count, std::exp(sum / count), 100.0 * correct / count, correct, count);
        printf("[quality] %zu token IDs, ID hash %016llx, model identity %016llx\n",
               ids.size(), (unsigned long long)hash.finish(), (unsigned long long)eng.W.identity);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
