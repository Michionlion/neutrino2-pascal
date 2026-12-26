#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "n2_engine.h"
#include <chrono>
#include <fstream>
#include <limits>

static std::vector<uint32_t> parse_id_list(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        i = s.find_first_not_of("[], \n\r\t", i);
        if (i >= s.size()) break;
        uint32_t v = 0;
        auto result = std::from_chars(s.data() + i, s.data() + s.size(), v);
        if (result.ec != std::errc{}) throw std::runtime_error("invalid token or chunk size");
        i = result.ptr - s.data();
        out.push_back(v);
    }
    return out;
}

static std::vector<uint32_t> read_ids(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string text;
    std::getline(in, text, '\0');
    if (!in.eof() || in.bad()) throw std::runtime_error("cannot read text from --ids-file " + path);
    return parse_id_list(text);
}

static void dump_logits(const std::string& path, const std::vector<float>& logits) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && std::endian::native == std::endian::little);
    FILE* out = std::fopen(path.c_str(), "wbx");
    if (!out) throw std::runtime_error("cannot create --dump-logits file (use a new path): " + path);
    const size_t written = std::fwrite(logits.data(), sizeof(float), logits.size(), out);
    if (std::fclose(out) != 0 || written != logits.size()) {
        std::remove(path.c_str());
        throw std::runtime_error("failed writing --dump-logits file: " + path);
    }
}

static void check_sampling(Neutrino2Engine& eng) {
    auto& cu = eng.gpu.cu;
    const uint32_t best = 0;
    std::vector<float> scores(eng.VOCAB, -30.0f), fallback(eng.VOCAB);
    auto upload = [&] {
        const CUstream st = eng.gpu.stream;
        cu.check(cu.cuMemcpyHtoDAsync_v2(eng.head_out.logits, scores.data(), scores.size() * sizeof(float), st), "test logits");
        cu.check(cu.cuMemcpyHtoDAsync_v2(eng.head_out.id, &best, sizeof(best), st), "test argmax");
        cu.check(cu.cuMemcpyHtoDAsync_v2(eng.head_out.val, scores.data(), sizeof(float), st), "test maximum");
        eng.gpu.wait(st, "test upload");  // The CPU reference can modify scores in place.
    };

    // Token 0 ties token 1 after the penalty. Approximate division can break this tie.
    scores[0] = 4.03125f;
    scores[1] = scores[0] / 1.1f;
    upload();
    std::mt19937 ref(0), actual_rng(0);
    const uint32_t want = sampler::sample(scores, 1.0f, 0.95f, 1, {0}, 1.1f, ref);
    const uint32_t got = eng.sample_head_gpu(1.0f, 0.95f, 1, {0}, 1.1f, actual_rng, fallback);
    if (got != want || actual_rng != ref) throw std::runtime_error("repetition penalty changed the tie break");

    // The top 64 stay the same while extra low logits force a CPU handoff.
    // A different sum order can move the first cumulative probability just below 0.5.
    scores[0] = scores[1] = 0.0f;
    std::fill(scores.begin() + 2, scores.begin() + 64, -16.75f);
    for (int n : {64, 4096, 4097}) {
        std::fill(scores.begin() + 64, scores.begin() + n, -17.0f);
        upload();
        for (float p : {0.5f, 0.95f}) {
            std::mt19937 cpu(0), gpu(0);
            for (int i = 0; i < 8; ++i) {
                const uint32_t expected = sampler::sample(scores, 1.0f, p, 64, {}, 1.0f, cpu);
                const uint32_t actual = eng.sample_head_gpu(1.0f, p, 64, {}, 1.0f, gpu, fallback);
                if (actual != expected || gpu != cpu)
                    throw std::runtime_error("different token or RNG state at " + std::to_string(n) + " sampling candidates");
            }
        }
    }
    printf("[compare] same tokens and RNG state at 64, 4096 and 4097 sampling candidates\n");
}

// Like the CPU sampler, return token 0 and leave the RNG alone when a row has no finite score.
// The model's head cannot write such a row, not even from a broken hidden state, so this one is made up.
static void check_empty_row(Neutrino2Engine& eng) {
    auto& cu = eng.gpu.cu;
    const CUstream st = eng.gpu.stream;
    const uint32_t best = 0;
    const float best_val = -1e30f;          // where n2_argmax_stage1 starts
    std::vector<float> fallback(eng.VOCAB);
    for (float score : {-INFINITY, NAN}) for (int n_recent : {0, 1}) {     // penalizing token 0 looks for the maximum again
        std::vector<float> scores(eng.VOCAB, score);
        const std::vector<uint32_t> recent(n_recent, best);
        cu.check(cu.cuMemcpyHtoDAsync_v2(eng.head_out.logits, scores.data(), scores.size() * sizeof(float), st), "test logits");
        cu.check(cu.cuMemcpyHtoDAsync_v2(eng.head_out.id, &best, sizeof(best), st), "test argmax");
        cu.check(cu.cuMemcpyHtoDAsync_v2(eng.head_out.val, &best_val, sizeof(best_val), st), "test maximum");
        eng.gpu.wait(st, "test upload");    // The CPU reference can modify scores in place.
        std::mt19937 cpu(0), gpu(0);
        const uint32_t expected = sampler::sample(scores, 0.6f, 0.95f, 64, recent, 1.05f, cpu);
        const uint32_t actual = eng.sample_head_gpu(0.6f, 0.95f, 64, recent, 1.05f, gpu, fallback);
        if (actual != expected || gpu != cpu) throw std::runtime_error("different token or RNG state without a finite score");
    }
    printf("[compare] same token and RNG state without a finite score\n");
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
        int n_steps = 8;
        bool do_profile = false;
        bool compare = false, no_graph = false, have_ids = false;
        int kv_rows = 0, int8_passes = 0;
        size_t limit = 0;
        std::string dump_path;
        std::vector<uint32_t> chunks = { 64 };  // prefill chunk sizes; --compare checks each of them
        std::vector<uint32_t> prompt = { 200002 };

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
                if (*s == '-' || result.ec != std::errc{} || result.ptr != end)
                    throw std::runtime_error("invalid " + a);
            };
            if (a == "--weights") weights = next();
            else if (a == "--kv") {
                std::string k = next();
                if (!parse_kv_mode(k, kv)) throw std::runtime_error("unknown --kv " + k);
            }
            else if (a == "--ctx") number(ctx);
            else if (a == "--cap") number(cap_mib);
            else if (a == "--steps") number(n_steps);
            else if (a == "--ids" || a == "--ids-file") {
                if (have_ids) throw std::runtime_error("use only one --ids or --ids-file");
                prompt = a == "--ids" ? parse_id_list(next()) : read_ids(next());
                have_ids = true;
            }
            else if (a == "--limit") {
                number(limit);
                if (!limit) throw std::runtime_error("--limit must be positive");
            }
            else if (a == "--dump-logits") dump_path = next();
            else if (a == "--kv-vram-ctx") number(kv_rows);
            else if (a == "--int8-passes") int8_passes = Neutrino2Engine::parse_int8_passes(next());
            else if (a == "--no-graph") no_graph = true;
            else if (a == "--profile") do_profile = true;
            else if (a == "--chunk") chunks = parse_id_list(next());
            else if (a == "--compare") compare = true;
            else throw std::runtime_error("unrecognized option: " + a);
        }

        if (prompt.empty() || *std::max_element(prompt.begin(), prompt.end()) >= Neutrino2Engine::VOCAB)
            throw std::runtime_error("--ids or --ids-file must contain valid token IDs");
        if (limit && (!have_ids || limit > prompt.size()))
            throw std::runtime_error("--limit requires at least that many tokens from --ids or --ids-file");
        if (limit) prompt.resize(limit);
        if (chunks.empty() || *std::min_element(chunks.begin(), chunks.end()) == 0 ||
            *std::max_element(chunks.begin(), chunks.end()) > Neutrino2Engine::MAX_CHUNK)
            throw std::runtime_error("invalid --chunk");
        if (cap_mib > (UINT64_MAX >> 20)) throw std::runtime_error("invalid --cap");
        if (!dump_path.empty() && (compare || chunks.size() != 1))
            throw std::runtime_error("--dump-logits requires a single --chunk and cannot be used with --compare");
        if (compare && !have_ids) {
            // Exercise at least one full batch and a tail for the documented comparison.
            prompt.resize(*std::max_element(chunks.begin(), chunks.end()) + 17, 3575);
        }
        if (compare && (prompt.size() < 2 || prompt.size() < *std::max_element(chunks.begin(), chunks.end())))
            throw std::runtime_error("--compare needs at least two prompt tokens and one full batch of each requested width");
        constexpr int timed_steps = 5;
        const int profile_steps = do_profile && !compare ? 4 + 32 + timed_steps : 0;
        if (n_steps < 1 || ctx < 1 || prompt.size() + n_steps - 1 + profile_steps > (size_t)ctx)
            throw std::runtime_error("check --steps and --ctx against prompt size");
        Neutrino2Engine eng;
        eng.use_cuda_graphs = !no_graph;
        eng.kv_vram_rows = kv_rows;
        eng.int8_passes = int8_passes;
        eng.max_chunk = eng.prefill_chunk = (int)*std::max_element(chunks.begin(), chunks.end());
        auto t0 = std::chrono::steady_clock::now();
        eng.init(weights, ctx, kv, cap_mib, 0, false);
        if (eng.int8_count()) printf("[int8] attention projections in the last %d of %d passes\n", eng.int8_count(), eng.NUM_PASSES);
        if (*std::max_element(chunks.begin(), chunks.end()) > (uint32_t)std::max(eng.chunk_cap, 1))
            throw std::runtime_error("requested --chunk exceeds the allocated capacity, check --cap and --ctx");
        if (compare) {
            // Token-by-token prefill vs chunked prefill: logits after the prompt and the greedy continuation.
            // Use the exact width here. The serving scheduler can borrow
            // offload buffers, align starts, or split a 9..16 token batch.
            auto read = [&](size_t width, float* logits) {
                uint32_t t = 0;
                for (size_t i = 0; i < prompt.size(); i += width) {
                    const int n = (int)std::min(width, prompt.size() - i);
                    const bool last = i + n == prompt.size();
                    float* out = last ? logits : nullptr;
                    t = width == 1 ? eng.forward_1tok(prompt[i], last, out)
                                   : eng.forward_chunk(prompt.data() + i, n, last, out, (int)prompt.size());
                }
                return t;
            };
            auto run = [&](int ch, std::vector<float>& lg, std::vector<uint32_t>& gen, double& ms) {
                eng.reset_cache();
                // A skipped write must not inherit a correct row from the reference.
                const unsigned char value = ch == 1 ? 0 : 0xff;
                eng.fill_kv(value);
                if (eng.tail.on()) memset(eng.tail.host, value, eng.tail.host_bytes());
                eng.gpu.cu.check(eng.gpu.cu.cuStreamSynchronize(eng.gpu.stream), "initialize comparison");
                auto ta = std::chrono::steady_clock::now();
                uint32_t t = read(ch, lg.data());
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
                gen.assign(1, t);
                for (int s = 1; s < n_steps; ++s) { t = eng.forward_1tok(t, true, nullptr); gen.push_back(t); }
            };
            std::vector<float> l_ref(Neutrino2Engine::VOCAB), l_chk(Neutrino2Engine::VOCAB);
            std::vector<uint32_t> g_ref, g_chk;
            double ms_ref = 0, ms_chk = 0;
            run(1, l_ref, g_ref, ms_ref);
            bool ok = true;
            for (uint32_t chunk : chunks) {
                eng.reset_cache();
                if (chunk > 1) eng.forward_chunk(prompt.data(), (int)chunk, true);   // warm up this width
                run((int)chunk, l_chk, g_chk, ms_chk);
                printf("[compare] actual batches: %zux%u", prompt.size() / chunk, chunk);
                if (prompt.size() % chunk) printf(" 1x%zu", prompt.size() % chunk);
                printf("\n");
                double maxd = 0.0, maxv = 0.0;
                size_t arg_r = 0, arg_c = 0;
                for (size_t i = 0; i < l_ref.size(); ++i) {
                    if (!std::isfinite(l_ref[i]) || !std::isfinite(l_chk[i]))
                        throw std::runtime_error("nonfinite logit at " + std::to_string(i));
                    maxd = std::max(maxd, (double)fabsf(l_ref[i] - l_chk[i]));
                    maxv = std::max(maxv, (double)fabsf(l_ref[i]));
                    if (l_ref[i] > l_ref[arg_r]) arg_r = i;
                    if (l_chk[i] > l_chk[arg_c]) arg_c = i;
                }
                size_t same = 0;
                while (same < g_ref.size() && same < g_chk.size() && g_ref[same] == g_chk[same]) ++same;
                printf("[compare] prompt %zu tok | token-by-token %.1f ms (%.1f tok/s) | chunk %u: %.1f ms (%.1f tok/s, %.2fx)\n",
                       prompt.size(), ms_ref, prompt.size() * 1000.0 / ms_ref, chunk, ms_chk,
                       prompt.size() * 1000.0 / ms_chk, ms_ref / ms_chk);
                printf("[compare] logits max |diff| = %.6g (max |logit| %.3g), argmax %zu vs %zu, greedy continuation identical for %zu/%zu tokens\n",
                       maxd, maxv, arg_r, arg_c, same, g_ref.size());
                ok = ok && !memcmp(l_ref.data(), l_chk.data(), l_ref.size() * sizeof(float)) && g_ref == g_chk;
                if (!do_profile) continue;
                Neutrino2Engine::StageProfile sp;
                eng.gpu.cu.cuEventCreate(&sp.ev_a, CU_EVENT_DEFAULT);
                eng.gpu.cu.cuEventCreate(&sp.ev_b, CU_EVENT_DEFAULT);
                eng.reset_cache();
                eng.prof = &sp;
                read(chunk, l_chk.data());
                eng.prof = nullptr;
                eng.gpu.cu.cuEventDestroy_v2(sp.ev_a);
                eng.gpu.cu.cuEventDestroy_v2(sp.ev_b);
                double tot = 0;
                for (int b = 0; b < Neutrino2Engine::StageProfile::N; ++b) tot += sp.ms[b];
                printf("[profile] chunk %u: %.2f ms GPU per prompt token |", chunk, tot / prompt.size());
                for (int b = 0; b < Neutrino2Engine::StageProfile::N; ++b)
                    if (sp.launches[b]) printf(" %s %.2f", Neutrino2Engine::StageProfile::NAMES[b], sp.ms[b] / prompt.size());
                printf("\n");
            }
            check_sampling(eng);
            check_empty_row(eng);
            printf("[compare] %s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[parity] Loaded in %.2fs (peak VRAM=%.1f MiB / cap=%llu MiB)\n",
               load_s, eng.gpu.vram_peak / 1048576.0, (unsigned long long)(eng.gpu.vram_cap_bytes >> 20));

        std::vector<float> logits(Neutrino2Engine::VOCAB);
        auto tp0 = std::chrono::steady_clock::now();
        uint32_t tok = eng.prefill(prompt, logits.data());
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        // Top-5 logits after prefill
        std::vector<std::pair<float, uint32_t>> top(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite logit at " + std::to_string(i));
            top[i] = { logits[i], (uint32_t)i };
        }
        if (!dump_path.empty()) dump_logits(dump_path, logits);
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("[parity] Prefill %zu tok in %.2f ms (%.1f tok/s). Top-5:\n",
               prompt.size(), pf_ms, prompt.size() * 1000.0 / pf_ms);
        for (int i = 0; i < 5; ++i) {
            printf("  #%d: id=%u logit=%.5f\n", i + 1, top[i].second, top[i].first);
        }

        std::vector<uint32_t> gen;
        gen.push_back(tok);
        auto td0 = std::chrono::steady_clock::now();
        for (int s = 1; s < n_steps; ++s) {
            tok = eng.forward_1tok(tok, true, nullptr);
            gen.push_back(tok);
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        printf("[parity] Generated (%d tok): [", (int)gen.size());
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%u", i ? ", " : "", gen[i]);
        printf("]\n");
        if (n_steps > 1) {
            double tps = (n_steps - 1) * 1000.0 / dec_ms;
            printf("[speed] %s decode: %.2f ms/tok (%.1f tok/s)\n",
                   eng.gpu.info.name.c_str(), dec_ms / (n_steps - 1), tps);
        }

        if (do_profile) {
            // 1. Measure unprofiled wall-clock over 32 tokens after warmup
            for (int i = 0; i < 4; ++i) tok = eng.forward_1tok(tok, true, nullptr);
            auto tw0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 32; ++i) tok = eng.forward_1tok(tok, true, nullptr);
            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() / 32.0;

            // 2. Measure per-kernel GPU time over 5 steps
            Neutrino2Engine::StageProfile sp;
            eng.gpu.cu.cuEventCreate(&sp.ev_a, CU_EVENT_DEFAULT);
            eng.gpu.cu.cuEventCreate(&sp.ev_b, CU_EVENT_DEFAULT);
            eng.prof = &sp;
            for (int i = 0; i < timed_steps; ++i) tok = eng.forward_1tok(tok, true, nullptr);
            eng.prof = nullptr;
            eng.gpu.cu.cuEventDestroy_v2(sp.ev_a);
            eng.gpu.cu.cuEventDestroy_v2(sp.ev_b);

            double gpu_sum = 0.0;
            int tot_l = 0;
            for (int b = 0; b < Neutrino2Engine::StageProfile::N; ++b) {
                gpu_sum += sp.ms[b] / timed_steps;
                tot_l += sp.launches[b];
            }
            printf("\n[profile] Wall=%.2f ms/tok (%.1f tok/s) | Individually synchronized kernels=%.2f ms/tok (%.1f launches/tok)\n",
                   wall_ms, 1000.0 / wall_ms, gpu_sum, (double)tot_l / timed_steps);
            for (int b = 0; b < Neutrino2Engine::StageProfile::N; ++b) {
                double m = sp.ms[b] / timed_steps;
                double nl = (double)sp.launches[b] / timed_steps;
                if (nl > 0) {
                    printf("  %-14s : %6.3f ms (%5.1f%%)  [%5.1f launches, %5.1f us/launch]\n",
                           Neutrino2Engine::StageProfile::NAMES[b], m, gpu_sum ? 100.0 * m / gpu_sum : 0, nl, m * 1000.0 / nl);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
