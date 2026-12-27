#include <algorithm>
#include <cmath>
#include "n2_engine.h"
#include <chrono>
#include <fstream>
#include <sstream>

static std::vector<uint32_t> parse_id_list(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] < '0' || s[i] > '9')) i++;
        if (i >= s.size()) break;
        uint32_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (uint32_t)(s[i] - '0');
            i++;
        }
        out.push_back(v);
    }
    return out;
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
        uint64_t cap_mib = 5350;
        int n_steps = 8;
        bool do_profile = false;
        bool compare = false;
        std::vector<uint32_t> chunks = { 64 };  // prefill chunk sizes; --compare checks each of them
        std::vector<uint32_t> prompt = { 200002 };

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--weights" && i + 1 < argc) weights = argv[++i];
            else if (a == "--kv" && i + 1 < argc) {
                std::string k = argv[++i];
                if (!parse_kv_mode(k, kv)) throw std::runtime_error("unknown --kv " + k);
            }
            else if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
            else if (a == "--cap" && i + 1 < argc) cap_mib = strtoull(argv[++i], nullptr, 10);
            else if (a == "--steps" && i + 1 < argc) n_steps = atoi(argv[++i]);
            else if (a == "--ids" && i + 1 < argc) prompt = parse_id_list(argv[++i]);
            else if (a == "--profile") do_profile = true;
            else if (a == "--chunk" && i + 1 < argc) chunks = parse_id_list(argv[++i]);
            else if (a == "--compare") compare = true;
        }

        Neutrino2Engine eng;
        eng.prefill_chunk = (int)*std::max_element(chunks.begin(), chunks.end());
        auto t0 = std::chrono::steady_clock::now();
        eng.init(weights, ctx, kv, cap_mib, 0, false);
        if (compare) {
            // Token-by-token prefill vs chunked prefill: logits after the prompt and the greedy continuation.
            auto run = [&](int ch, std::vector<float>& lg, std::vector<uint32_t>& gen, double& ms) {
                eng.prefill_chunk = ch;
                eng.reset_cache();
                auto ta = std::chrono::steady_clock::now();
                uint32_t t = eng.prefill(prompt, lg.data());
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
                gen.assign(1, t);
                for (int s = 1; s < n_steps; ++s) { t = eng.forward_1tok(t, true, nullptr); gen.push_back(t); }
            };
            std::vector<float> l_ref(Neutrino2Engine::VOCAB), l_chk(Neutrino2Engine::VOCAB);
            std::vector<uint32_t> g_ref, g_chk;
            double ms_ref = 0, ms_chk = 0;
            run(1, l_ref, g_ref, ms_ref);
            const std::vector<uint32_t> full = prompt;
            bool ok = true;
            for (uint32_t chunk : chunks) {
                prompt.assign(full.begin(), full.begin() + std::min<size_t>(full.size(), chunk));
                run((int)chunk, l_chk, g_chk, ms_chk);  // warm-up: first-use kernel overheads
                prompt = full;
                run((int)chunk, l_chk, g_chk, ms_chk);
                double maxd = 0.0, maxv = 0.0;
                size_t arg_r = 0, arg_c = 0;
                for (size_t i = 0; i < l_ref.size(); ++i) {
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
                ok = ok && maxd == 0.0 && same == g_ref.size();  // chunking must not change a single bit
                if (!do_profile) continue;
                Neutrino2Engine::StageProfile sp;
                eng.gpu.cu.cuEventCreate(&sp.ev_a, CU_EVENT_DEFAULT);
                eng.gpu.cu.cuEventCreate(&sp.ev_b, CU_EVENT_DEFAULT);
                eng.reset_cache();
                eng.prof = &sp;
                eng.prefill(prompt, l_chk.data());
                eng.prof = nullptr;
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
               load_s, eng.gpu.vram_peak / 1048576.0, (unsigned long long)cap_mib);

        std::vector<float> logits(Neutrino2Engine::VOCAB);
        auto tp0 = std::chrono::steady_clock::now();
        uint32_t tok = eng.prefill(prompt, logits.data());
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        // Top-5 logits after prefill
        std::vector<std::pair<float, uint32_t>> top(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) top[i] = { logits[i], (uint32_t)i };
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
            printf("[speed] 4070 Ti decode: %.2f ms/tok (%.1f tok/s) | Est GTX 1060 (192 GB/s): ~%.1f tok/s\n",
                   dec_ms / (n_steps - 1), tps, tps * (192.0 / 504.0));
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
            for (int i = 0; i < 5; ++i) tok = eng.forward_1tok(tok, true, nullptr);
            eng.prof = nullptr;
            eng.gpu.cu.cuEventDestroy_v2(sp.ev_a);
            eng.gpu.cu.cuEventDestroy_v2(sp.ev_b);

            double gpu_sum = 0.0;
            int tot_l = 0;
            for (int b = 0; b < Neutrino2Engine::StageProfile::N; ++b) {
                gpu_sum += sp.ms[b] / sp.steps;
                tot_l += sp.launches[b] / sp.steps;
            }
            printf("\n[profile] Wall=%.2f ms/tok (%.1f tok/s) | Pure GPU sum=%.2f ms/tok | WDDM/Launch gap=%.2f ms/tok (%d launches/tok)\n",
                   wall_ms, 1000.0 / wall_ms, gpu_sum, wall_ms - gpu_sum, tot_l);
            for (int b = 0; b < Neutrino2Engine::StageProfile::N; ++b) {
                double m = sp.ms[b] / sp.steps;
                int nl = sp.launches[b] / sp.steps;
                if (nl > 0) {
                    printf("  %-14s : %6.3f ms (%5.1f%%)  [%3d launches, %5.1f us/launch]\n",
                           Neutrino2Engine::StageProfile::NAMES[b], m, 100.0 * m / gpu_sum, nl, m * 1000.0 / nl);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
