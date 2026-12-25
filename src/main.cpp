#include "n2_engine.h"
#include "bpe_tokenizer.h"
#include "hf_downloader.h"
#include "http_server.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#include <limits.h>
#endif

namespace fs = std::filesystem;

static constexpr const char* APP_VERSION = "1.0.0";

static std::string get_exe_dir() {
#ifdef _WIN32
    char buf[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    return fs::path(buf).parent_path().string();
#else
    char buf[PATH_MAX] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf).parent_path().string();
    }
    return ".";
#endif
}

static std::string find_file(const std::string& explicit_path, const std::vector<std::string>& candidates) {
    if (!explicit_path.empty()) {
        if (fs::exists(explicit_path)) return explicit_path;
        return "";
    }
    for (const auto& c : candidates) {
        if (!c.empty() && fs::exists(c)) return c;
    }
    return "";
}

static void print_banner() {
    printf("================================================================\n");
    printf("  Neutrino-2 Pascal Edition v%s (GTX 1060 6GB Mobile Optimized)\n", APP_VERSION);
    printf("  Powered by Neutrino, Fermion Research\n");
    printf("================================================================\n");
}

static void print_help() {
    print_banner();
    printf(
        "\nUsage: neutrino2.exe [options]\n\n"
        "Modes:\n"
        "  --serve                Start Web Chat UI + OpenAI API server (default)\n"
        "  --cli                  Interactive streaming terminal chat\n"
        "  --prompt \"<text>\"      Run a single prompt and exit\n"
        "  --bench                Run prefill, decode & long-context benchmark\n"
        "  --download             Download neutrino-2-mac.weights (4.51 GiB) and exit\n"
        "  --encode \"<text>\"      Encode text with tokenizer and print token IDs\n\n"
        "Hardware & Memory Options:\n"
        "  --kv <fp16|q8|q8q4|q4> KV cache precision (default: q8 = 16K ctx in 4.95 GiB!)\n"
        "                         q8q4 = q8 for the sliding-window layers, q4 for the global ones: long\n"
        "                         contexts at nearly q4 size, with far less drift\n"
        "                         q4 supports 32K ctx in 4.97 GiB; fp16 for <=4K-8K\n"
        "  --ctx <N>              Max context length (default: 16384 for q8, 32768 for q4, 4096 for fp16)\n"
        "  --kv-vram-ctx <N>      Keep the long-range KV cache of the first N tokens in VRAM and stream the rest from RAM\n"
        "                         (default: as many as fit; 0 = all). Shorter contexts run at full speed.\n"
        "  --prefill-chunk <N>    Prompt tokens processed per pass, 1-256 (default: 256, less if VRAM is tight)\n"
        "  --vram-cap <MiB>       VRAM limit in MiB (0 = what is free at startup)\n"
        "  --device <idx>         CUDA GPU index (default: 0)\n"
        "  --no-graph             Disable CUDA Graph capture\n\n"
        "Generation & Server Options:\n"
        "  --port <N>             HTTP server port (default: 8080)\n"
        "  --no-browser           Do not auto-open browser on --serve\n"
        "  --effort <level>       Thinking effort: none|low|medium|high (default: medium)\n"
        "  --temp <f>             Sampling temperature (default: 0.6; 0 = greedy)\n"
        "  --top-p <f>            Top-p nucleus sampling (default: 0.95)\n"
        "  --top-k <n>            Top-k sampling (default: 64)\n"
        "  --max-tokens <n>       Max generated tokens (default: 2048)\n"
        "  --weights <path>       Path to neutrino-2-mac.weights\n"
        "  --tokenizer <path>     Path to tokenizer.json\n"
        "  --verify-sha256        Verify SHA-256 checksum after download\n"
        "  --version              Show version & license attribution\n"
        "  --help                 Show this help\n"
    );
}

static void stream_generate(Neutrino2Engine& eng, Neutrino2Tokenizer& tok,
                            const std::vector<uint32_t>& prompt_ids,
                            float temp, float top_p, int top_k, int max_tokens,
                            bool reuse_prefix,
                            std::string& out_answer, std::string& out_reasoning,
                            double& out_ttft_ms, double& out_tps, int& out_ntoks) {
    std::vector<float> logits(Neutrino2Engine::VOCAB);
    std::mt19937 rng((uint32_t)std::chrono::steady_clock::now().time_since_epoch().count());

    auto t0 = std::chrono::steady_clock::now();
    size_t reused = 0;
    uint32_t cur_tok = eng.prefill(prompt_ids, (temp > 1e-4f) ? logits.data() : nullptr, reuse_prefix, &reused);
    if (temp > 1e-4f) {
        cur_tok = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, {}, 1.0f, rng);
    }
    auto t_first = std::chrono::steady_clock::now();
    out_ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

    bool in_thinking = false;
    bool printed_think_hdr = false;
    std::vector<uint32_t> recent;
    out_answer.clear();
    out_reasoning.clear();
    out_ntoks = 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_tokens; ++step) {
        if (cur_tok == Neutrino2Tokenizer::EOS_ID) break;
        if (cur_tok == Neutrino2Tokenizer::CONTENT_THINK_ID) {
            in_thinking = true;
            if (!printed_think_hdr) { printf("\x1b[90m[Thinking]\n"); fflush(stdout); printed_think_hdr = true; }
        } else if (cur_tok == Neutrino2Tokenizer::CONTENT_TEXT_ID) {
            if (in_thinking) { printf("\n[/Thinking]\x1b[0m\n"); fflush(stdout); }
            in_thinking = false;
        } else if (cur_tok == Neutrino2Tokenizer::END_MSG_ID) {
            if (in_thinking) { printf("\n[/Thinking]\x1b[0m\n"); fflush(stdout); in_thinking = false; }
        } else if (cur_tok < 199998) {
            std::string piece = tok.decode_token(cur_tok);
            if (in_thinking) out_reasoning += piece;
            else out_answer += piece;
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }

        if (eng.pos + 1 >= eng.max_seq) break;
        recent.push_back(cur_tok);
        if (recent.size() > 64) recent.erase(recent.begin());

        if (temp > 1e-4f) {
            eng.forward_1tok(cur_tok, true, logits.data());
            cur_tok = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, recent, 1.05f, rng);
        } else {
            cur_tok = eng.forward_1tok(cur_tok, true, nullptr);
        }
        out_ntoks++;
    }
    if (in_thinking) printf("\x1b[0m");
    printf("\n");
    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    out_tps = (out_ntoks > 0 && dec_ms > 0.1) ? (out_ntoks * 1000.0 / dec_ms) : 0.0;
}

static void run_bench(Neutrino2Engine& eng) {
    printf("\n================ Neutrino-2 Pascal Benchmark ================\n");
    // 1. Warmup & capture CUDA graphs
    eng.reset_cache();
    uint32_t tok = eng.prefill({ 200002, 200004 }, nullptr, false);
    for (int i = 0; i < 6; ++i) tok = eng.forward_1tok(tok, true, nullptr);

    // 2. Prefill 128 tokens
    eng.reset_cache();
    std::vector<uint32_t> p128(128, 3575);
    p128[0] = 200001; p128[1] = 200004;
    auto tp0 = std::chrono::steady_clock::now();
    tok = eng.prefill(p128, nullptr, false);
    double pf128_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    // 3. Short-context decode (64 tokens @ pos 128..192)
    auto td0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 64; ++i) tok = eng.forward_1tok(tok, true, nullptr);
    double dec64_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    double dec_tps = 64.0 * 1000.0 / dec64_ms;

    // 4. Long-context prefill (2049 tokens if ctx >= 2200) and decode (32 tokens after it)
    double long_tps = 0.0, pf2k_ms = 0.0;
    if (eng.max_seq >= 2200) {
        std::vector<uint32_t> p2k(2049, 3575);
        p2k[0] = 200001; p2k[1] = 200004;
        auto tl = std::chrono::steady_clock::now();
        tok = eng.prefill(p2k, nullptr, false);
        pf2k_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl).count();
        auto tl0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; ++i) tok = eng.forward_1tok(tok, true, nullptr);
        double dl_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        long_tps = 32.0 * 1000.0 / dl_ms;
    }

    double gtx1060_scale = (eng.gpu.info.est_bw_gbs > 10.0) ? (192.0 / eng.gpu.info.est_bw_gbs) : 1.0;
    bool is_pascal_1060 = (eng.gpu.info.cc_major == 6 && eng.gpu.info.cc_minor == 1);

    printf("  GPU              : %s (sm_%d%d, %d SMs, ~%.0f GB/s)\n",
           eng.gpu.info.name.c_str(), eng.gpu.info.cc_major, eng.gpu.info.cc_minor,
           eng.gpu.info.sm_count, eng.gpu.info.est_bw_gbs);
    printf("  VRAM Peak        : %.1f MiB (Weights=%.1f, KV=%.1f, Scratch=%.1f)\n",
           eng.gpu.vram_peak / 1048576.0, eng.W.gpu_weight_bytes / 1048576.0,
           eng.kv_bytes_total / 1048576.0, eng.scratch_bytes_total / 1048576.0);
    printf("  CUDA Graphs      : %s\n", (eng.use_cuda_graphs && eng.gpu.cu.has_graphs) ? "ENABLED (native)" : "disabled");
    printf("  Prefill (128 tok): %.1f ms  (%.1f tok/s)\n", pf128_ms, 128.0 * 1000.0 / pf128_ms);
    if (pf2k_ms > 0.0) printf("  Prefill (2K tok) : %.1f ms  (%.1f tok/s)\n", pf2k_ms, 2049.0 * 1000.0 / pf2k_ms);
    printf("  Decode (pos 128) : %.2f ms/tok  (%.1f tok/s)", dec64_ms / 64.0, dec_tps);
    if (!is_pascal_1060) printf("  [Est GTX 1060 6GB: ~%.1f tok/s]", dec_tps * gtx1060_scale);
    printf("\n");
    if (long_tps > 0.0) {
        printf("  Decode (pos 2048): %.2f ms/tok  (%.1f tok/s)", 1000.0 / long_tps, long_tps);
        if (!is_pascal_1060) printf("  [Est GTX 1060 6GB: ~%.1f tok/s]", long_tps * gtx1060_scale);
        printf("\n");
    }
    printf("=============================================================\n");
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    // Enable ANSI colors on Windows 10/11 console
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD dwMode = 0;
    if (GetConsoleMode(hOut, &dwMode)) SetConsoleMode(hOut, dwMode | 0x0004);
#endif

    try {
        std::string mode = "serve";
        std::string weights_path, tok_path, single_prompt, encode_text;
        std::string kv_str = "q8";
        std::string effort = "medium";
        int ctx = 0;
        int prefill_chunk = 256, kv_vram_rows = -1;
        uint64_t vram_cap_mib = 0;
        int dev_idx = 0;
        int port = 8080;
        bool open_browser = true;
        bool auto_download = false;
        bool verify_sha = false;
        bool no_graph = false;
        float temp = 0.6f, top_p = 0.95f;
        int top_k = 64, max_tokens = 2048;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") { print_help(); return 0; }
            else if (a == "--version" || a == "-v") { print_banner(); return 0; }
            else if (a == "--serve") mode = "serve";
            else if (a == "--cli") mode = "cli";
            else if (a == "--bench") mode = "bench";
            else if (a == "--download") { mode = "download"; auto_download = true; }
            else if (a == "--prompt" && i + 1 < argc) { mode = "prompt"; single_prompt = argv[++i]; }
            else if (a == "--encode" && i + 1 < argc) { mode = "encode"; encode_text = argv[++i]; }
            else if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
            else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
            else if (a == "--kv" && i + 1 < argc) kv_str = argv[++i];
            else if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
            else if (a == "--kv-vram-ctx" && i + 1 < argc) kv_vram_rows = atoi(argv[++i]);
            else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::max(1, atoi(argv[++i]));
            else if (a == "--vram-cap" && i + 1 < argc) vram_cap_mib = strtoull(argv[++i], nullptr, 10);
            else if (a == "--device" && i + 1 < argc) dev_idx = atoi(argv[++i]);
            else if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
            else if (a == "--no-browser") open_browser = false;
            else if (a == "--no-graph") no_graph = true;
            else if (a == "--verify-sha256") verify_sha = true;
            else if (a == "--effort" && i + 1 < argc) effort = argv[++i];
            else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        }

        fs::path exe_dir(get_exe_dir());
#ifdef _WIN32
        const char* home_env = getenv("USERPROFILE");
#else
        const char* home_env = getenv("HOME");
#endif
        fs::path home_dir = home_env ? fs::path(home_env) : fs::path();

        // Locate tokenizer.json
        tok_path = find_file(tok_path, {
            (exe_dir / "tokenizer.json").string(),
            "tokenizer.json",
            (exe_dir / "models" / "tokenizer.json").string(),
            home_dir.empty() ? "" : (home_dir / ".fermion" / "models" / "tokenizer.json").string(),
            (exe_dir.parent_path() / ".venv" / "Lib" / "site-packages" / "fermion" / "_neutrino2" / "tokenizer" / "tokenizer.json").string()
        });

        if (mode == "encode") {
            if (tok_path.empty()) throw std::runtime_error("tokenizer.json not found.");
            Neutrino2Tokenizer tok;
            tok.load(tok_path, true);
            auto ids = tok.encode(encode_text);
            printf("[");
            for (size_t i = 0; i < ids.size(); ++i) printf("%s%u", i ? ", " : "", ids[i]);
            printf("]\n");
            return 0;
        }

        print_banner();

        // Locate or auto-download neutrino-2-mac.weights
        std::string default_dl_path = (exe_dir / "models" / "neutrino-2-mac.weights").string();
        weights_path = find_file(weights_path, {
            default_dl_path,
            (exe_dir / "neutrino-2-mac.weights").string(),
            (fs::path("models") / "neutrino-2-mac.weights").string(),
            "neutrino-2-mac.weights",
            home_dir.empty() ? "" : (home_dir / ".fermion" / "models" / "neutrino-2-mac.weights").string()
        });

        if (weights_path.empty() || mode == "download") {
            std::string dest = weights_path.empty() ? default_dl_path : weights_path;
            if (!weights_path.empty() && mode == "download") {
                printf("[download] Weights already exist at: %s\n", weights_path.c_str());
                if (verify_sha) {
                    printf("[verify] Computing SHA-256...\n");
                    std::string got = HfDownloader::sha256_file(weights_path);
                    printf("[verify] SHA-256 = %s (%s)\n", got.c_str(),
                           got == HfDownloader::MODEL_SHA256 ? "OK" : "MISMATCH!");
                }
                return 0;
            }
            printf("\n[setup] Model weights (neutrino-2-mac.weights, 4.51 GiB) not found locally.\n");
            printf("        Source : %s\n", HfDownloader::MODEL_URL);
            printf("        Target : %s\n", dest.c_str());
            if (!auto_download) {
                printf("\nPress ENTER to download now (resumable), or Ctrl+C to cancel... ");
                fflush(stdout);
                std::string dummy;
                std::getline(std::cin, dummy);
            }
            fs::create_directories(fs::path(dest).parent_path());
            HfDownloader::download_file(HfDownloader::MODEL_URL, dest, HfDownloader::MODEL_BYTES);
            if (verify_sha) {
                printf("[verify] Checking SHA-256 integrity...\n");
                std::string got = HfDownloader::sha256_file(dest);
                if (got != HfDownloader::MODEL_SHA256) {
                    throw std::runtime_error("SHA-256 mismatch! Got " + got);
                }
                printf("[verify] SHA-256 verified OK!\n");
            }
            weights_path = dest;
            if (mode == "download") return 0;
        }

        // Resolve KV mode & sensible default context length for GTX 1060 6GB
        KvMode kv = KV_Q8;
        if (!parse_kv_mode(kv_str, kv)) throw std::runtime_error("unknown --kv '" + kv_str + "' (use fp16, q8, q8q4 or q4)");
        if (ctx <= 0) {
            ctx = (kv == KV_Q4 || kv == KV_Q8Q4) ? 32768 : (kv == KV_Q8 ? 16384 : 4096);
        }

        Neutrino2Engine eng;
        eng.use_cuda_graphs = !no_graph;
        eng.prefill_chunk = prefill_chunk;
        eng.kv_vram_rows = kv_vram_rows;
        auto t0 = std::chrono::steady_clock::now();
        eng.init(weights_path, ctx, kv, vram_cap_mib, dev_idx, false);
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[startup] Model ready in %.2fs (VRAM %.1f MiB, CUDA Graphs %s)\n",
               load_s, eng.gpu.vram_peak / 1048576.0,
               (eng.use_cuda_graphs && eng.gpu.cu.has_graphs) ? "ON" : "OFF");

        eng.warm_up();
        size_t free_vram = 0, total_vram = 0;
        eng.gpu.cu.check(eng.gpu.cu.cuMemGetInfo_v2(&free_vram, &total_vram), "cuMemGetInfo");
        printf("[startup] Warmed up. Memory use is final: %.0f MiB of VRAM (%.0f MiB left free), %.0f MiB of pinned RAM\n",
               eng.gpu.vram_allocated / 1048576.0, free_vram / 1048576.0, eng.gpu.host_pinned_allocated / 1048576.0);

        if (mode == "bench") {
            run_bench(eng);
            return 0;
        }

        if (tok_path.empty()) {
            throw std::runtime_error("tokenizer.json not found! Place tokenizer.json next to neutrino2.exe.");
        }
        Neutrino2Tokenizer tok;
        tok.load(tok_path, false);

        if (mode == "prompt") {
            std::vector<ChatMessage> msgs = { { "user", single_prompt, "" } };
            std::string formatted = Neutrino2Tokenizer::format_chat(msgs, effort);
            auto ids = tok.encode(formatted);
            std::string ans, reas;
            double ttft = 0, tps = 0; int ntoks = 0;
            stream_generate(eng, tok, ids, temp, top_p, top_k, max_tokens, false, ans, reas, ttft, tps, ntoks);
            printf("\x1b[90m[%d tok · %.1f tok/s · TTFT %.0f ms]\x1b[0m\n", ntoks, tps, ttft);
            return 0;
        }

        if (mode == "cli") {
            printf("\nInteractive Chat Ready! Commands: /clear, /think none|low|medium|high, /temp <f>, /stats, /quit\n\n");
            std::vector<ChatMessage> history;
            std::string line;
            while (true) {
                printf("\x1b[36mYou>\x1b[0m ");
                fflush(stdout);
                if (!std::getline(std::cin, line)) break;
                if (line.empty()) continue;
                if (line == "/quit" || line == "/exit") break;
                if (line == "/clear") { history.clear(); eng.reset_cache(); printf("[cleared]\n"); continue; }
                if (line == "/stats") {
                    printf("[stats] ctx=%d/%d, VRAM=%.1f MiB, effort=%s, temp=%.2f\n",
                           eng.pos, eng.max_seq, eng.gpu.vram_allocated / 1048576.0, effort.c_str(), temp);
                    continue;
                }
                if (line.rfind("/think ", 0) == 0) { effort = line.substr(7); printf("[effort=%s]\n", effort.c_str()); continue; }
                if (line.rfind("/temp ", 0) == 0) { temp = (float)atof(line.c_str() + 6); printf("[temp=%.2f]\n", temp); continue; }

                history.push_back({ "user", line, "" });
                std::string formatted = Neutrino2Tokenizer::format_chat(history, effort);
                auto ids = tok.encode(formatted);
                printf("\x1b[32mNeutrino-2>\x1b[0m ");
                fflush(stdout);
                std::string ans, reas;
                double ttft = 0, tps = 0; int ntoks = 0;
                stream_generate(eng, tok, ids, temp, top_p, top_k, max_tokens, true, ans, reas, ttft, tps, ntoks);
                printf("\x1b[90m[%d tok · %.1f tok/s · TTFT %.0f ms · ctx %d/%d]\x1b[0m\n\n",
                       ntoks, tps, ttft, eng.pos, eng.max_seq);
                history.push_back({ "assistant", ans, reas });
            }
            return 0;
        }

        // Default: Web Chat UI + OpenAI API server
        HttpServer srv{ eng, tok };
        srv.run(port, open_browser);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "\nERROR: %s\n", e.what());
        return 1;
    }
}
