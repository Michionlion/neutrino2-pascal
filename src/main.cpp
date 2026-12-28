#include "n2_engine.h"
#include "bpe_tokenizer.h"
#include "hf_downloader.h"
#include "http_server.h"
#include "cache_lock.h"
#include "console_stop.h"
#include "state_store.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#include <limits.h>
#endif

namespace fs = std::filesystem;

static constexpr const char* APP_VERSION = "1.2.0";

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
        if (!fs::exists(explicit_path)) throw std::runtime_error("no such file: " + explicit_path);
        return explicit_path;
    }
    for (const auto& c : candidates) {
        if (!c.empty() && fs::exists(c)) return c;
    }
    return "";
}

// The number given to an option. "64k" is an error, not 64.
static double num_arg(const std::string& option, const char* text) {
    char* end = nullptr;
    const double v = strtod(text, &end);
    if (end == text || *end || !(std::abs(v) < 2e9)) throw std::runtime_error(option + " needs a number, not '" + text + "'");
    return v;
}
static int int_arg(const std::string& option, const char* text) {
    const double v = num_arg(option, text);
    if (v != (int)v) throw std::runtime_error(option + " needs a whole number, not '" + text + "'");
    return (int)v;
}

static void print_banner() {
    printf("================================================================\n");
    printf("  Neutrino-2 %s Edition v%s (%s)\n", n2_launch::Edition, APP_VERSION,
           BLACKWELL ? "RTX 50 series, sm_120" : POLARIS ? "Radeon RX 580 2048SP, gfx803" : "GTX 1060 6GB Mobile Optimized");
    printf("  Powered by Neutrino, Fermion Research\n");
    printf("================================================================\n");
}

static void print_help() {
    print_banner();
    printf(
        "\nUsage: neutrino2 [options]\n\n"
        "Modes:\n"
        "  --serve                Start Web Chat UI + OpenAI API server (default)\n"
        "  --cli                  Interactive streaming terminal chat\n"
        "  --prompt \"<text>\"      Run a single prompt and exit\n"
        "  --bench                Run prefill, decode & long-context benchmark\n"
        "  --bench-runs <N>       Repeat --bench after one load and warm-up (default: 1)\n"
        "  --bench-text <file>    Use text from a file for --bench (requires tokenizer.json)\n"
        "  --download             Download neutrino-2-mac.weights (4.51 GiB) and exit\n"
        "  --encode \"<text>\"      Encode text with tokenizer and print token IDs\n\n"
        "Hardware & Memory Options:\n"
        "  --kv <fp16|q8|q8q4|q4> KV cache precision (default: q8)\n"
        "                         q8q4 = q8 for the sliding-window layers, q4 for the global ones: long\n"
        "                         contexts at nearly q4 size, with far less drift\n"
#ifdef N2_BLACKWELL
        "  --ctx <N>              Per-slot context length (default: 131072 for one or two slots,\n"
        "                         65536 for three or four, 32768 for five to eight)\n"
#elif defined(N2_POLARIS)
        "  --ctx <N>              Default 131072 (fp16 65536), or with --slots > 1, 8192 (q4/q8q4 16384, fp16 4096)\n"
#else
        "  --ctx <N>              Max context length (default: 16384 for q8, 32768 for q4/q8q4, 4096 for fp16)\n"
#endif
        "  --kv-vram-ctx <N>      Keep the long-range KV cache of the first N tokens in VRAM and stream the rest from RAM\n"
        "                         (default: as many as fit; 0 = all). Shorter contexts run at full speed.\n"
        "  --draft <path>         Speculative decoding with Neutrino-2-Draft (neutrino-2-draft-mac-v4.weights).\n"
        "                         Same output, faster; takes ~200 MiB of VRAM\n"
        "  --vision <path>        Read pictures, with the encoder of Inkling-2-Mini (tools/fetch_vision.py gets it).\n"
        "                         It takes no VRAM: its weights are copied from the file when a picture arrives\n"
        "  --image-tokens <N>     Scale pictures down to this many tokens of 40 x 40 pixels (default: 1024)\n"
#ifdef N2_BLACKWELL
        "  --prefill-chunk <N>    Prompt tokens processed per pass, 1-1024 (default: 1024, less if VRAM is tight)\n"
#else
        "  --prefill-chunk <N>    Prompt tokens processed per pass, 1-1024 (default: 512, less if VRAM is tight,\n"
        "                         up to 1024 while buffers for K/V in RAM are idle)\n"
#endif
#if !defined(N2_BLACKWELL) && !defined(N2_POLARIS)
        "  --int8-passes <N>      Experimental: INT8 attention projections in the last N of 48 passes (default: 0)\n"
        "                         Reads prompts faster. Answers can change. Each N keeps its own --cache-dir entries\n"
        "  --int8-prefill-only    48 INT8 prompt passes, zero reply passes. Uses separate prompt checkpoints\n"
        "  --cold-prompts         Disable prefix reuse, checkpoints and reply resume for matched cold requests\n"
#endif
        "  --vram-cap <MiB>       VRAM limit in MiB (0 = what is free at startup)\n"
        "  --device <idx>         GPU index (default: 0)\n"
        "  --no-graph             Disable GPU graph capture\n\n"
        "Generation & Server Options:\n"
        "  --port <N>             HTTP server port (default: 8080)\n"
#if defined(N2_BLACKWELL) || defined(N2_POLARIS)
        "  --slots <N>            1-8 independent server requests sharing GPU weights (default: 1)\n"
        "                         --ctx and --checkpoints are per slot. All slots must fit in VRAM.\n"
#endif
        "  --no-browser           Do not auto-open browser on --serve\n"
        "  --cache-dir <dir>      Save conversations and progress on disk. Retry the same request after a server\n"
        "                         failure to resume an unfinished reply (files contain unencrypted tokens)\n"
        "  --cache-size <MiB>     Limit for --cache-dir; the least recently used files go first (default: 4096)\n"
#if defined(N2_BLACKWELL) || defined(N2_POLARIS)
        "                         Slots share it equally. Files from runs with other --slots count too\n"
#endif
        "  --checkpoints <n>      In-memory checkpoints per live conversation (default: 3)\n"
#ifdef N2_BLACKWELL
        "  --host-checkpoints     Keep checkpoints in system RAM even if there is spare VRAM\n"
#endif
        "  --effort <level>       Thinking effort: none|minimal|low|medium|high|xhigh|max (default: medium)\n"
        "  --temp <f>             Sampling temperature (default: 0.6; 0 = greedy)\n"
        "  --top-p <f>            Top-p nucleus sampling (default: 0.95)\n"
        "  --top-k <n>            Top-k sampling (default: 64; 0 = no limit)\n"
        "  --max-tokens <n>       Max generated tokens (default: 2048; with --serve, what fits into the context)\n"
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
                            double& out_ttft_ms, double& out_tps, int& out_ntoks, PrefixCache* cache = nullptr) {
    std::mt19937 rng((uint32_t)std::chrono::steady_clock::now().time_since_epoch().count());

    auto t0 = std::chrono::steady_clock::now();
    size_t reused = 0;
    TokenDecoder dec(eng, temp, top_p, top_k, rng, Neutrino2Tokenizer::EOS_ID);
    uint32_t cur_tok = cache ? cache->start(dec, prompt_ids, 0, &reused) : dec.start(prompt_ids, reuse_prefix, &reused);
    auto t_first = std::chrono::steady_clock::now();
    out_ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

    bool in_thinking = false;
    bool printed_think_hdr = false;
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

        if (step + 1 >= max_tokens || (eng.pos + 1 >= eng.max_seq && dec.pending() == 0)) break;
        cur_tok = dec.next(cur_tok, max_tokens - step - 1);
        out_ntoks++;
    }
    if (in_thinking) printf("\x1b[0m");
    printf("\n");
    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    out_tps = (out_ntoks > 0 && dec_ms > 0.1) ? (out_ntoks * 1000.0 / dec_ms) : 0.0;
}

static std::vector<uint32_t> bench_ids(const std::string& path, const std::string& tok_path, int ctx) {
    const size_t count = ctx > 0 && ctx < 2200 ? 128 : 2049;   // all default contexts fit both prompts
    std::vector<uint32_t> ids{ 200001, 200004 };
    if (path.empty()) {
        ids.resize(count, 3575);
        return ids;
    }
    if (tok_path.empty()) throw std::runtime_error("--bench-text requires tokenizer.json (use --tokenizer)");
    std::ifstream in(path, std::ios::binary);
    std::string text, line;
    while (std::getline(in, line)) {
        if (!in.eof() && !line.empty() && line.back() == '\r') line.pop_back();
        text += line;
        if (!in.eof()) text += '\n';
    }
    if (!in.eof() || in.bad()) throw std::runtime_error("cannot read --bench-text file: " + path);
    Neutrino2Tokenizer tok;
    tok.load(tok_path, true);
    const auto tokens = tok.encode(chat::literal(std::move(text)));
    const size_t needed = count - ids.size();
    if (tokens.size() < needed)
        throw std::runtime_error("--bench-text needs at least " + std::to_string(needed) +
                                 " text tokens, got " + std::to_string(tokens.size()));
    ids.insert(ids.end(), tokens.begin(), tokens.begin() + needed);
    for (size_t n : { 128, 2049 }) {
        if (n > ids.size()) break;
        StateStore::Hash hash;
        hash.update(ids.data(), n * sizeof(uint32_t));
        printf("[bench] Text prompt %zu tokens, ID hash %016llx\n", n, (unsigned long long)hash.finish());
    }
    return ids;
}

struct BenchTimes {
    double prefill_ms, decode_ms;
    size_t graphs;
};

// Token 0 is the prefill result. Keep every greedy choice and compare outside the timed loops.
template<size_t N>
static BenchTimes bench_prompt(Neutrino2Engine& eng, const std::vector<uint32_t>& prompt,
                               int run, std::array<uint32_t, N>& first) {
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    std::array<uint32_t, N> ids;
    const auto p0 = Clock::now();
    ids[0] = eng.prefill(prompt, nullptr, false);  // no prefix reuse, resets KV and short convolutions
    const double prefill_ms = Millis(Clock::now() - p0).count();

    const size_t before = eng.decode_graph_launches();
    const auto d0 = Clock::now();
    for (size_t i = 1; i < N; ++i) ids[i] = eng.forward_1tok(ids[i - 1], true, nullptr);
    const double decode_ms = Millis(Clock::now() - d0).count();

    if (run == 1) first = ids;
    else for (size_t i = 0; i < N; ++i) {
        if (ids[i] != first[i])
            throw std::runtime_error("benchmark run " + std::to_string(run) + ", " + std::to_string(prompt.size()) +
                "-token prompt, greedy token " + std::to_string(i) + " (0 = prefill): expected " +
                std::to_string(first[i]) + " from run 1, got " + std::to_string(ids[i]));
    }
    return { prefill_ms, decode_ms, eng.decode_graph_launches() - before };
}

static void print_bench(const Neutrino2Engine& eng, BenchTimes short_run, BenchTimes long_run) {
    const auto [pf128_ms, dec64_ms, short_graphs] = short_run;
    const auto [pf2k_ms, dl_ms, long_graphs] = long_run;
    const double dec_tps = 64.0 * 1000.0 / dec64_ms;
    const double long_tps = dl_ms > 0.0 ? 32.0 * 1000.0 / dl_ms : 0.0;
    double gtx1060_scale = (eng.gpu.info.est_bw_gbs > 10.0) ? (192.0 / eng.gpu.info.est_bw_gbs) : 1.0;
    bool estimate = !POLARIS && !BLACKWELL && !(eng.gpu.info.cc_major == 6 && eng.gpu.info.cc_minor == 1);

    printf("  GPU              : %s (%s, %d %s, ~%.0f GB/s)\n",
           eng.gpu.info.name.c_str(), eng.gpu.info.arch().c_str(), eng.gpu.info.sm_count,
           POLARIS ? "CUs" : "SMs", eng.gpu.info.est_bw_gbs);
    printf("  VRAM Peak        : %.1f MiB (Weights=%.1f, KV=%.1f, Scratch=%.1f)\n",
           eng.gpu.vram_peak / 1048576.0, eng.W.gpu_weight_bytes / 1048576.0,
           eng.kv_bytes_total / 1048576.0, eng.scratch_bytes_total / 1048576.0);
    printf("  Decode via graph : %zu/64 short", short_graphs);
    if (pf2k_ms > 0.0) printf(", %zu/32 long", long_graphs);
    printf("\n");
    printf("  Prefill (128 tok): %.1f ms  (%.1f tok/s)\n", pf128_ms, 128.0 * 1000.0 / pf128_ms);
    if (pf2k_ms > 0.0) printf("  Prefill (2K tok) : %.1f ms  (%.1f tok/s)\n", pf2k_ms, 2049.0 * 1000.0 / pf2k_ms);
    printf("  Decode (pos 128) : %.2f ms/tok  (%.1f tok/s)", dec64_ms / 64.0, dec_tps);
    if (estimate) printf("  [Est GTX 1060 6GB: ~%.1f tok/s]", dec_tps * gtx1060_scale);
    printf("\n");
    if (long_tps > 0.0) {
        printf("  Decode (pos 2048): %.2f ms/tok  (%.1f tok/s)", 1000.0 / long_tps, long_tps);
        if (estimate) printf("  [Est GTX 1060 6GB: ~%.1f tok/s]", long_tps * gtx1060_scale);
        printf("\n");
    }
    printf("=============================================================\n");
}

static void run_bench(Neutrino2Engine& eng, int runs, const std::vector<uint32_t>& prompt) {
    const std::vector<uint32_t> p128(prompt.begin(), prompt.begin() + 128);
    const bool have_long = prompt.size() > p128.size();
    std::array<uint32_t, 1 + 64> short_ids{};
    std::array<uint32_t, 1 + 32> long_ids{};
    eng.kv_tokens.reserve(prompt.size() + (have_long ? 32 : 64));

    // Warm up and capture decode graphs once.
    uint32_t tok = eng.prefill({ 200002, 200004 }, nullptr, false);
    for (int i = 0; i < 6; ++i) tok = eng.forward_1tok(tok, true, nullptr);
    if (eng.draft_on) printf("[bench] Drafter loaded. Decode is still plain greedy, without speculation.\n");
    for (int run = 1; run <= runs; ++run) {
        printf("[bench] Run %d/%d, greedy decode after 128%s prompt tokens\n", run, runs, have_long ? " and 2049" : "");
        printf("\n================ Neutrino-2 %s Benchmark ================\n", n2_launch::Edition);
        const auto short_run = bench_prompt(eng, p128, run, short_ids);
        BenchTimes long_run{};
        if (have_long) long_run = bench_prompt(eng, prompt, run, long_ids);
        print_bench(eng, short_run, long_run);
        fflush(stdout);
    }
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
        int bench_runs = 0;
        std::string bench_text;
        std::string weights_path, tok_path, single_prompt, encode_text;
        std::string kv_str = "q8", draft_path, vision_path;
        int image_tokens = 1024;
        int int8_passes = 0;
        bool int8_prefill_only = false, cold_prompts = false, explicit_int8 = false;
        std::string effort = "medium";
        int ctx = 0;
        int prefill_chunk = BLACKWELL ? 1024 : 512, max_chunk = Neutrino2Engine::MAX_CHUNK, kv_vram_rows = -1;
        uint64_t vram_cap_mib = 0;
        int dev_idx = 0;
        int port = 8080;
        int slots = 1;
        bool open_browser = true;
        bool auto_download = false;
        bool verify_sha = false;
        std::string cache_dir;
        int checkpoints = 3, cache_mib = 4096;
        bool host_checkpoints = !BLACKWELL;
        bool no_graph = false;
        float temp = 0.6f, top_p = 0.95f;
        int top_k = 64, max_tokens = 0;     // 0: 2048 in the terminal, what the context has room for in the server

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") { print_help(); return 0; }
            else if (a == "--version" || a == "-v") { print_banner(); return 0; }
            else if (a == "--serve") mode = "serve";
            else if (a == "--cli") mode = "cli";
            else if (a == "--bench") mode = "bench";
            else if (a == "--bench-runs" && i + 1 < argc) {
                bench_runs = int_arg(a, argv[++i]);
                if (bench_runs < 1) throw std::runtime_error("--bench-runs must be at least 1");
            }
            else if (a == "--bench-text" && i + 1 < argc) {
                bench_text = argv[++i];
                if (bench_text.empty()) throw std::runtime_error("--bench-text needs a file path");
            }
            else if (a == "--download") { mode = "download"; auto_download = true; }
            else if (a == "--prompt" && i + 1 < argc) { mode = "prompt"; single_prompt = argv[++i]; }
            else if (a == "--encode" && i + 1 < argc) { mode = "encode"; encode_text = argv[++i]; }
            else if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
            else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
            else if (a == "--kv" && i + 1 < argc) kv_str = argv[++i];
            else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
            else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
            else if (a == "--image-tokens" && i + 1 < argc) image_tokens = int_arg(a, argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) ctx = int_arg(a, argv[++i]);
            else if (a == "--kv-vram-ctx" && i + 1 < argc) kv_vram_rows = int_arg(a, argv[++i]);
            else if (a == "--prefill-chunk" && i + 1 < argc) max_chunk = prefill_chunk = std::max(1, int_arg(a, argv[++i]));
            else if (a == "--int8-passes" && i + 1 < argc) {
                int8_passes = Neutrino2Engine::parse_int8_passes(argv[++i]);
                explicit_int8 = true;
            }
            else if (a == "--int8-prefill-only") int8_prefill_only = true;
            else if (a == "--cold-prompts") cold_prompts = true;
            else if (a == "--vram-cap" && i + 1 < argc) vram_cap_mib = (uint64_t)std::max(0, int_arg(a, argv[++i]));
            else if (a == "--device" && i + 1 < argc) dev_idx = int_arg(a, argv[++i]);
            else if (a == "--port" && i + 1 < argc) port = int_arg(a, argv[++i]);
            else if (a == "--slots" && i + 1 < argc) slots = int_arg(a, argv[++i]);
            else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
            else if (a == "--cache-size" && i + 1 < argc) cache_mib = int_arg(a, argv[++i]);
            else if (a == "--checkpoints" && i + 1 < argc) checkpoints = int_arg(a, argv[++i]);
            else if (a == "--host-checkpoints") host_checkpoints = true;
            else if (a == "--no-browser") open_browser = false;
            else if (a == "--no-graph") no_graph = true;
            else if (a == "--verify-sha256") verify_sha = true;
            else if (a == "--effort" && i + 1 < argc) effort = argv[++i];
            else if (a == "--temp" && i + 1 < argc) temp = (float)num_arg(a, argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) top_p = (float)num_arg(a, argv[++i]);
            else if (a == "--top-k" && i + 1 < argc) top_k = int_arg(a, argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = int_arg(a, argv[++i]);
            else throw std::runtime_error("unknown option, or its value is missing: " + a + " (see --help)");
        }
        if (effort == "off" || effort == "0") effort = "none";
        if (double level; !chat::effort_from_key(effort, level)) throw std::runtime_error("unknown --effort '" + effort + "' (see --help)");
        if (port < 1 || port > 65535) throw std::runtime_error("--port must be 1-65535");
        if (slots < 1 || slots > CacheTotal::MAX_SLOTS) throw std::runtime_error("--slots must be 1-8");
        if (slots > 1) {
            if (!BLACKWELL && !POLARIS) throw std::runtime_error("multiple slots require the Blackwell or Polaris build");
            if (mode != "serve") throw std::runtime_error("multiple slots require --serve");
            if (kv_vram_rows > 0) throw std::runtime_error("multiple slots require resident KV, omit --kv-vram-ctx");
        }
        if (checkpoints < 0 || checkpoints > 64) throw std::runtime_error("--checkpoints must be 0-64");
        if (cache_mib < 0) throw std::runtime_error("--cache-size must be 0 or more");
        if (int8_prefill_only) {
            if (explicit_int8 && int8_passes != 48) throw std::runtime_error("--int8-prefill-only requires 48 prompt passes");
            int8_passes = Neutrino2Engine::parse_int8_passes("48");
        }
        if (cold_prompts) {
            if (!cache_dir.empty()) throw std::runtime_error("cold prompts are incompatible with --cache-dir");
            checkpoints = 0;
        }
        if (kv_vram_rows < -1) throw std::runtime_error("--kv-vram-ctx must be 0 or more");
        if (image_tokens < 1) throw std::runtime_error("--image-tokens must be at least 1");
        if (ctx != 0 && ctx < 256) throw std::runtime_error("--ctx must be at least 256");
        if (bench_runs && mode != "bench") throw std::runtime_error("--bench-runs requires --bench");
        if (!bench_text.empty() && mode != "bench") throw std::runtime_error("--bench-text requires --bench");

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
        std::vector<uint32_t> bench_prompt_ids;
        if (mode == "bench") bench_prompt_ids = bench_ids(bench_text, tok_path, ctx);

        // Locate or auto-download neutrino-2-mac.weights
        std::string default_dl_path = (exe_dir / "models" / "neutrino-2-mac.weights").string();
        if (mode == "download" && !weights_path.empty() && !fs::exists(weights_path)) {
            default_dl_path = fs::absolute(weights_path).string();
            weights_path.clear();
        } else weights_path = find_file(weights_path, {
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
                if (!verify_sha) return 0;
                printf("[verify] Computing SHA-256...\n");
                const std::string got = HfDownloader::sha256_file(weights_path);
                const bool ok = got == HfDownloader::MODEL_SHA256;
                printf("[verify] SHA-256 = %s (%s)\n", got.c_str(), ok ? "OK" : "MISMATCH!");
                return ok ? 0 : 1;
            }
            printf("\n[setup] Model weights (neutrino-2-mac.weights, 4.51 GiB) not found locally.\n");
            printf("        Source : %s\n", HfDownloader::MODEL_URL);
            printf("        Target : %s\n", dest.c_str());
            if (!auto_download) {
                printf("\nPress ENTER to download now (resumable), or Ctrl+C to cancel... ");
                fflush(stdout);
                std::string dummy;
                if (!std::getline(std::cin, dummy)) throw std::runtime_error("no weights (use --weights, or --download to fetch them)");
            }
            fs::create_directories(fs::path(dest).parent_path());
            HfDownloader::download_file(HfDownloader::MODEL_URL, dest, HfDownloader::MODEL_BYTES);
            if (verify_sha) {
                printf("[verify] Checking SHA-256 integrity...\n");
                std::string got = HfDownloader::sha256_file(dest);
                if (got != HfDownloader::MODEL_SHA256) {
                    fs::rename(dest, dest + ".bad");        // or the next start would use it
                    throw std::runtime_error("SHA-256 mismatch! Got " + got + ". The file is now " + dest + ".bad");
                }
                printf("[verify] SHA-256 verified OK!\n");
            }
            weights_path = dest;
            if (mode == "download") return 0;
        }

        // The 8 GiB Polaris card has room for the full Q8 context.
        KvMode kv = KV_Q8;
        if (!parse_kv_mode(kv_str, kv)) throw std::runtime_error("unknown --kv '" + kv_str + "' (use fp16, q8, q8q4 or q4)");
        if (ctx <= 0) {
            if (BLACKWELL) ctx = slots <= 2 ? 131072 : slots <= 4 ? 65536 : 32768;
            else if (POLARIS && slots > 1) ctx = kv == KV_FP16 ? 4096 : kv == KV_Q8 ? 8192 : 16384;
            else if (POLARIS) ctx = kv == KV_FP16 ? 65536 : 131072;
            else ctx = (kv == KV_Q4 || kv == KV_Q8Q4) ? 32768 : (kv == KV_Q8 ? 16384 : 4096);
        }

        // Before the GPU is touched: a second server would not find room there. Released last, after every save.
        std::unique_ptr<CacheLock> cache_lock;
        if (mode == "serve" && !cache_dir.empty()) cache_lock = std::make_unique<CacheLock>(cache_dir);

        Neutrino2Engine eng;
        eng.use_cuda_graphs = !no_graph;
        eng.prefill_chunk = prefill_chunk; eng.max_chunk = max_chunk;
        if (!vision_path.empty()) eng.min_chunk = eng.min_vision_chunk(image_tokens);    // the encoder borrows chunk scratch
        eng.kv_vram_rows = kv_vram_rows;
        eng.int8_passes = int8_passes;
        eng.int8_prefill_only = int8_prefill_only;
        eng.cold_prompts = cold_prompts;
        if (!draft_path.empty()) eng.extra_reserve = Neutrino2Engine::draft_reserve(prefill_chunk);
        auto t0 = std::chrono::steady_clock::now();
        eng.init(weights_path, ctx, kv, vram_cap_mib, dev_idx, false, slots);
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[startup] Model ready in %.2fs (VRAM %.1f MiB, GPU Graphs %s)\n",
               load_s, eng.gpu.vram_peak / 1048576.0,
               (eng.use_cuda_graphs && eng.gpu.cu.has_graphs) ? "available" : "disabled");

        if (eng.cold_only()) printf("[startup] Cold requests, INT8 prompt passes %d, reply passes %d\n",
                                    eng.int8_count(Neutrino2Engine::Phase::Prompt), eng.int8_count());
        if (eng.mixed_precision() && !eng.cold_only())
            printf("[startup] INT8 prompt passes %d, reply passes %d, separate prompt cache\n",
                   eng.int8_count(Neutrino2Engine::Phase::Prompt), eng.int8_count());
        if (eng.int8_count()) printf("[startup] Experimental INT8 attention projections in the last %d of %d passes\n", eng.int8_count(), eng.NUM_PASSES);

        // Initialize and capture on one thread before publishing the listener.
        // Extra sessions must drain before the first engine destroys the context.
        std::vector<std::unique_ptr<Neutrino2Engine>> extra;
        std::vector<CUdeviceptr> checkpoint_arenas;
        uint64_t checkpoint_bytes = 0;
        uint64_t resident = 0, pinned = 0;
        size_t free_vram = 0, total_vram = 0;
        auto check_vram = [&] {
            eng.gpu.cu.check(eng.gpu.cu.cuMemGetInfo_v2(&free_vram, &total_vram), "cuMemGetInfo");
            if (slots > 1 && free_vram < Neutrino2Engine::SLOT_HEADROOM)
                throw std::runtime_error("less than 2 GiB free after slot warmup. Reduce --ctx or --slots.");
        };
        auto warm = [&](Neutrino2Engine& session) {
            if (!draft_path.empty()) {
                if (&session == &eng) session.load_drafter(draft_path);
                else session.attach_drafter(eng.draft);
            }
            if (!vision_path.empty()) session.load_vision(vision_path, image_tokens);
            // Prefer the requested model, context and scratch to checkpoints.
            // Reserve the same number of snapshots for every slot, or use
            // host RAM for all of them. Leave room for the driver and desktop.
            if (&session == &eng && mode == "serve" && checkpoints && !host_checkpoints &&
                !eng.W.offloaded_moe_layers && !eng.kv_vram_rows) {
                const uint64_t wanted = PrefixCache::checkpoint_bytes(eng) * checkpoints;
                const uint64_t free = eng.gpu.info.free_vram;
                const uint64_t reserved = (slots - 1) * eng.attached_budget() +
                    Neutrino2Engine::SLOT_HEADROOM + slots * (96ULL << 20);
                const uint64_t cap = std::min<uint64_t>(eng.gpu.vram_cap_bytes, free > reserved ? free - reserved : 0);
                if (eng.gpu.vram_allocated + slots * wanted <= cap) checkpoint_bytes = wanted;
            }
            checkpoint_arenas.push_back(checkpoint_bytes ? session.gpu.alloc(checkpoint_bytes, "checkpoints") : 0);
            session.warm_up(mode == "bench");
            resident += session.gpu.vram_allocated;
            pinned += session.gpu.host_pinned_allocated;
            check_vram();
        };
        warm(eng);
        for (int i = 1; i < slots; ++i) {
            auto next = std::make_unique<Neutrino2Engine>();
            next->use_cuda_graphs = eng.use_cuda_graphs;
            next->int8_passes = eng.int8_passes;
            next->int8_prefill_only = eng.int8_prefill_only;
            next->cold_prompts = eng.cold_prompts;
            next->attach_session(eng.gpu, eng.W, ctx, kv, eng.prefill_chunk, eng.attached_budget() + checkpoint_bytes);
            warm(*next);
            extra.push_back(std::move(next));
        }
        printf("[startup] Warmed up. Memory use is final: %.0f MiB of VRAM (%.0f MiB left free), %.0f MiB of pinned RAM\n",
               resident / 1048576.0, free_vram / 1048576.0, pinned / 1048576.0);

        if (mode == "bench") {
            run_bench(eng, bench_runs ? bench_runs : 1, bench_prompt_ids);
            return 0;
        }

        if (tok_path.empty()) {
            throw std::runtime_error("tokenizer.json not found! Place tokenizer.json next to neutrino2.exe.");
        }
        Neutrino2Tokenizer tok;
        tok.load(tok_path, false);

        const int cli_max_tokens = max_tokens > 0 ? max_tokens : 2048;
        if (mode == "prompt") {
            std::vector<ChatMessage> msgs = { { "user", single_prompt, "" } };
            std::string formatted = Neutrino2Tokenizer::format_chat(msgs, effort);
            auto ids = tok.encode(formatted);
            std::string ans, reas;
            double ttft = 0, tps = 0; int ntoks = 0;
            stream_generate(eng, tok, ids, temp, top_p, top_k, cli_max_tokens, false, ans, reas, ttft, tps, ntoks);
            printf("\x1b[90m[%d tok · %.1f tok/s · TTFT %.0f ms]\x1b[0m\n", ntoks, tps, ttft);
            return 0;
        }

        if (mode == "cli") {
            printf("\nInteractive Chat Ready! Commands: /clear, /think none|low|medium|high, /temp <f>, /stats, /quit\n\n");
            std::vector<ChatMessage> history;
            // A generated suffix must be read again as part of the next prompt.
            std::unique_ptr<PrefixCache> chat;
            if (eng.mixed_precision() && checkpoints) chat = std::make_unique<PrefixCache>(eng, checkpoints);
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
                if ((int)ids.size() >= eng.max_seq) {
                    printf("[the chat no longer fits into the context (%zu of %d tokens): /clear starts a new one]\n", ids.size(), eng.max_seq);
                    history.pop_back();
                    continue;
                }
                printf("\x1b[32mNeutrino-2>\x1b[0m ");
                fflush(stdout);
                std::string ans, reas;
                double ttft = 0, tps = 0; int ntoks = 0;
                stream_generate(eng, tok, ids, temp, top_p, top_k, cli_max_tokens, true, ans, reas, ttft, tps, ntoks, chat.get());
                printf("\x1b[90m[%d tok · %.1f tok/s · TTFT %.0f ms · ctx %d/%d]\x1b[0m\n\n",
                       ntoks, tps, ttft, eng.pos, eng.max_seq);
                history.push_back({ "assistant", ans, reas });
            }
            return 0;
        }

        // Default: Web Chat UI + OpenAI API server
        std::unique_ptr<CacheTotal> cache_total;
        std::vector<std::unique_ptr<PrefixCache>> caches;
        for (int i = 0; i < slots; ++i) {
            auto& cache = *caches.emplace_back(std::make_unique<PrefixCache>(i ? *extra[i - 1] : eng, checkpoints, checkpoint_arenas[i]));
            printf("[cache] slot %d/%d: %d checkpoints of %.0f MiB in %s\n", i + 1, slots, checkpoints,
                   cache.point_bytes / 1048576.0, checkpoint_bytes ? "VRAM" : "RAM");
            if (!cache_dir.empty()) {
                // A StateStore owns its directory and eviction list exclusively.
                const auto dir = slots == 1 ? cache_dir : CacheTotal::slot_dir(cache_dir, i);
                const auto budget = ((uint64_t)cache_mib << 20) / slots;
                cache.open(dir, budget);
                printf("[cache] %zu saved states in %s (%.1f of %.1f GB)\n", cache.store->entries.size(), dir.c_str(),
                       cache.store->total_bytes() / 1e9, budget / 1e9);
            }
        }
        if (!cache_dir.empty()) {
            std::vector<StateStore*> stores;
            for (const auto& c : caches) stores.push_back(c->store.get());
            cache_total = std::make_unique<CacheTotal>(cache_dir, stores, (uint64_t)cache_mib << 20);
            if (cache_total->old_states())
                printf("[cache] kept %zu states of other --slots settings (%.1f GB) until their space is needed\n",
                       cache_total->old_states(), cache_total->old_bytes() / 1e9);
        }
        if (POLARIS && slots > 1) check_vram();   // the cache copy streams are now live
        HttpServer srv(tok, caches, resident);
#ifdef _WIN32
        if (slots > 1) {
            if (!SetConsoleCtrlHandler(console_stop<HttpServer::shutdown_requested>, TRUE))
                throw std::runtime_error("cannot install the server stop handler");
        } else if (!cache_dir.empty()) {
            static HttpServer& active = srv;    // Windows runs console handlers on a separate thread.
            SetConsoleCtrlHandler([](DWORD) -> BOOL {
                if (active.stopping) return FALSE;
                active.stop();
                return TRUE;
            }, TRUE);
        }
#else
        static int wake[2];
        if (slots > 1) {
            static_assert(std::atomic<bool>::is_always_lock_free);
            struct sigaction sa = {};
            sa.sa_handler = [](int) { HttpServer::shutdown_requested.store(true); };
            sa.sa_flags = SA_RESETHAND;
            for (int sig : { SIGINT, SIGTERM }) sigaction(sig, &sa, nullptr);
        } else if (!cache_dir.empty() && pipe(wake) == 0) {        // Ctrl+C and a supervisor's SIGTERM save the conversation first; a second one kills
            struct sigaction sa = {};
            sa.sa_handler = [](int) { [[maybe_unused]] const auto n = write(wake[1], "", 1); };
            sa.sa_flags = SA_RESETHAND | SA_RESTART;
            for (int sig : { SIGINT, SIGTERM }) sigaction(sig, &sa, nullptr);
            std::thread([&srv] { char c; while (read(wake[0], &c, 1) != 1) {} srv.stop(); }).detach();
        }
#endif
        srv.defaults = { temp, top_p, (double)top_k, max_tokens > 0 ? max_tokens : -1.0, json::Value::make_string(effort) };
        srv.run(port, open_browser);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "\nERROR: %s\n", e.what());
        return 1;
    }
}
