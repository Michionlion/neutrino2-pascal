// Compare every verification row with single-token decoding, including partial commits.
// test_verify WEIGHTS DRAFTER [KV [VRAM_ROWS]] [--require-graphs] [--int8-passes N]
// test_verify --self-test    (no GPU or weights needed, also run with UBSan)
#include "n2_engine.h"
#include <climits>

static size_t target_launches(const Neutrino2Engine& e) {
    size_t total = e.decode_graph_launches() + e.graph_body.launches;
    for (const auto& graph : e.graph_spec) total += graph.launches;
    return total;
}

// reset_cache() preserves target rows. Old values could hide a missing write.
static void reset_kv(Neutrino2Engine& e, unsigned char fill) {
    e.reset_cache();
    e.fill_kv(fill);
    if (e.tail.on()) memset(e.tail.host, fill, e.tail.host_bytes());
}

// Compare one-token chunks with eager and replayed decode. Start at zero as
// well so we still exercise the direct graph when the boundary lies in RAM.
static void check_short_decode(Neutrino2Engine& e, bool strict) {
    constexpr int edge = n2_launch::GqaDirectKeys, count = 4;
    const uint32_t ids[count] = { 41, 782, 270, 89 };
    std::vector<float> ref((size_t)count * e.VOCAB), got(e.VOCAB);
    auto row = [&](int i) { return ref.data() + (size_t)i * e.VOCAB; };
    for (int begin : { 0, edge - 2 }) {
        const std::vector<uint32_t> prompt(begin, 1024);
        auto reset = [&](unsigned char fill) {
            reset_kv(e, fill);
            if (begin) e.prefill(prompt);
        };
        reset(0);
        uint32_t best[count];
        for (int i = 0; i < count; ++i) best[i] = e.forward_chunk(ids + i, 1, true, row(i));
        for (bool graphs : { false, true }) {
            e.use_cuda_graphs = graphs;
            reset(0xff);
            for (int i = 0; i < count; ++i) {
                const int pos = begin + i;
                const auto& graph = pos < edge ? e.graph_direct : e.graph_decode;
                const bool eligible = graphs && pos < e.tail.vram_rows;
                if (strict && eligible && !graph.exec)
                    throw std::runtime_error("decode graph missing after warm-up at " + std::to_string(pos));
                const auto before = graph.launches, all = target_launches(e);
                e.forward_1tok(ids[i], true, nullptr, false);
                const uint32_t pick = e.read_head(got.data());
                const size_t expected = eligible && graph.exec ? 1 : 0;
                if (graph.launches - before != expected || target_launches(e) - all != expected ||
                    e.pos != pos + 1 || pick != best[i] || memcmp(row(i), got.data(), got.size() * sizeof(float)))
                    throw std::runtime_error("short decode mismatch at " + std::to_string(pos));
            }
        }
    }
    printf("PASS decode from position zero and around position %d\n", edge);
}

// The final four activations of the last token must split the entire chunk,
// even when its other waves have no outliers. Use the loaded expert codebook.
static void check_moe_split(Neutrino2Engine& e) {
    auto& cu = e.gpu.cu;
    auto& c = e.C;
    auto put = [&](CUdeviceptr dst, const auto& data) {
        cu.check(cu.cuMemcpyHtoDAsync_v2(dst, std::data(data), std::size(data) * sizeof(data[0]), e.gpu.stream), "split input");
    };
    // At rate 8 the last state ends on a word boundary. State 0x32ae decodes
    // to (-w[2], -w[3], w[0], -w[1]) from codeword 442. On FV5.1 the sum
    // is 289, so an unsplit dot with four 127s wraps from 36703 to -28833.
    int8_t w[4];
    cu.check(cu.cuMemcpyDtoH_v2(w, e.W.exp_lut_i8 + 442 * 4, sizeof(w)), "split codeword");
    if (std::abs(127 * (-w[2] - w[3] + w[0] - w[1])) <= 32767)
        throw std::runtime_error("split fixture no longer overflows");
    // The first two inputs straddle the FV5.1 squared-norm cutoff (39399).
    // Unequal even/odd activations also catch reusing either packed pair.
    struct Case { int8_t x[4]; bool split; };
    constexpr Case cases[] = {
        {{127, 54, 127, 65}, false}, {{122, 92, 124, 26}, true},
        {{127, 112, 127, 112}, true}, {{-127, -127, -127, -127}, true},
        {{-126, 1, -127, -65}, false},
    };
    constexpr int T = 16, H = Neutrino2Engine::HIDDEN;
    const uint32_t meta[] = { 8, 8, 0, 0 };
    const std::vector<uint16_t> pay(72 * 4 * 576 * 8 / 2, 0x32ae);  // tiles × sub-blocks × bytes / 2
    const std::vector<uint16_t> al(H, 0x5080);  // half(36) cancels /36
    LayerWeights layer;
    layer.moe_gu_pay = layer.moe_dn_pay = c.start;  // scratch before the expert buffers
    layer.moe_gu_al = layer.moe_dn_al = layer.moe_dn_pay + pay.size() * 2;
    layer.moe_meta = layer.moe_dn_al + al.size() * 2;
    if (c.cap < T || layer.moe_meta + sizeof(meta) > c.shared) throw std::runtime_error("split scratch");
    put(layer.moe_dn_pay, pay);
    put(layer.moe_dn_al, al);
    put(layer.moe_meta, meta);
    int entries[T];
    for (int t = 0; t < T; ++t) entries[t] = t * 8;
    put(c.seg_entries, entries);
    for (int n = 3; n <= T; ++n) {
        const int list = n <= e.MOE_MID ? 1 : 2;
        const int counts[] = { 0, list == 1, list == 2 }, segment[] = { 0, n, 0, 0 };
        put(c.n_segs, counts);
        put(c.seg_info + list * 128 * sizeof(segment), segment);
        const int last = entries[n - 1];
        std::vector<int> x(T * e.DN_ROT);
        int* sub = x.data() + (last * 2 + 1) * 37 * 4;
        for (const auto& [v, split] : cases) {
            const int expected = -w[2] * v[0] - w[3] * v[1] + w[0] * v[2] - w[1] * v[3];
            memcpy(sub + 143, v, 4); // k = 8, q = 15
            sub[144] = 0x3f800000;  // scale 1
            sub[145] = 128 * (v[0] + v[1] + v[2] + v[3]);
            put(c.moe_dn_rot, x);
            e.experts(layer, T, true);
            float row[H];
            cu.check(cu.cuMemcpyDtoHAsync_v2(row, c.moe_dn + last * sizeof(row), sizeof(row), e.gpu.stream), "split output");
            const int nt = list == 1 ? e.MOE_MID : e.MOE_NT;
            const int offset = (n2_launch::MoEPack + n2_launch::MoEFlags) * nt + 8;
            int flag;
            cu.check(cu.cuMemcpyDtoHAsync_v2(&flag, c.moe_packed + offset * sizeof(int), sizeof(flag), e.gpu.stream), "split flag");
            e.gpu.wait(e.gpu.stream, "split projection");
            if (bool(flag) != split) throw std::runtime_error("wrong packed expert split at count " + std::to_string(n));
            for (float f : row) if (f != expected)
                throw std::runtime_error("packed expert mismatch at count " + std::to_string(n) +
                                         ": expected " + std::to_string(expected) + ", got " + std::to_string(f));
        }

        // Gate/up combines four sub-blocks. The second contribution rounds
        // away before the third cancels the first. Pairwise addition gives zero.
        const int values[] = {127, 1, -127, -1};
        std::vector<int> gate(T * 4 * 37 * 4);
        for (int i = 0; i < 4; ++i) {
            int* part = gate.data() + ((last >> 3) * 4 + i) * 37 * 4;
            memset(part + 143, values[i], 4);
            part[144] = i % 2 ? 0x36000000 : 0x3f800000;  // 2^-19 or 1
            part[145] = 128 * 4 * values[i];
        }
        put(c.ffn_rot, gate);
        e.experts(layer, T, false);
        float row[H];
        cu.check(cu.cuMemcpyDtoHAsync_v2(row, c.moe_gu + last * sizeof(row), sizeof(row), e.gpu.stream), "gate output");
        e.gpu.wait(e.gpu.stream, "gate projection");
        for (float f : row) if (f != (w[2] + w[3] - w[0] + w[1]) * 0x1p-19f)
            throw std::runtime_error("wrong gate/up reduction at count " + std::to_string(n));
    }
    printf("PASS packed expert split on full and partial segments\n");
}

// Experts 0..7 receive 1..8 tokens respectively. Rotate the assignment order
// so that the down projection must follow the entry, not just the token.
static void check_short_experts(Neutrino2Engine& e) {
    constexpr int T = 8, entries = T * 8;
    auto& c = e.C;
    if (c.cap < T || e.segment_width(T) != 4) throw std::runtime_error("short expert layout");
    auto& cu = e.gpu.cu;
    auto stream = e.gpu.stream;
    uint32_t ids[entries];
    for (int t = 0; t < T; ++t) for (int j = 0; j < 8; ++j)
        ids[t * 8 + ((j + t) & 7)] = t <= j ? j : 8 + t * 8 + j;
    cu.check(cu.cuMemcpyHtoDAsync_v2(c.top8_ids, ids, sizeof(ids), stream), "short expert IDs");

    const int saved = e.small_t;
    std::mt19937 rng(49);
    for (bool down : {false, true}) {
        std::vector<int> x((down ? entries * 2 : T * 4) * 37 * 4);
        for (size_t i = 0; i < x.size(); i += 37 * 4) {
            auto* bytes = reinterpret_cast<signed char*>(&x[i]);
            int sum = 0;
            for (int j = 0; j < 576; ++j) {
                bytes[j] = (int)(rng() % 255) - 127;
                sum += bytes[j];
            }
            x[i + 144] = 0x3c000000 + (rng() & 0x007fffff);
            x[i + 145] = 128 * sum;
        }
        cu.check(cu.cuMemcpyHtoDAsync_v2(down ? c.moe_dn_rot : c.ffn_rot, x.data(), x.size() * 4, stream), "short expert input");
        auto run = [&](int limit) {
            e.small_t = limit;
            int n = T, width = e.segment_width(T);
            void* args[] = { &c.top8_ids, &n, &width, &c.n_segs, &c.seg_info, &c.seg_entries };
            e.launch_b(8, e.fn_moe_group, 1, 1, 1, 256, 1, 1, args);
            std::vector<uint32_t> words(entries * e.HIDDEN);
            const auto dst = down ? c.moe_dn : c.moe_gu;
            cu.check(cu.cuMemsetD8Async(dst, limit ? 0xff : 0xfe, words.size() * 4, stream), "short expert sentinel");
            e.experts(e.W.layers[0], T, down);
            cu.check(cu.cuMemcpyDtoHAsync_v2(words.data(), dst, words.size() * 4, stream), "short expert output");
            e.gpu.wait(stream, "short experts");
            return words;
        };
        const auto reference = run(0);
        if (run(saved) != reference) throw std::runtime_error(down ? "short down mismatch" : "short gate/up mismatch");
    }
    puts("PASS short expert counts 1..8 match full projections");
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            using Engine = Neutrino2Engine;
            const auto limit = Engine::draft_reserve(Engine::MAX_CHUNK);
            for (int requested : { Engine::MAX_CHUNK + 1, 1 << 28, INT_MAX })
                if (Engine::draft_reserve(requested) != limit)
                    throw std::runtime_error("draft reserve exceeds the chunk layout limit");
            printf("PASS oversized drafter chunk requests\n");
            // The slots pay for the drafter's weights once, together with the model's. One byte less than
            // everything needs is refused, and what the attached slots take stays out of the first one's cap.
            constexpr uint64_t shared = DraftWeights::vram_bytes();
            for (int slots : {2, 4, 8}) for (bool draft : {false, true}) {
                constexpr uint64_t file = 4700ULL << 20, model = POLARIS ? Engine::resident_weights(file) : file;
                Engine e;
                e.max_seq = 8192;
                e.prefill_chunk = e.min_chunk = Engine::SMALL_T;    // nothing left to shrink
                e.extra_reserve = draft ? Engine::draft_reserve(Engine::SMALL_T) : 0;
                e.gpu.info.free_vram = 32768ULL << 20;
                const uint64_t first = e.session_budget(), other = first - (draft ? shared : 0), total = model + first + (slots - 1) * other;
                e.gpu.vram_cap_bytes = total;
                e.reserve_slots(file, slots, true);
                if (e.attached_budget() != other || e.session_budget() != first || e.gpu.vram_cap_bytes != model + first)
                    throw std::runtime_error("incorrect shared drafter budget");
                std::string refusal;
                e.gpu.vram_cap_bytes = total - 1;
                try { e.reserve_slots(file, slots, true); } catch (const std::runtime_error& ex) { refusal = ex.what(); }
                if (refusal.empty()) throw std::runtime_error("accepted a budget that is one byte short");
                const std::string weights = std::to_string((model + (draft ? shared : 0) + 1048575) >> 20) + " MiB of weights" + (draft ? " (129 MiB for the drafter)" : " and");
                if (refusal.find(weights) == std::string::npos) throw std::runtime_error("unclear refusal: " + refusal);
            }
            printf("PASS drafter weights counted once for all slots\n");
#ifndef N2_POLARIS
            {   // Without a GPU: a session's stream does not wait for the descriptors that it uploads when it gets the drafter.
                static bool arrived;
                Engine e;
                auto& cu = e.gpu.cu;
                cu.cuMemAlloc_v2 = [](CUdeviceptr* p, size_t n) { static CUdeviceptr next = 4096; *p = next; next += n; return 0; };
                cu.cuMemHostAlloc = [](void** p, size_t n, unsigned) { *p = calloc(1, n); return 0; };
                cu.cuMemHostGetDevicePointer_v2 = [](CUdeviceptr* d, void* p, unsigned) { *d = (CUdeviceptr)p; return 0; };
                cu.cuModuleGetFunction = [](CUfunction*, CUmodule, const char*) { return 0; };
                cu.cuMemsetD8Async = [](CUdeviceptr, unsigned char, size_t, CUstream) { return 0; };
                cu.cuMemsetD32Async = [](CUdeviceptr, unsigned, size_t, CUstream) { return 0; };
                cu.cuMemcpyHtoD_v2 = [](CUdeviceptr, const void*, size_t) { arrived = false; return 0; };
                cu.cuStreamSynchronize = [](CUstream s) { if (!s) arrived = true; return 0; };
                e.gpu.stream = &e;      // null is the stream that synchronous copies use
                e.chunk_cap = Engine::SMALL_T;
                DraftWeights owner;
                owner.identity = 1;
                arrived = true;
                e.attach_drafter(owner);
                for (auto& h : e.gpu.host_allocs) free(h.host);
                if (!e.spec_buf.descs || !arrived) throw std::runtime_error("the drafter is ready before its descriptors have arrived");
            }
            printf("PASS draft descriptors arrive before use\n");
#endif
            if constexpr (POLARIS) {
                constexpr uint64_t model = 4500ULL << 20;
                const uint64_t slot = Engine::estimate_kv_and_scratch_bytes(8192, KV_Q8) +
                    Engine::chunk_scratch_bytes(32) + Engine::draft_reserve(32);
                Engine e;
                e.max_seq = 8192;
                e.gpu.info.free_vram = 8192ULL << 20;
                auto plan = [&] {
                    e.gpu.vram_cap_bytes = model + 3 * slot - 2 * shared;
                    e.prefill_chunk = 512;
                    e.extra_reserve = Engine::draft_reserve(512);
                    e.reserve_slots(model + (120ULL << 20), 3, true);
                };
                plan();
                if (e.prefill_chunk != 32 || e.session_budget() != slot || e.gpu.vram_cap_bytes != model + slot)
                    throw std::runtime_error("incorrect resident slot or verification budget");
                // A narrow budget may fit exactly a single decode row, or
                // just enough scratch for the drafter's widest verification.
                for (int width : {1, Engine::SMALL_T}) {
                    const uint64_t narrow = Engine::estimate_kv_and_scratch_bytes(8192, KV_Q8) +
                        Engine::chunk_scratch_bytes(width) + (width == 1 ? 0 : Engine::draft_reserve(width));
                    e.prefill_chunk = 512;
                    e.extra_reserve = width == 1 ? 0 : Engine::draft_reserve(512);
                    e.gpu.vram_cap_bytes = model + 2 * narrow - (width == 1 ? 0 : shared);
                    e.reserve_slots(model + (120ULL << 20), 2, true);
                    if (e.prefill_chunk != width || e.session_budget() != narrow)
                        throw std::runtime_error("missed a narrow resident slot budget");
                }
                for (int limit : {1, 32, 64, 1024}) {
                    const int width = Engine::min_vision_chunk(limit);
                    const int required = std::min(64, limit);
                    if (VisionEncoder::max_tokens(Engine::chunk_scratch_bytes(width)) < required ||
                        VisionEncoder::max_tokens(Engine::chunk_scratch_bytes(width - 1)) >= required)
                        throw std::runtime_error("wrong picture workspace floor");
                }
                e.min_chunk = Engine::min_vision_chunk(1024);
                bool rejected = false;
                try { plan(); } catch (const std::runtime_error&) { rejected = true; }
                if (!rejected) throw std::runtime_error("accepted an over-budget vision session");
                // The draft reserve drops when verification fits inside the chunk.
                // A halving search misses this capacity between 64 and 128.
                e.gpu.vram_cap_bytes = model + 2 * (Engine::estimate_kv_and_scratch_bytes(8192, KV_Q8) +
                    Engine::chunk_scratch_bytes(120) + Engine::draft_reserve(120)) - shared;
                e.prefill_chunk = 512;
                e.extra_reserve = Engine::draft_reserve(512);
                e.reserve_slots(model + (120ULL << 20), 2, true);
                if (e.prefill_chunk != 120 || VisionEncoder::max_tokens(Engine::chunk_scratch_bytes(e.prefill_chunk)) < 1024)
                    throw std::runtime_error("lost picture capacity despite sufficient memory");
                printf("PASS resident Polaris slots and vision chunk floor\n");
            }
            return 0;
        }
        int int8_passes = 0;
        if (argc > 2 && std::string(argv[argc - 2]) == "--int8-passes") {
            int8_passes = Neutrino2Engine::parse_int8_passes(argv[argc - 1]);
            argc -= 2;
        }
        const bool strict = argc > 1 && std::string(argv[argc - 1]) == "--require-graphs";
        if (strict) --argc;
        if (argc < 3 || argc > 5) throw std::runtime_error("usage: test_verify WEIGHTS DRAFTER [KV [VRAM_ROWS]] [--require-graphs] [--int8-passes N]");
        KvMode kv = KV_Q8;
        if (argc > 3 && !parse_kv_mode(argv[3], kv)) throw std::runtime_error("invalid KV mode");
        Neutrino2Engine e;
        e.kv_vram_rows = argc > 4 ? std::stoi(argv[4]) : 0;
        e.int8_passes = int8_passes;
        e.extra_reserve = e.draft_reserve(e.prefill_chunk);
        e.init(argv[1], 2048, kv);
        if (e.int8_count()) printf("[int8] attention projections in the last %d of %d passes\n", e.int8_count(), e.NUM_PASSES);
        if constexpr (POLARIS) check_moe_split(e);
        if constexpr (BLACKWELL) check_short_experts(e);
        e.load_drafter(argv[2]);
        e.warm_up(true);

        // Check that warm-up actually created each graph, before any replay can create it lazily.
        auto one = [&](int pos) { return !e.tail.on() || (!BLACKWELL && pos < e.tail.vram_rows); };
        auto resident = [&](int pos, int n) {
            return n == 1 ? one(pos) : kv != KV_FP16 && pos + n <= e.tail.vram_rows;
        };
        if (strict) {
            int required = 0;
            for (int n = 1; n <= e.SMALL_T; ++n) if (resident(0, n)) {
                ++required;
                if (!e.graph_spec[n].exec)
                    throw std::runtime_error("missing verification graph after warm-up at width " + std::to_string(n));
            }
            if (!required) throw std::runtime_error("no verification width is eligible for graphs");
        }

        if (POLARIS && (kv == KV_Q8 || kv == KV_Q8Q4)) check_short_decode(e, strict);

        constexpr int anchor = 992;
        std::mt19937 rng(47);
        std::vector<uint32_t> tokens(anchor + 152 + e.SMALL_T);
        for (auto& id : tokens) id = 1000 + rng() % 95000;
        auto check_history = [&] {
            if (e.kv_tokens.size() != (size_t)e.pos || !std::equal(e.kv_tokens.begin(), e.kv_tokens.end(), tokens.begin()))
                throw std::runtime_error("wrong token history at position " + std::to_string(e.pos));
        };
        constexpr size_t tap_bytes = e.HIDDEN * sizeof(float), kv_bytes = 1024 * sizeof(uint16_t);
        auto start = [&](unsigned char fill) {
            reset_kv(e, fill);
            // A previous run may have written exactly the expected draft rows.
            for (const auto& layer : e.draft.L)
                for (CUdeviceptr ring : {layer.k_ring, layer.v_ring})
                    e.gpu.cu.check(e.gpu.cu.cuMemsetD8Async(ring, fill, layer.cap * kv_bytes, e.gpu.stream), "fill draft K/V");
        };
        // Check the preceding row for stray writes, every accepted row and any live
        // ring slots the rejected suffix would overwrite. Unused slots are undefined.
        // A nonzero stride also checks the four raw taps of a single-token call.
        auto draft_fields = [&](int begin, int n, int stride, auto visit) {
            if (stride) for (int i = 0; i < 4; ++i) visit(e.C.taps + i * stride * tap_bytes, tap_bytes);
            for (const auto& layer : e.draft.L) {
                for (int pos = begin; pos < begin + n; ++pos) {
                    if (!stride && pos >= e.pos && pos < layer.cap) continue;
                    const size_t row = (pos % layer.cap) * kv_bytes;
                    for (CUdeviceptr ring : {layer.k_ring, layer.v_ring}) visit(ring + row, kv_bytes);
                }
            }
            visit(e.draft.fin, tap_bytes);
        };
        auto draft_state = [&](int begin, int n, int stride = 0) {
            std::vector<uint8_t> state(2 * std::size(e.draft.L) * (n + 1) * kv_bytes + (stride ? 5 : 1) * tap_bytes);
            size_t offset = 0;
            // Read the preceding live row on singleton replays too. Never poison it.
            const int previous = begin > 0 ? 1 : 0;
            draft_fields(begin - previous, n + previous, stride, [&](CUdeviceptr src, size_t bytes) {
                e.gpu.cu.check(e.gpu.cu.cuMemcpyDtoHAsync_v2(state.data() + offset, src, bytes, e.gpu.stream), "draft state");
                offset += bytes;
            });
            e.gpu.wait(e.gpu.stream, "draft state");
            state.resize(offset);
            return state;
        };
        if (one(0)) {
            unsigned single_replays = 0;
            std::vector<uint32_t> picks;
            // Target logits alone cannot catch missing (or stale) draft taps.
            // Compare the four original inputs, all three K/V rows and the fused
            // input from position zero, even when the 992-token prefix would already reach RAM.
            std::vector<std::vector<uint8_t>> saved;
            enum { Chunk, Eager, Replay };
            for (auto path : {Chunk, Eager, Replay}) {
                e.use_cuda_graphs = path == Replay;
                const unsigned char fill = path == Chunk ? 0 : 0xff;
                start(fill);
                size_t index = 0;
                for (int begin : {0, anchor, 1022, 1090}) {
                    while (e.pos < begin)
                        e.forward_chunk(tokens.data() + e.pos, std::min(e.chunk_cap, begin - e.pos), false);
                    for (int t = 0; t < 4; ++t) {
                        const int pos = e.pos;
                        const bool fast = path != Chunk && one(pos);
                        const int stride = fast ? 1 : e.C.cap;
                        // Stale data from the reference or a previous lap must not pass as a write.
                        draft_fields(pos, 1, stride, [&](CUdeviceptr dst, size_t bytes) {
                            e.gpu.cu.check(e.gpu.cu.cuMemsetD8Async(dst, fill, bytes, e.gpu.stream), "poison draft state");
                        });
                        const uint32_t* next = &tokens[pos];
                        if (path == Chunk) picks.push_back(e.forward_chunk(next, 1, true));
                        else {
                            const auto& slot = e.graph_spec[1];
                            const auto before = slot.launches, all = target_launches(e);
                            e.spec_accepted = 0;
                            int calls = 0;
                            e.verify(next, 1, [&](int row) {
                                if (row != 0 || ++calls != 1) throw std::runtime_error("wrong single-token callback");
                                return e.read_head(nullptr);
                            });
                            if (calls != 1 || e.spec_accepted != 1 || e.spec_next != picks[index])
                                throw std::runtime_error("wrong single-token prediction at " + std::to_string(pos));
                            const auto replays = slot.launches - before;
                            if (replays != (path == Replay && fast && (strict || slot.exec) ? 1u : 0u) ||
                                target_launches(e) - all != replays)
                                throw std::runtime_error("unexpected single-token replay at " + std::to_string(pos));
                            single_replays += (unsigned)replays;
                        }
                        if (e.pos != pos + 1) throw std::runtime_error("single-token commit did not advance by one");
                        check_history();
                        auto state = draft_state(pos, 1, stride);
                        if (path == Chunk) saved.push_back(std::move(state));
                        else if (state != saved[index++])
                            throw std::runtime_error("wrong single-token draft state at " + std::to_string(pos));
                    }
                }
            }
            printf("single-token taps, draft inputs and K/V identical at 0..3, 992..995, 1022..1025 and 1090..1093 (%u replays)\n", single_replays);
        }

        using Batch = std::pair<int, int>;  // width, accepted
        auto check_batches = [&](int prefix, const std::vector<Batch>& batches) {
            int rows = 4;    // decode four more tokens after the last verification
            for (Batch b : batches) rows += b.second;
            if (prefix + rows + e.SMALL_T > (int)tokens.size()) throw std::runtime_error("not enough test tokens");
            const std::vector<uint32_t> prompt(tokens.begin(), tokens.begin() + prefix);
            const uint32_t* ids = tokens.data() + prefix;
            std::vector<float> ref((size_t)rows * e.VOCAB), got(e.VOCAB);
            auto expected = [&](int i) { return ref.data() + (size_t)i * e.VOCAB; };
            e.use_cuda_graphs = false;
            start(0);
            if (prefix) e.prefill(prompt);
            std::vector<uint32_t> samples(rows);
            auto sample = [&](std::mt19937& gen) { return e.sample_head_gpu(0.6f, 0.95f, 64, {}, 1.0f, gen, got); };
            std::mt19937 reference(37);
            std::vector<std::vector<uint8_t>> committed;
            auto step = [&](int i) {
                e.forward_1tok(ids[i], true, expected(i), true, true);
                samples[i] = sample(reference);
            };
            for (const auto& [n, accept] : batches) {
                const int begin = e.pos;
                for (int t = 0; t < accept; ++t) step(begin + t - prefix);
                committed.push_back(draft_state(begin, n));
            }
            for (int i = e.pos - prefix; i < rows; ++i) step(i);
            for (float f : ref) if (!std::isfinite(f)) throw std::runtime_error("nonfinite reference");

            for (bool graphs : { false, true }) {
                std::mt19937 gen(37);
                e.use_cuda_graphs = graphs;
                start(0xff);
                if (prefix) e.prefill(prompt);
                auto compare = [&](int i) {
                    if (memcmp(expected(i), got.data(), got.size() * sizeof(float)))
                        throw std::runtime_error("verification logits differ at position " + std::to_string(prefix + i));
                    if (sample(gen) != samples[i])
                        throw std::runtime_error("verification sample differs at position " + std::to_string(prefix + i));
                };
                int i = 0, launches = 0, eligible = 0;
                size_t batch = 0;
                for (const auto& [n, accept] : batches) {
                    std::vector<uint32_t> proposal(ids + i, ids + i + n);
                    for (int t = accept; t < n; ++t) proposal[t] ^= 1;
                    const auto& slot = e.graph_spec[n];
                    const auto before = slot.launches, all = target_launches(e);
                    const bool can_replay = graphs && resident(e.pos, n);
                    if (can_replay) ++eligible;
                    e.spec_accepted = 0;
                    int calls = 0;
                    e.verify(proposal.data(), n, [&](int row) {
                        if (row != calls++ || row >= accept) throw std::runtime_error("wrong verification callback");
                        const uint32_t best = e.read_head(got.data());
                        if (best != (uint32_t)(std::max_element(got.begin(), got.end()) - got.begin()))
                            throw std::runtime_error("wrong verification argmax at position " + std::to_string(prefix + i + row));
                        compare(i + row);
                        return ids[i + row + 1];  // force the chosen acceptance length
                    });
                    const auto replays = slot.launches - before;
                    // A failed capture leaves no executable. Direct launches are then valid.
                    if (replays != (can_replay && slot.exec ? 1u : 0u) || target_launches(e) - all != replays)
                        throw std::runtime_error("wrong graph replay count at width " + std::to_string(n));
                    launches += (int)replays;
                    i += accept;
                    if (calls != accept || e.spec_accepted != accept || e.pos != prefix + i ||
                        e.spec_buf.row != -1 || e.spec_pick || e.spec_next != ids[i])
                        throw std::runtime_error("wrong verification commit");
                    check_history();
                    if (draft_state(e.pos - accept, n) != committed[batch++])
                        throw std::runtime_error("wrong draft commit at " + std::to_string(e.pos - accept));
                }
                for (; i < rows; ++i) {
                    e.forward_1tok(ids[i], true, got.data());
                    compare(i);
                }
                if (gen != reference) throw std::runtime_error("wrong verification sampler RNG state");
                if (strict && graphs && launches != eligible)
                    throw std::runtime_error("expected graph replay for every eligible verification");
                printf("prefix %d, graphs %s, replayed %d/%d eligible batches, %d rows identical (%d logits each)\n",
                       prefix, graphs ? "on" : "off", launches, eligible, rows, e.VOCAB);
            }
        };
        // With a RAM tail the later sweep may not reject a single proposal in VRAM.
        // Reject on the first prediction for every width that fits, starting
        // with the widest. All of those batches end at the same resident row.
        if (e.tail.on()) {
            std::vector<Batch> early;
            for (int n = std::min(e.SMALL_T, e.tail.vram_rows); n >= 1; --n) early.push_back({ n, 1 });
            for (int n = 2; n <= e.SMALL_T; ++n) early.push_back({ n, n });
            check_batches(0, early);
        }

        // Accept full widths 1..7 to reach 1020. Reject across the wrap of the
        // sliding window, then try every remaining width and acceptance length.
        std::vector<Batch> batches;
        for (int n = 1; n < e.SMALL_T; ++n) batches.push_back({ n, n });
        for (int n = e.SMALL_T; n >= 1; --n)
            for (int a = 1; a <= n; ++a) batches.push_back({ n, a });
        check_batches(anchor, batches);
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
}
