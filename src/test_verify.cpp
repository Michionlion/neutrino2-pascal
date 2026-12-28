// Compare every verification row with single-token decoding, including partial commits.
// test_verify WEIGHTS DRAFTER [KV [VRAM_ROWS]] [--require-graphs] [--int8-passes N]
// test_verify --self-test    (no GPU or weights needed, also run with UBSan)
#include "test_cache.h"
#include <array>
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

// Scores are constant or separated by 1024, so each probability is exactly zero or one.
// Negative keys with zero queries exercise signed zero beyond the bias
// range. The other queries distinguish heads and the dot reduction order.
static void check_attention_splits(Neutrino2Engine& e) {
    constexpr int T = 67, rows = 1152, scores = T * 24 * 16;
    auto& c = e.C;
    auto& cu = e.gpu.cu;
    auto stream = e.gpu.stream;
    CUdeviceptr k = c.start, v = k + rows * 2048, proj = v + rows * 2048, none = 0;
    if (e.attn_tokens(c.cap) < T || proj + 1024 * 16 * 4 > c.shared) throw std::runtime_error("attention scratch");
    auto fill = [&](CUdeviceptr p, int b, size_t n) { cu.check(cu.cuMemsetD8Async(p, b, n, stream), "attention fill"); };
    fill(k, 0xbc, rows * 2048);
    // Distinguish staged keys even in a moving window. For base 991 the
    // final split of token 65 starts at staged row 2. Everything before
    // it has the cached key in dimension 33, even across the boundary.
    std::vector<uint16_t> keys(T * 1024, 0xbcbc);
    for (int r = 0; r < T; ++r) for (int h = 0; h < 8; ++h) {
        const int i = r * 1024 + h * 128;
        keys[i + 34] = 0xbc00 + h * 128;
        if (r >= 2) keys[i + 33] = keys[i + 34];
    }
    cu.check(cu.cuMemcpyHtoDAsync_v2(c.k_stage, keys.data(), T * 2048, stream), "staged keys");
    std::vector<float> q(T * 3072), rel(T * 384), rp(1024 * 16);
    for (int h = 0; h < T * 24; ++h) {
        if (h % 48 == 0) continue;
        // The small tag on lane 8 survives only if lanes 0 and 16 cancel first.
        q[h * 128] = 1.f;
        q[h * 128 + 64] = -1.f;
    }
    // In a full window split s sees distances 64*(15-s) through 64*(16-s)-1.
    for (int dist = 0; dist < 1024; ++dist) {
        rp[16 * dist] = float(1 + dist / 64);
        rp[16 * dist + 1] = 1.f;
    }
    auto set = [&](CUdeviceptr dst, const std::vector<float>& src, bool active) {
        if (active) cu.check(cu.cuMemcpyHtoDAsync_v2(dst, src.data(), src.size() * 4, stream), "attention inputs");
        else fill(dst, 0, src.size() * 4);
    };
    set(proj, rp, true);
    // Avoid a 1024-row period that would hide a missing ring wrap.
    std::vector<uint16_t> values((rows + T) * 1024);
    for (int r = 0; r < rows + T; ++r) for (int j = 0; j < 1024; ++j)
        values[r * 1024 + j] = 0x3c00 + ((r * 73 + j + (r >> 10)) & 1023);  // half(1 + fraction/1024)
    // The three nonzero staged values sum to 2^-14 in order, zero in reverse.
    for (int r = 0; r < T; ++r) for (int h = 0; h < 8; ++h)
        values[(rows + r) * 1024 + h * 128] = r == 2 ? 0x7bff : r == 3 ? 0xfbff : r == 4 ? 0x0400 : 0;
    cu.check(cu.cuMemcpyHtoDAsync_v2(v, values.data(), rows * 2048, stream), "cached values");
    cu.check(cu.cuMemcpyHtoDAsync_v2(c.v_stage, values.data() + rows * 1024, T * 2048, stream), "staged values");
    std::vector<float> m(scores), l(scores), out(scores * 128);
    for (int win : {0, 1024}) for (int base : {0, 991, 1087}) {
        int cap = win ? win : rows, mode = KV_FP16;
        const bool bias = win && base >= win;
        const bool shifted = win && base == 991;
        // Poison the unused rows beyond the ring. Even zero queries must not read them.
        if (win) fill(k + win * 2048, 0xff, (rows - win) * 2048);
        // Head 1 crosses distance 1024 inside split 0. Its larger second-tile
        // maximum must discard the entire first tile and retain the dot.
        auto edge = [&](int h) { return !win && base == 1087 && h % 24 == 1; };
        for (int h = 0; h < T * 24; ++h) {
            const int d = !base ? 34 : shifted && h / 24 == 65 ? 33 : 32;
            std::fill_n(q.data() + h * 128 + 32, 3, 0.f);
            if (h % 48) q[h * 128 + d] = edge(h) ? 8.f : h * 0x1p-36f;
            rel[h * 16] = bias ? float(h + 1) : 0.f;
            rel[h * 16 + 1] = edge(h) ? 1024.f : 0.f;
        }
        set(c.q_ready, q, !bias);
        set(c.rel_bias, rel, true);
        void* args[] = { &c.q_ready, &k, &v, &none, &none, &c.k_stage, &c.v_stage, &none, &none,
                         &c.rel_bias, &proj, &c.part_out, &c.part_m, &c.part_l, &base, &win, &cap, &mode };
        auto transfer = [&](CUdeviceptr p, std::vector<float>& data) {
            cu.check(cu.cuMemcpyDtoHAsync_v2(data.data(), p, data.size() * 4, stream), "attention result");
        };
        fill(c.part_m, 0xff, m.size() * 4);
        fill(c.part_l, 0xff, l.size() * 4);
        fill(c.part_out, 0xff, out.size() * 4);
        e.launch_b(6, e.fn_gqa_chunk1, 8, 16, T, 128, 1, 1, args);
        transfer(c.part_m, m);
        transfer(c.part_l, l);
        transfer(c.part_out, out);
        e.gpu.wait(stream, "FP16 splits");
        for (int i = 0; i < scores; ++i) {
            const int end = base + i / 384 + 1, n = win ? std::min(end, win) : end;
            const int width = std::max(64, (n + 15) / 16), lo = end - n + i % 16 * width;
            const int hi = std::min(end, lo + width);
            // The half key 0xbcbc is exactly -1.18359375.
            const int h = i / 16;
            const bool staged = !base || (shifted && h / 24 == 65 && i % 16 == 15);
            const float key = staged ? -1.f - (h / 3 % 8) * 0.125f : -1.18359375f;
            const float dot = key * (edge(h) ? 8.f : h % 48 ? h * 0x1p-36f : 0.f) * 0.08838834764831845f;
            const bool nearer = edge(h) && hi > end - 1024;
            const int start = nearer ? std::max(lo, end - 1024) : lo;
            const float score = bias ? float(h + 1) * (16 - i % 16) : dot + (nearer ? 1024.f : 0.f);
            const float expected = lo < hi ? score : -1e30f;
            if (m[i] != expected || (expected == 0.f && std::signbit(m[i])) || l[i] != std::max(0, hi - start))
                throw std::runtime_error("wrong FP16 split maximum or length");
            for (int d : {0, 31, 32, 64, 127}) {
                float sum = 0;
                for (int t = start; t < hi; ++t) {
                    const int r = t >= base ? rows + t - base : t % cap;
                    if (!d && t >= base)
                        sum += t == base + 2 ? 65504.f : t == base + 3 ? -65504.f : t == base + 4 ? 0x1p-14f : 0.f;
                    else sum += (values[r * 1024 + (h / 3 % 8) * 128 + d] - 0x3800) / 1024.f;
                }
                if (lo < hi && out[i * 128 + d] != sum) throw std::runtime_error("wrong FP16 split rows");
            }
        }
    }
    printf("PASS FP16 split maxima, counts and values across staging and wrap boundaries\n");
    // The engine normally dispatches packed attention elsewhere. Direct
    // launches must still read Q8 and Q4 bytes even on a pairable split.
    fill(c.rel_bias, 0, 2 * 384 * 4);
    std::fill(q.begin(), q.end(), 0.f);
    for (int h = 0; h < 48; ++h) q[h * 128] = 127.f;
    set(c.q_ready, q, true);
    for (int mode : {KV_Q8, KV_Q4}) {
        int base = 64, win = 0, cap = rows;
        const bool q8 = mode == KV_Q8;
        // Unit keys and values. Q4 code 160 represents a unit scale.
        fill(k, q8 ? 1 : 0x99, base * 2048);
        fill(v, q8 ? 1 : 0x99, base * 2048);
        auto sc = c.k_stage_sc;
        cu.check(cu.cuMemsetD32Async(sc, q8 ? 0x3f800000u : 0xa0a0a0a0u, base * 8, stream), "unit scales");
        // Two staged rows use a scale of two (Q4 code 176), keys of four and values of six.
        fill(c.k_stage, q8 ? 2 : 0xaa, 2 * 1024);
        fill(c.v_stage, q8 ? 3 : 0xbb, 2 * 1024);
        auto ss = c.v_stage_sc;
        cu.check(cu.cuMemsetD32Async(ss, q8 ? 0x40000000u : 0xb0b0b0b0u, 16, stream), "staged scales");
        void* args[] = { &c.q_ready, &k, &v, &sc, &sc, &c.k_stage, &c.v_stage, &ss, &ss,
                         &c.rel_bias, &proj, &c.part_out, &c.part_m, &c.part_l, &base, &win, &cap, &mode };
        fill(c.part_m, 0xff, 2 * 384 * 4);
        fill(c.part_out, 0xff, 2 * 384 * 128 * 4);
        e.launch_b(6, e.fn_gqa_chunk1, 8, 16, 2, 128, 1, 1, args);
        cu.check(cu.cuMemcpyDtoHAsync_v2(out.data(), c.part_out, 2 * 384 * 128 * 4, stream), "direct split");
        cu.check(cu.cuMemcpyDtoHAsync_v2(m.data(), c.part_m, 2 * 384 * 4, stream), "direct maximum");
        e.gpu.wait(stream, "packed splits");
        for (int i = 0; i < 48; ++i) {
            const int r = i * 16;
            if (out[r * 128] != 64.f || m[r] != 127.f * 0.08838834764831845f ||
                out[(r + 1) * 128] != 6.f * (1 + i / 24) || m[r + 1] != 508.f * 0.08838834764831845f)
                throw std::runtime_error("wrong packed split values");
        }
    }
    puts("PASS direct Q8 and Q4 chunk launches");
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
    // The preceding state 0xae32 ends in -codeword[104][2] = 84. In the
    // last case both quartet dots fit in int16, but their sum (33788)
    // does not. The eight-product guard alone must separate the two.
    int8_t prev[4];
    cu.check(cu.cuMemcpyDtoH_v2(prev, e.W.exp_lut_i8 + 104 * 4, sizeof(prev)), "preceding codeword");
    struct Case { int8_t x[4]; bool split; int8_t prior = 0; };
    constexpr Case cases[] = {
        {{127, 54, 127, 65}, false}, {{122, 92, 124, 26}, true},
        {{127, 112, 127, 112}, true}, {{-127, -127, -127, -127}, true},
        {{-126, 1, -127, -65}, false}, {{80, 80, 80, 80}, false, 127},
    };
    constexpr int T = 32, H = Neutrino2Engine::HIDDEN;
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
    auto exercise = [&](int n, bool paired = false, int target = 0) {
        const int list = n <= e.MOE_MID ? 1 : 2;
        const int counts[] = { 0, list == 1, paired ? 2 : list == 2 };
        const int segments[2][4] = { { 0, n, 0, paired ? 1 : 0 }, { 0, n, n, 2 } };
        put(c.n_segs, counts);
        put(c.seg_info + list * 128 * sizeof(segments[0]), segments);
        const int last = entries[(target + 1) * n - 1];
        std::vector<int> x(T * e.DN_ROT);
        int* sub = x.data() + (last * 2 + 1) * 37 * 4;
        for (const auto& [v, split, prior] : cases) {
            const int expected = -w[2] * v[0] - w[3] * v[1] + w[0] * v[2] - w[1] * v[3] - prev[2] * prior;
            if (prior && std::abs(expected) <= 32767) throw std::runtime_error("paired split fixture no longer overflows");
            reinterpret_cast<int8_t*>(sub + 142)[3] = prior;
            memcpy(sub + 143, v, 4); // k = 8, q = 15
            sub[144] = 0x3f800000;  // scale 1
            sub[145] = 128 * (v[0] + v[1] + v[2] + v[3] + prior);
            put(c.moe_dn_rot, x);
            e.experts(layer, T, true);
            float row[H];
            cu.check(cu.cuMemcpyDtoHAsync_v2(row, c.moe_dn + last * sizeof(row), sizeof(row), e.gpu.stream), "split output");
            const int nt = list == 1 ? e.MOE_MID : e.MOE_NT;
            const int offset = ((2 * target + 1) * n2_launch::MoEPack + n2_launch::MoEFlags) * nt + 8;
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
    };
    for (int n = 3; n <= 16; ++n) exercise(n);
    // Force both the four- and eight-product guards in each half while
    // the partner is all zero. Random inputs can mask the second guard.
    exercise(16, true, 0);
    exercise(16, true, 1);
    printf("PASS packed expert split on partial, full and paired segments\n");
}

// Check the actual GPU reservations. A missing pair can give the right
// answer while decoding every weight twice. Clear tags for the reference.
static void unpair_experts(Neutrino2Engine& e, const std::vector<uint32_t>& ids) {
    auto& cu = e.gpu.cu;
    auto& c = e.C;
    e.gpu.wait(e.gpu.stream, "expert grouping");
    int n;
    cu.check(cu.cuMemcpyDtoH_v2(&n, c.n_segs + 2 * sizeof(int), sizeof(n)), "large count");
    if (n < 1 || n > e.large_segments((int)ids.size() / 8)) throw std::runtime_error("wrong large count");
    using Segment = std::array<int, 4>;
    const auto start = c.seg_info + 256 * sizeof(Segment);
    std::vector<Segment> seg(n), expected;
    std::vector<int> entries(ids.size());
    cu.check(cu.cuMemcpyDtoH_v2(seg.data(), start, n * sizeof(Segment)), "large segments");
    cu.check(cu.cuMemcpyDtoH_v2(entries.data(), c.seg_entries, entries.size() * sizeof(int)), "assignments");
    std::vector<bool> seen(ids.size());
    int count[128] = {};
    for (auto id : ids) ++count[id];
    int off = 0;
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < count[i]; ++j) {
            const int x = entries[off + j];
            if ((size_t)x >= ids.size() || ids[x] != (unsigned)i || seen[x])
                throw std::runtime_error("misrouted expert assignment");
            seen[x] = true;
        }
        for (int j = 0; j + 8 < count[i]; j += 16) {
            const int tag = j < count[i] / 32 * 32 ? 1 + j / 16 % 2 : 0;
            expected.push_back({i, std::min(16, count[i] - j), off + j, tag});
        }
        off += count[i];
    }
    for (int j = 0; j < n; ++j) if (seg[j][3] == 1 &&
        (j + 1 == n || seg[j + 1] != Segment{seg[j][0], 16, seg[j][2] + 16, 2}))
        throw std::runtime_error("missing adjacent expert partner");
    std::sort(seg.begin(), seg.end());
    std::sort(expected.begin(), expected.end());
    if (seg != expected) throw std::runtime_error("wrong expert segments or pair tags");
    for (auto& s : seg) s[3] = 0;
    cu.check(cu.cuMemcpyHtoD_v2(start, seg.data(), n * sizeof(Segment)), "unpair segments");
}

// The paired-expert fixture uses the chunk buffers before loading the drafter.
static constexpr int PAIRED_TOKENS = 73;
static void reserve_test_scratch(Neutrino2Engine& e) {
    if constexpr (POLARIS) e.min_chunk = PAIRED_TOKENS;
    e.extra_reserve = e.draft_reserve(e.prefill_chunk);
}

// Rotate slots so down must follow the entry, not just the token.
// Blackwell compares short and full projections. Polaris reuses the same
// descriptors for successively shorter runs to catch stale partner tags.
static void check_grouped_experts(Neutrino2Engine& e, int T) {
    const int entries = T * 8;
    auto& c = e.C;
    if (c.cap < T || e.segment_width(T) != (POLARIS ? 16 : 4)) throw std::runtime_error("expert layout");
    auto& cu = e.gpu.cu;
    auto stream = e.gpu.stream;
    const int counts[] = {31, 32, 33, 47, 48, 49, 64, 65};
    std::vector<uint32_t> ids(entries);
    for (int t = 0; t < T; ++t) for (int j = 0; j < 8; ++j) {
        const bool chosen = POLARIS ? T == PAIRED_TOKENS || t < counts[j] : t <= j;
        ids[t * 8 + ((j + t) & 7)] = chosen ? j : POLARIS ? 8 + j : 8 + t * 8 + j;
    }
    cu.check(cu.cuMemcpyHtoDAsync_v2(c.top8_ids, ids.data(), ids.size() * sizeof(int), stream), "expert IDs");

    const int saved = e.small_t;
    std::mt19937 rng(49);
    for (bool down : {false, true}) {
        std::vector<int> x((down ? entries * 2 : T * 4) * 37 * 4);
        for (size_t i = 0; i < x.size(); i += 37 * 4) {
            auto* bytes = reinterpret_cast<signed char*>(&x[i]);
            int sum = 0;
            for (int j = 0; j < 576; ++j) {
                bytes[j] = (int)(rng() % 255) - 127;
                // Alternate low-norm chunks with full-range inputs. This exercises
                // the eight-product path even when the GPU reorders expert entries.
                if (POLARIS && (j / 64) % 2) bytes[j] /= 4;
                sum += bytes[j];
            }
            x[i + 144] = 0x3c000000 + (rng() & 0x007fffff);
            x[i + 145] = 128 * sum;
        }
        cu.check(cu.cuMemcpyHtoDAsync_v2(down ? c.moe_dn_rot : c.ffn_rot, x.data(), x.size() * 4, stream), "short expert input");
        auto run = [&](bool reference) {
            e.small_t = (reference && !POLARIS) ? 0 : saved;
            int n = T, width = e.segment_width(T);
            void* args[] = { &c.top8_ids, &n, &width, &c.n_segs, &c.seg_info, &c.seg_entries };
            e.launch_b(8, e.fn_moe_group, 1, 1, 1, 256, 1, 1, args);
            if (POLARIS && reference) unpair_experts(e, ids);
            std::vector<uint32_t> words(entries * e.HIDDEN);
            const auto dst = down ? c.moe_dn : c.moe_gu;
            cu.check(cu.cuMemsetD8Async(dst, reference ? 0xff : 0xfe, words.size() * 4, stream), "short expert sentinel");
            e.experts(e.W.layers[0], T, down);
            cu.check(cu.cuMemcpyDtoHAsync_v2(words.data(), dst, words.size() * 4, stream), "short expert output");
            e.gpu.wait(stream, "short experts");
            return words;
        };
        const auto reference = run(true);
        if (run(false) != reference) throw std::runtime_error(down ? "expert down mismatch" : "expert gate/up mismatch");
    }
    if constexpr (POLARIS) printf("PASS paired expert projections at %d tokens\n", T);
    else puts("PASS short expert counts 1..8 match full projections");
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            using Engine = Neutrino2Engine;
            using Args = CacheTestArgs;
            auto parse = [](Args::Test test, std::initializer_list<const char*> words) {
                return Args(test, (int)words.size(), words.begin());
            };
            const auto prefix = parse(Args::Prefix, {"test", "w", "q8", "0", "d", "--int8-passes",
                                                     Engine::INT8_PROJECTIONS ? "48" : "0", "--gpu-checkpoints"});
            const auto verify = parse(Args::Verify, {"test", "w", "d", "q4", "1024", "--require-graphs", "--int8-passes", "0"});
            if (!prefix.gpu_checkpoints || prefix.passes != (Engine::INT8_PROJECTIONS ? 48 : 0) || prefix.drafter != "d" ||
                !verify.require_graphs || verify.kv != KV_Q4 || verify.rows != 1024)
                throw std::runtime_error("wrong test configuration");
            auto reject = [&](Args::Test test, std::initializer_list<const char*> words) {
                try { parse(test, words); } catch (const std::runtime_error&) { return; }
                throw std::runtime_error("accepted malformed test arguments");
            };
            reject(Args::Verify, {"test", "w", "d", "q8", "1024junk"});
            reject(Args::Verify, {"test", "w", "--int8-passes", "0"});
            reject(Args::Prefix, {"test", "w", "q8", "--int8-passes"});
            reject(Args::Prefix, {"test", "w", "q8", "0", "d", "extra"});
            reject(Args::Prefix, {"test", "w", "--int8-passes", "0", "--int8-passes", "1"});
            printf("PASS cache test arguments\n");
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
                {
                    Engine s;
                    s.max_seq = 2048;
                    s.kv_mode = KV_Q8;
                    s.kv_vram_rows = 0;
                    reserve_test_scratch(s);
                    s.gpu.vram_cap_bytes = model + Engine::estimate_kv_and_scratch_bytes(s.max_seq, KV_Q8)
                        + Engine::chunk_scratch_bytes(64) + s.extra_reserve;
                    s.fit_session(model, true);
                    if (s.prefill_chunk != PAIRED_TOKENS) throw std::runtime_error("wrong paired expert scratch floor");
                }
                for (bool draft : {false, true}) for (int width : {512, 768, 1024}) {
                    Engine s;
                    s.max_seq = 131072;
                    s.kv_mode = KV_Q8;
                    s.kv_vram_rows = -1;
                    s.prefill_chunk = 1024;
                    if (draft) s.extra_reserve = Engine::draft_reserve(1024);
                    const uint64_t cap = model + Engine::estimate_kv_and_scratch_bytes(s.max_seq, KV_Q8)
                        + Engine::chunk_scratch_bytes(width) + s.extra_reserve;
                    s.gpu.vram_cap_bytes = cap;
                    s.fit_session(model, true);
                    if (s.prefill_chunk != width || s.kv_vram_rows || model + s.session_budget() != cap)
                        throw std::runtime_error("prompt width displaced resident K/V");
                    if (width == 512) {
                        s.kv_vram_rows = -1;
                        s.prefill_chunk = 1024;
                        --s.gpu.vram_cap_bytes;
                        s.fit_session(model, true);
                        if (!s.kv_vram_rows || s.prefill_chunk != 512 || model + s.session_budget() >= cap)
                            throw std::runtime_error("unexpected K/V spill boundary");
                    }
                }
                printf("PASS prompt width and resident K/V budget\n");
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
        const CacheTestArgs args(CacheTestArgs::Verify, argc, argv);
        const bool strict = args.require_graphs;
        const KvMode kv = args.kv;
        constexpr int ctx = 2048;
        if (args.rows >= ctx) throw std::runtime_error("VRAM_ROWS must leave room for a RAM tail in the 2048-token test");
        Neutrino2Engine e;
        e.kv_vram_rows = args.rows;
        e.int8_passes = args.passes;
        reserve_test_scratch(e);
        e.init(args.weights, ctx, kv);
        if (args.rows > 0 && (!e.tail.on() || e.tail.vram_rows != args.rows))
            throw std::runtime_error("requested K/V spill boundary unavailable");
        if (e.int8_count()) printf("[int8] attention projections in the last %d of %d passes\n", e.int8_count(), e.NUM_PASSES);
        if constexpr (POLARIS) check_moe_split(e);
        if constexpr (POLARIS) check_attention_splits(e);
        if constexpr (POLARIS) for (int t : {PAIRED_TOKENS, 65, 31}) check_grouped_experts(e, t);
        if constexpr (BLACKWELL) check_grouped_experts(e, 8);
        e.load_drafter(args.drafter);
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
        std::vector<uint32_t> tokens(ctx + e.SMALL_T);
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
        auto committed_state = [&](int begin, int n, int stride = 0) {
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
            // The logits use staged K/V. Check the accepted rows after the
            // copy to RAM too, even when there is no room for one more token.
            append_host_kv(e, begin, e.pos, state);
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
                        auto state = committed_state(pos, 1, stride);
                        if (path == Chunk) saved.push_back(std::move(state));
                        else if (state != saved[index++])
                            throw std::runtime_error("wrong single-token state at " + std::to_string(pos));
                    }
                }
            }
            printf("single-token taps, draft inputs and K/V identical at 0..3, 992..995, 1022..1025 and 1090..1093 (%u replays)\n", single_replays);
        }

        using Batch = std::pair<int, int>;  // width, accepted
        bool checked_spill = false;
        auto check_batches = [&](int prefix, const std::vector<Batch>& batches, int followup = 4) {
            int rows = followup;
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
                committed.push_back(committed_state(begin, n));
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
                    if (committed_state(e.pos - accept, n) != committed[batch++])
                        throw std::runtime_error("wrong committed state at " + std::to_string(e.pos - accept));
                    if (n > 1 && e.pos > e.tail.vram_rows) checked_spill = true;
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
        // A singleton can store its row before the speculative commit. Force
        // a multi-token commit to RAM even at the final context position.
        if (e.tail.on() && !checked_spill)
            check_batches(e.tail.vram_rows - 1, {{2, 2}}, std::min(4, ctx - e.tail.vram_rows - 1));
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
}
