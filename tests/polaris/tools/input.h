#pragma once

static uint64_t hash64(const auto &v) {
    StateStore::Hash h;
    h.update(v.data(), v.size() * sizeof(v[0]));
    return h.finish();
}

static double free_mib(Neutrino2Engine &e) {
    size_t avail, total;
    e.gpu.cu.check(e.gpu.cu.cuMemGetInfo_v2(&avail, &total), "VRAM");
    return avail / 1048576.;
}

static void init_engine(Neutrino2Engine &e, int context, int chunk, size_t fixture) {
    KvMode kv = KV_Q8;
    expect(parse_kv_mode(getenv("PROBE_KV"), kv), "invalid KV precision");
    const int passes = e.parse_int8_passes(getenv("PROBE_INT8"));
    e.int8_passes = passes;
    e.prefill_chunk = chunk;
    e.kv_vram_rows = 0;
    e.init(getenv("W"), context, kv, 0, 0, false, 1);
    e.warm_up(true);
    expect(e.chunk_cap == chunk && e.max_seq == context && !e.tail.on() && !e.wide.cap &&
               !e.W.offloaded_moe_layers && !e.draft_on && e.int8_count() == passes && e.kv_mode == kv,
           "offload, drafter, chunk, context or precision changed");
    printf("MEM ctx=%d chunk=%d allocated=%.3f free=%.3f kv=%s draft=0 int8=%d slots=1 spill=0 fixture=%zu\n",
           context, chunk, e.gpu.vram_allocated / 1048576., free_mib(e), kv_mode_name(kv), passes, fixture);
    e.kv_tokens.reserve(context);
}

// The first six copies reproduce the original benchmark. Longer contexts
// use the same prefix and additional copies of the public fixture.
static Ids benchmark_ids(const char *path, int context) {
    std::ifstream fin(path, std::ios::binary);
    expect(bool(fin), "missing public text");
    std::string text((std::istreambuf_iterator<char>(fin)), {});
    const int copies = context <= 32768 ? 6 : 18;
    Neutrino2Tokenizer tokenizer;
    tokenizer.load(getenv("T"), true);
    std::string fixture;
    for (int i = 0; i < copies; ++i)
        fixture += text + "\n";
    Ids ids{200001, 200004};
    const auto tokens = tokenizer.encode(chat::literal(std::move(fixture)));
    ids.insert(ids.end(), tokens.begin(), tokens.end());
    expect(ids.size() >= size_t(context), "short fixture");
    expect(hash64(Ids(ids.begin(), ids.begin() + 128)) == UINT64_C(0xae3419dc1fb5359b), "128 prompt mismatch");
    expect(hash64(Ids(ids.begin(), ids.begin() + 2049)) == UINT64_C(0x5faf5719f5af1297),
           "2049 prompt mismatch");
    return ids;
}
