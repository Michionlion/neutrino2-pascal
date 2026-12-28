#pragma once
#include "n2_engine.h"

#ifdef N2_BLACKWELL
// One serialized scratch arena per server, no extra KV cache or copy of the
// weights. A graph for width T works for any ordering of T different slots.
class DecodeBatch : private Neutrino2Engine {
    using Engine = Neutrino2Engine;
    using Row = n2_launch::DecodeRow;
    Row* host = nullptr;
    bool failed = false;

    void prepare(Row& r, Engine& s) {
        for (int p = 0; p < NUM_PASSES; ++p) {
            const auto& kv = s.passes[p];
            r.pass[p] = {kv.k_cache, kv.v_cache, kv.k_sc, kv.v_sc,
                         kv.k_sconv, kv.v_sconv, kv.o_sconv, kv.mlp_sconv};
        }
        r.pos = s.d_pos;
        r.logits = s.head_out.logits;
        r.value = s.head_out.val;
        r.id = s.head_out.id;
    }

public:
    static constexpr uint64_t Budget = 16ULL << 20;
    static constexpr int Width = SMALL_T;
    uint64_t bytes() const { return gpu.vram_allocated; }
    uint64_t pinned() const { return gpu.host_pinned_allocated; }
    size_t launches(int n) const { return graph_spec[n].launches; }

    void attach(const Engine& owner) {
        if (owner.W.offloaded_moe_layers || owner.kv_vram_rows || owner.draft_on || owner.max_seq < Width ||
            attn_tokens(Width) != Width) throw std::logic_error("incompatible decoder for batch");
        gpu.attach(owner.gpu, Budget, true);   // prefer ready tokens while another slot reads a prompt
        W = owner.W;
        max_seq = owner.max_seq;
        kv_mode = owner.kv_mode;
        use_cuda_graphs = owner.use_cuda_graphs;
        chunk_cap = max_chunk = prefill_chunk = embed_slots = Width;
        bind_session_kernels();
        fn_rows_prepare = gpu.get_fn("n2_rows_prepare");
        fn_rows_attention = gpu.get_fn("n2_rows_attention");
        fn_rows_residual = gpu.get_fn("n2_rows_residual");
        fn_rows_finish = gpu.get_fn("n2_rows_finish");
        for (int p = 0; p < NUM_PASSES; ++p) {
            passes[p].is_sliding = owner.passes[p].is_sliding;
            passes[p].cap = owner.passes[p].cap;
            passes[p].mode = owner.passes[p].mode;
        }
        C.layout(gpu.alloc(chunk_scratch_bytes(Width), "batch scratch"), Width, Width);
        head_out = alloc_head_out(Width);
        d_rows = gpu.alloc(Width * sizeof(Row), "decode rows");
        d_sync_cnt = gpu.alloc(256 * sizeof(uint32_t), "batch counters");
        auto& cu = gpu.cu;
        cu.check(cu.cuMemsetD8Async(d_sync_cnt, 0, 256 * sizeof(uint32_t), gpu.stream), "zero batch counters");
        void* ptr = nullptr;
        gpu.alloc_mapped_host(Width * sizeof(Row), &ptr, "host decode rows");
        host = static_cast<Row*>(ptr);
        d_embed_ring = gpu.alloc_mapped_host(Width * HIDDEN * sizeof(float) + 64, &ptr, "batch io");
        h_embed_ring = static_cast<float*>(ptr);
        h_argmax_id = reinterpret_cast<uint32_t*>(h_embed_ring + Width * HIDDEN);
        cu.check(cu.cuEventCreate(&embed_read, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING), "batch embed event");
        gpu.sealed = true;
    }

    // The caller holds exclusive use of each slot through the entire call.
    // Join the participants only, leaving other prefills and samplers alone.
    void step(Engine* const* slots, const uint32_t* tokens, uint32_t* ids, int n) {
        if (!host || failed || n < 2 || n > Width) throw std::logic_error("invalid batch decode");
        for (int i = 0; i < n; ++i) {
            if (!slots[i] || std::find(slots, slots + i, slots[i]) != slots + i)
                throw std::logic_error("missing or duplicate batch slot");
            Engine& s = *slots[i];
            if (s.gpu.ctx != gpu.ctx || s.gpu.mod != gpu.mod || s.W.embeddings != W.embeddings ||
                s.max_seq != max_seq || s.kv_mode != kv_mode || s.tail.on() || s.draft_on || s.spec_pick ||
                s.pos < 0 || s.pos >= max_seq || s.kv_tokens.size() != size_t(s.pos) || tokens[i] >= VOCAB)
                throw std::logic_error("invalid batch participant");
            if (s.kv_tokens.capacity() <= size_t(s.pos)) s.kv_tokens.reserve(std::min(max_seq, s.pos + 256));
            prepare(host[i], s);
        }
        auto& cu = gpu.cu;
        for (int i = 0; i < n; ++i) gpu.wait(slots[i]->gpu.stream, "batch input");
        try {
            cu.check(cu.cuMemcpyHtoDAsync_v2(d_rows, host, n * sizeof(Row), gpu.stream), "upload decode rows");
            forward_chunk(tokens, n, true);
            gpu.wait(gpu.stream, "batch output");
        } catch (...) {
            // Writes to private histories may already have started. Drain before
            // any slot can be reused and never reuse the failed workspace.
            failed = true;
            cu.cuStreamSynchronize(gpu.stream);
            for (int i = 0; i < n; ++i) slots[i]->kv_tokens.clear();
            throw;
        }
        for (int i = 0; i < n; ++i) {
            Engine& s = *slots[i];
            s.last_start = s.pos++;
            s.kv_tokens.push_back(tokens[i]);
            ids[i] = h_argmax_id[i];
        }
    }
};
#endif
