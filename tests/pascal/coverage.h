#pragma once

// Observe actual projections inside the normal V4 prefill call, apart from warm-up and decode.
struct PromptCoverage {
    bool active = false;
    int adapter[2][2]{};
    int single = 0, full = 0;
    void hit(Engine& e, F fn, unsigned y, void** a) {
        if (!active) return;
        if (fn == e.fn_gqa_reduce_h8q3) {
            require(y == 1 || y == 128, "unexpected legacy reducer shape");
            single += y == 1;
            full += y == 128;
        }
        const bool i8 = e.int8_count() == 48;
        const bool q = fn == (i8 ? e.fn_i8.q_batch : e.fn_attn_q_batch);
        const bool o = fn == (i8 ? e.fn_i8.o_batch : e.fn_oproj_batch);
        if (!q && !o) return;
        P matrix = *static_cast<P*>(a[q ? 7 : 3]);
        P u = *static_cast<P*>(a[q ? 8 : 4]);
        require(bool(matrix) == bool(u), "incomplete adapter");
        if (!matrix) return;
        const int rows = *static_cast<int*>(a[q ? 13 : 6]);
        require((rows == 1024 || rows == 129) && u == e.C.eora_u, "wrong adapter batch");
        bool found = false;
        for (const auto& layer : e.W.layers)
            if (layer.has_eora && layer.kv_is_nf5 &&
                matrix == (q ? layer.q_eora_A : layer.o_eora_A)) found = true;
        require(found, "expected active NF5 matrix");
        ++adapter[rows == 129][o];
    }
    void boundary(int n, int fast, int old) const {
        bool prefix = n == 1024;
        require(active && (prefix || n == 1153), "altered chunk boundary");
        require(adapter[!prefix][0] == 36 && adapter[!prefix][1] == 36, "NF5 coverage");
        require(fast == (prefix ? 376 : 423) && old == (prefix ? 8 : 57) &&
                single == (prefix ? 0 : 48) && full == (prefix ? 8 : 9), "group or tail count");
        printf("prefill position %d batch %d active Q %d O %d cumulative fast %d legacy_full %d tail %d\n",
               n, prefix ? 1024 : 129, adapter[!prefix][0], adapter[!prefix][1], fast, full, single);
    }
};
static PromptCoverage coverage;
