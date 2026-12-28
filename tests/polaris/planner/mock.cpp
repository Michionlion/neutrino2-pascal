// Exercise the actual reader with a counting host driver. No runtime or model needed.
#define main original_main
#include "test_chunk_rows.cpp"
#undef main
#include <cassert>
#include <algorithm>
#include <array>

static size_t copied;
static int calls;
static size_t embedding_bytes;
static void instrument(TestEngine& e) {
    e.gpu.cu.cuLaunchKernel = [](CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 unsigned, unsigned, CUstream, void**, void**) { return OK; };
    e.gpu.cu.cuMemcpyHtoDAsync_v2 = [](CUdeviceptr, const void* src, size_t n, CUstream) {
        const auto offset = (uintptr_t)src - (uintptr_t)eng->tail.host;
        if (offset >= eng->tail.host_bytes()) {
            embedding_bytes += n;
            assert(n == Engine::HIDDEN*sizeof(float));
            return OK;
        }
        assert(offset + n <= eng->tail.host_bytes());
        ++calls;
        copied += n;
        return OK;
    };
    e.gpu.cu.cuMemcpyDtoHAsync_v2 = [](void* dst, CUdeviceptr, size_t n, CUstream) {
        if (n <= 64) memset(dst, 0, n);
        return OK;
    };
}
static int prompt_cases, restarts;
static void test_transfers(TestEngine& e, int passes) {
    for (int at : {1015,1016,1019,1023,1024,1025,2000}) {
        for (int n : {9,10,11,12,13,14,15,16,17,33,65,97,129,161,193,225,257,321,449}) {
            std::vector<uint32_t> prompt(at+n,1000);
            size_t first = e.prefill_size(at, n, 512);
            if (n < 17) {
                const int expected = passes == 0 && (n > 10 || at > 1024) ? n : 8;
                assert(int(first) == expected);
            } else assert(int(first) == n);
            size_t bytes[2];
            int uploads[2];
            for (int single : {0,1}) {
                e.seek(at);
                embedding_bytes = 0;
                calls = 0;
                copied = 0;
                if (single) e.forward_chunk(prompt.data()+at,n,true,nullptr,at+n);
                else e.prefill(prompt,nullptr,true);
                assert(e.pos == at+n && e.kv_tokens == prompt);
                if (embedding_bytes)
                    assert(single==0 && first+1==size_t(n) && embedding_bytes==Engine::HIDDEN*sizeof(float));
                bytes[single] = copied;
                uploads[single] = calls;
            }
            const auto extra_rows = first == size_t(n) ? 0 : std::max(0, at+int(first)-1024);
            const size_t excess = 16ULL*extra_rows*(e.tail.row+e.tail.sc);
            if (bytes[0] != bytes[1]+excess)
                printf("mismatch %s %d %d %d %zu %zu %zu\n",kv_mode_name(e.kv_mode),passes,at,n,bytes[0],bytes[1],excess);
            assert(bytes[0] == bytes[1]+excess);
            if (extra_rows == 0) assert(uploads[0] == uploads[1]);
            if ((at==1016 || at==2000) && (n==9 || n==11 || n==65) && (passes==0 || passes==48))
                printf("%s passes=%d position=%d n=%d first=%zu KV_HtoD=%zu direct=%zu extra=%zu\n",
                       kv_mode_name(e.kv_mode), passes,at,n,first,bytes[0],bytes[1],excess);
            ++prompt_cases;
        }
    }
}
static void resume_after_cancel(TestEngine& e) {
    for (bool with_draft : {false,true}) {
        if (with_draft) {
            e.draft.start(e.gpu,e.chunk_cap,e.C.shared);
            for (auto& w : e.draft.W) w.kc.tiles=w.vc.tiles=32;
            e.draft_on=true;
        }
        const auto previous = e.C;
        for (int at : {0, 7, 871, 1016, 1024, 1025, 2000}) for (int n : {9,10,11,16,33,65,129,225,499}) {
            e.seek(at);
            std::vector<uint32_t> prompt(at+n+1,1000);
            ReadHooks hooks;
            hooks.marks={size_t(at+n)};
            const size_t checkpoint=at+e.prefill_size(at,n,512);
            size_t reused=0, done=0;
            int hits=0;
            hooks.at_mark=[&](size_t v){assert(v==prompt.size()-1); ++hits;};
            hooks.keep_going=[&]{return e.kv_tokens.size()<checkpoint;};
            hooks.progress=[&](size_t pos, double){done=pos;};
            auto r=e.prefill(prompt,nullptr,true,&reused,hooks);
            assert(r==Engine::CANCELLED && reused==size_t(at) && done==checkpoint && e.pos==int(checkpoint));
            assert(e.C.cap==previous.cap && e.C.shared==previous.shared && e.C.k_stage==previous.k_stage);
            hooks.keep_going={};
            r=e.prefill(prompt,nullptr,true,&reused,hooks);
            assert(hits==1 && reused==checkpoint && e.kv_tokens==prompt && size_t(e.pos)==prompt.size() && done==prompt.size());
            assert(e.C.cap==previous.cap && e.C.shared==previous.shared && e.C.k_stage==previous.k_stage);
            ++restarts;
        }
    }
}
int main() {
    static_assert(POLARIS);
    uint64_t plans=0;
    for (int passes : {0,1,24,47,48}) for (int cap=1;cap<=1024;cap++) {
        for (int at=1007;at<=1040;++at) {
            for (int rem : {1,8,9,10,11,15,16,17,33,65,97,129,161,193,225,257,321,513,993,1024,cap,cap+1}) {
                for (int resident : {1,1024,at-1,at,at+rem-1,at+rem,at+rem+1,131072}) {
                    int x=Engine::next_chunk(at,rem,cap,passes!=0,resident);
                    assert(x>=1 && x<=rem && x<=cap);
                    if (rem>cap) assert(cap<=16 ? x==cap : (at+x)%16==0 && x>cap-16);
                    else if (rem>=9 && rem<=16)
                        assert(x==(!passes && (rem>10 || at>resident) ? rem : 8));
                    else if (at+rem>resident) assert(x==rem);
                    else if ((rem>64 && rem%64==1) || (!passes && (rem==33 || rem==97))) assert(x+1==rem);
                    else assert(x==rem);
                    ++plans;
                }
            }
        }
    }
    for (KvMode mode : {KV_Q8,KV_Q4,KV_Q8Q4}) for (int count : {0,1,24,48}) {
        TestEngine e(mode,4096,512,1024,count);
        instrument(e);
        test_transfers(e,count);
        resume_after_cancel(e);
    }
    assert(!failed);
    printf("PASS %llu planner cases, %d transfer cases, %d cancellation and retry cases\n",
           static_cast<unsigned long long>(plans),prompt_cases,restarts);
}
