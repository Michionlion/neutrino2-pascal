// Exercise the reducer with NaN and large finite data left in skipped Q8 partials.
// Verify all m/l pairs on each distinct real launch shape and full logits at each chunk boundary.
// Usage: test_masked_values WEIGHTS IDS
// Supply at least 1,157 valid IDs. Only synthetic inputs should be used.
#include "probe.h"
using namespace pp;
using Word=uint32_t;
struct Probe {
    Engine& e;
    CudaDriver& cu;
    decltype(CudaDriver::cuLaunchKernel) original;
    Word value;
    int calls[2]{},masked[2]{},checked[2]{},valid[2]{};
    std::set<std::array<int,4>> seen;
    Probe(Engine& eng,Word v):e(eng),cu(e.gpu.cu),original(cu.cuLaunchKernel),value(v) {}
    CUresult check(F f,unsigned x,unsigned y,unsigned z,unsigned u,unsigned v,unsigned w,
                   unsigned sm,S st,void** a,void** extra) {
        auto invoke=[&]{return original(f,x,y,z,u,v,w,sm,st,a,extra);};
        if (f!=e.fn_gqa_batch1 && f!=e.fn_gqa_batch1_window)return invoke();
        auto val=[&](int i){return *static_cast<const int*>(a[i]);};
        int pb=val(14),window=val(15),first=val(18),end=val(19),win=window>0;
        int begin=std::max(pb,first),rows=end-begin;
        require((win?window==1024:true) && x==8 && y==16 && z==unsigned((end-first+15)/16),"launch");
        require(rows>0 && rows<=e.attn_batch && (first&15)==0,"alignment");
        size_t count=size_t(rows)*24*16;
        auto addr=[&](int i,size_t words){
            return *static_cast<const P*>(a[i])+4*size_t(begin-pb)*24*16*words;
        };
        auto out=addr(11,128),m=addr(12,1),l=addr(13,1);
        cu.check(cu.cuMemsetD32Async(out,value,count*128,st),"poison");
        for(auto p:{m,l})cu.check(cu.cuMemsetD32Async(p,0x7fc01234,count,st),"poison stats");
        auto rc=invoke();
        ++calls[win];
        if (rc || !seen.insert({pb,window,first,end}).second) return rc;
        e.gpu.wait(st,"partial values");
        vector<float> ma(count),le(count);
        vector<Word> data(count*128);
        cu.check(cu.cuMemcpyDtoH_v2(ma.data(),m,count*4),"max");
        cu.check(cu.cuMemcpyDtoH_v2(le.data(),l,count*4),"denominator");
        cu.check(cu.cuMemcpyDtoH_v2(data.data(),out,count*128*4),"partials");
        for (int p=begin;p<end;++p) {
            int p0=p&~15,span=win?64:std::max(64,(p0>>4)+1);
            for (int h=0;h<24;++h) for(int sp=0;sp<16;++sp) {
                int beg=(win?std::max(0,p0+1-window):0)+sp*span;
                bool empty=beg>=std::min(end,p0+16);
                size_t k=((p-begin)*24+h)*16+sp;
                require(std::isfinite(ma[k]) && std::isfinite(le[k]) && le[k]>=0.f,"missing metadata");
                if(empty) {
                    require(ma[k]==-1.e30f && le[k]==0.f,"empty metadata");
                    ++masked[win];
                }
                for(size_t t=k*128;t<(k+1)*128;++t) {
                    if (empty)require(data[t]==value,"skipped partial was written");
                    else require(std::isfinite(std::bit_cast<float>(data[t])),"nonfinite partial");
                }
                ++checked[win];
                if(le[k]>0.f)++valid[win];
            }
        }
        return rc;
    }
};
static Probe* active_probe;
static CUresult intercept(F f,unsigned x,unsigned y,unsigned z,unsigned u,unsigned v,unsigned w,
                          unsigned sm,S s,void** a,void** extra) {
    return active_probe->check(f,x,y,z,u,v,w,sm,s,a,extra);
}
int main(int argc,char** argv) try {
    require(argc==3,"test_masked_values WEIGHTS IDS");
    const auto ids=read_ids(argv[2]);
    require(ids.size()>=1157,"need at least 1157 token IDs");
    Engine e;e.prefill_chunk=e.max_chunk=1024;e.use_cuda_graphs=false;
    e.init(argv[1],16384,KV_Q8,0,0,true);
    require(e.gpu.info.cc_major==6 && e.gpu.info.cc_minor==1 && e.fn_gqa_reduce_h8q3_256 && !e.tail.on()&&!e.W.offloaded_moe_layers && e.chunk_cap==1024,"layout");
    vector<float> buf(Engine::VOCAB);
    vector<vector<float>> reference;
    for (Word sentinel:{0x7fc00e71u,0x5ebbcc26u}) {
        e.reset_cache();
        Probe probe(e,sentinel);
        active_probe=&probe;e.gpu.cu.cuLaunchKernel=intercept;
        int pos=0,idx=0;
        for(int n:{13,117,127,752,17,131}) {
            auto id=e.forward_chunk(ids.data()+pos,n,true);
            pos+=n;
            require(e.pos==pos && e.read_logits(buf.data())==id,"head");
            require(std::all_of(buf.begin(),buf.end(),[](float f){return std::isfinite(f);}),"nonfinite logits");
            if (sentinel==0x7fc00e71u) reference.push_back(buf);
            else require(!memcmp(buf.data(),reference.at(idx).data(),buf.size()*sizeof(float)),"poison affected result");
            ++idx;
            printf("probe %08x pos %d id %u\n",sentinel,pos,id);
        }
        e.gpu.cu.cuLaunchKernel=probe.original;
        for(int i:{0,1}) {
            require(probe.masked[i]>0 && probe.valid[i]>0,"missing paths");
            printf("win %d launches %d inspected %d masked %d valid %d\n",i,probe.calls[i],probe.checked[i],probe.masked[i],probe.valid[i]);
        }
    }
    puts("PASS both poisons and all logits");
    return 0;
} catch(const std::exception& ex) {
    fprintf(stderr,"FAIL %s\n",ex.what());return 1;
}
