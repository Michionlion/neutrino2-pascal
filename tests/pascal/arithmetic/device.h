#pragma once
#include "scalar.h"
#include "n2_engine.h"
#include <fstream>
#include <iterator>
namespace audit {
using namespace oracle;
using Ptr = CUdeviceptr;
using Engine = Neutrino2Engine;
struct Device {
    GpuContext& gpu;
    CudaDriver& cu;
    CUmodule mod;
    Ptr input, data, meta, out;
    static constexpr int max_words=512*6912;
    static constexpr size_t pad=32;
    static constexpr U sentinel=0x5a5a5a5a;
    decltype(CudaDriver::cuLaunchKernel) run;
    explicit Device(GpuContext& g,const char* probe):gpu(g),cu(g.cu),run(cu.cuLaunchKernel) {
        expect(g.info.cc_major==6 && g.info.cc_minor==1 && std::fegetround()==FE_TONEAREST,"require SM61 and nearest");
        std::ifstream file(probe,std::ios::binary);
        vector<unsigned char> bytes{std::istreambuf_iterator<char>(file),{}};
        expect(!bytes.empty(),"read sidecar");
        mod=g.open_module(bytes.data(),bytes.size(),nullptr,0);
        input=gpu.alloc((max_words+2*pad)*4,"quant capture");
        data=gpu.alloc((max_words+2*pad)*4,"quant check");
        meta=gpu.alloc(max_words/64*4,"inverse");
        out=gpu.alloc((1<<20)*4,"decode");
        printf("SM61 %s driver %d\n",gpu.info.name.c_str(),gpu.info.driver_version);
    }
    void wait() { gpu.wait(gpu.stream,"sync"); }
    template<class T> vector<T> get(Ptr p,size_t n) {
        vector<T> v(n);
        cu.check(cu.cuMemcpyDtoH_v2(v.data(),p,n*sizeof(T)),"read");
        return v;
    }
    template<class T> void put(Ptr p,const vector<T>& v) {
        cu.check(cu.cuMemcpyHtoD_v2(p,v.data(),v.size()*sizeof(T)),"write");
        cu.check(cu.cuCtxSynchronize(),"finish host upload before nonblocking launches");
    }
    template<class ...Args> void call(CUfunction fn,int grid,int block,Args... args) {
        void* a[]={&args...};
        cu.check(run(fn,grid,1,1,block,1,1,0,gpu.stream,a,nullptr),"probe");
    }
    CUfunction fn(const string& name) {return gpu.get_fn(name.c_str(),mod);}
    void check_tables() {
        for (int nf: {4,5}) {
            int n=1<<(nf*4);
            call(fn("observe_tables"),n/32,32,out,nf);
            wait();
            auto w=get<U>(out,n);
            for (int i=0;i<n;++i)
                for (int j=0;j<4;++j) {
                    int k=(i>>(4*j))&15;
                    if (nf==5) k+=((i>>(16+j))&1)*16;
                    if (signed_byte(w[i],j)!=weight(nf,k)) throw std::runtime_error("table signed byte");
                }
            printf("tables NF%d %d packets %d signed coefficients exact\n",nf,n,4*n);
        }
    }
    Inputs quantize(const vector<float>& x,QuantStats& acc,Ptr live=0) {
        expect(!x.empty() && x.size()<=max_words && x.size()%128==0,"input dimension");
        const auto bytes=x.size()*4;
        int n=x.size()/128;
        Ptr src=input+pad*4, dst=data+pad*4;
        for (auto p:{input,data}) cu.check(cu.cuMemsetD8Async(p,90,bytes+pad*8,gpu.stream),"guard");
        wait();
        put(src,x); put(dst,x);
        call(gpu.get_fn("n2_dense_quant"),(n+3)/4,128,src,n);
        call(fn("observe_quant"),(n+3)/4,128,dst,n,meta);
        wait();
        auto v=get<U>(input,x.size()+2*pad);
        auto observed=get<U>(data,v.size());
        if (observed!=v) {
            size_t i=std::mismatch(v.begin(),v.end(),observed.begin()).first-v.begin();
            std::fprintf(stderr,"different quantization n %d at %zu padded word %zu GPU %08x instrumented %08x\n",n,i-pad,i,v[i],observed[i]);
            throw std::runtime_error("sidecar differs from published quantizer");
        }
        for (size_t i=0;i<pad;++i) expect(v[i]==sentinel && v[v.size()-1-i]==sentinel,"quant guards");
        vector<U> packed(v.begin()+pad,v.end()-pad);
        if (live) expect(get<U>(live,x.size())==packed,"replay differs from live packed bytes");
        Inputs inputs;
        inputs.check(x,packed,get<float>(meta,n*2),acc);
        return inputs;
    }
};
} // namespace audit
