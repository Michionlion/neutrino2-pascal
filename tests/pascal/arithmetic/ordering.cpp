// Isolate the observer's upload order using integer tags, no model or disk state.
#include "device.h"
using namespace audit;

int main(int argc,char** argv) try {
    expect(argc==2 && getenv("N2_EXCLUSIVE_GPU"),"ordering SIDECAR.cubin in slot");
    setvbuf(stdout,nullptr,_IOLBF,0);
    GpuContext g;
    g.init(); g.load_module(g_n2_native,g_n2_native_len,nullptr,0);
    Device d(g,argv[1]);
    CUfunction oracle=d.fn("observe_quant"),stock=g.get_fn("n2_dense_quant");
    int failed[2]={},attempts[2]={};
    for (int n:{1,7,13,55,128,257,1024,4096,16385}) {
        vector<float> x(n*128);
        for (int i=0;i<n*128;++i) x[i]=i%128==0?127.f:float(int((i*71u+103)%255)-127);
        vector<U> result(n*128);
        for (int i=0;i<n*128;++i) {
            int g=i/128,j=i%128;
            if (j<32) {
                U& v=result[i];
                for (int c=0;c<4;++c) v|=U(uint8_t(int(x[128*g+4*j+c])))<<(8*c);
            } else result[i]=j==32?bits(1.f):bits(x[i]);
        }
        for (int k=0;k<10;++k) {
            bool sync=(k&1)!=0;
            Ptr a=d.input,b=d.data;
            d.cu.check(d.cu.cuMemsetD8Async(a,90,x.size()*4,g.stream),"fill");
            d.cu.check(d.cu.cuMemsetD8Async(b,90,x.size()*4,g.stream),"fill");
            d.wait();
            for (Ptr p:{a,b}) {
                d.cu.check(d.cu.cuMemcpyHtoD_v2(p,x.data(),x.size()*4),"upload");
                if (sync) d.cu.check(d.cu.cuCtxSynchronize(),"finish host upload before nonblocking launches");
            }
            d.call(stock,(n+3)/4,128,a,n);
            d.call(oracle,(n+3)/4,128,b,n,d.meta);
            d.wait();
            d.cu.check(d.cu.cuCtxSynchronize(),"before retrieval");
            auto av=d.get<U>(a,x.size()),bv=d.get<U>(b,x.size());
            attempts[sync]++;
            if (av!=result || bv!=result) {
                size_t i=std::min(std::mismatch(av.begin(),av.end(),result.begin()).first-av.begin(),
                                  std::mismatch(bv.begin(),bv.end(),result.begin()).first-bv.begin());
                if (failed[sync]++<4)
                    printf("sync %d groups %d word %zu expected %08x got %08x %08x original %08x\n",
                           sync,n,i,result[i],av[i],bv[i],bits(x[i]));
            }
        }
    }
    for (int i=0;i<2;++i) printf("sync %d failed_trials %d of %d\n",i,failed[i],attempts[i]);
    expect(!failed[1],"synchronized upload disagrees with direct integer expectation");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"FAIL %s\n",e.what());return 1;
}
