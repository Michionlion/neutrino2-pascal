// Compare real published projection kernels to a scalar oracle on adversarial rows.
#include "projection.h"
using namespace audit;
struct Adversary {
    Device& d;
    Ptr code, dot, gain, product;
    QuantStats quant;
    static constexpr int tokens=17;
    Adversary(Device& dev):d(dev) {
        dot=d.gpu.alloc(4*2304*36,"sums");
        gain=d.gpu.alloc(4*2304*36,"scales");
        product=d.gpu.alloc(4*2304*36,"terms");
        code=d.gpu.alloc(2304*3072,"bytes");
    }
    template<class T> Ptr send(const vector<T>& v) {
        Ptr p=d.gpu.alloc(v.size()*sizeof(T),"fixture");
        d.put(p,v); return p;
    }
    // K and V are disjoint, as are all the streams and all the INT8 groups.
    void evaluate(int cols,int nf) {
        bool output=cols==3072;
        const int rows=output?2304:1024, nc=nf==4?128:64, ng=cols/nc, n=rows*ng;
        const int stride=output?3072:6912;
        vector<float> x(tokens*stride);
        for (int t=0;t<tokens;++t) for (int i=0;i<stride;++i) {
            int j=i%128, g=i/128;
            float v=0;
            switch(t) {
            case 0: v=127;break;
            case 1: v=-127;break;
            case 2: v=(i%2?1.f:-1.f)*127.f;break;
            case 3: v=0;break;
            case 4: v=j==g%128?4096.f:-.01f;break;
            case 5: v=j==127?-127.f:j+.5f;break;
            case 6: v=j==127?127.f:-j-.5f;break;
            case 7: v=j==0?1.e-12f:1.e-13f;break;
            case 8: v=j==0?std::nextafter(1.e-12f,1.f):1.e-13f;break;
            case 9: v=std::ldexp(float(j-61),g%47-20);break;
            case 10: v=(j==31 || j==32 || j==63 || j==64 || j==95 || j==96)?(j%2?-1.f:1.f):0;break;
            case 11: v=i%4==3?-83.f:i%4==1?127.f:i%4==2?-7.f:1.f;break;
            default: v=float((i*103+31*t+g*17)%251-125)*std::ldexp(1.f,(t-14)*12);
            }
            x[t*stride+i]=v;
        }
        auto in=d.quantize(x,quant);
        Ptr packed=d.input+Device::pad*4;
        vector<uint8_t> bytes(rows*cols*nf/8);
        vector<uint16_t> scales(n);
        Ptr pay[2]={},sc[2]={},y[2]={};
        const int cnt=output?1:2;
        for (int m=0;m<cnt;++m) {
            std::mt19937 random(1701+nf*15+m);
            for (auto& b:bytes) b=uint8_t(random());
            for (int i=0;i<ng;++i) {
                int pos=i*(nc*nf*4);
                // First two lanes represent the most negative and positive centroids.
                for (int j=0;j<nc/32;++j) {
                    std::fill_n(bytes.begin()+pos+512*j,16,0);
                    std::fill_n(bytes.begin()+pos+512*j+16,16,255);
                }
                if (nf==5) {
                    std::fill_n(bytes.begin()+pos+1024,8,0);
                    std::fill_n(bytes.begin()+pos+1032,8,255);
                }
            }
            constexpr uint16_t choices[]={0,1,0x3ff,0x400,0x3400,0x3800,0x3c00,0x3c01,0x4a00,0x7bff};
            for (int j=0;j<n;++j) scales[j]=choices[(j*17+j/32+m)%10];
            pay[m]=send(bytes);sc[m]=send(scales);
            y[m]=send(vector<U>(rows*tokens+64,Device::sentinel))+32*4;
        }
        Ptr null=0;
        void* kv_args[]={&pay[0],&sc[0],&pay[1],&sc[1],&packed,&y[0],&y[1]};
        int shared=0,nt=tokens,xs=stride;
        void* kv[]={kv_args[0],kv_args[1],kv_args[2],kv_args[3],kv_args[4],kv_args[5],kv_args[6],&shared,&xs,&nt};
        void* o[]={&pay[0],&sc[0],&packed,&null,&null,&y[0],&nt};
        auto fn=output?"n2_i8_oproj_batch":nf==4?"n2_i8_attn_kv_batch_nf4":"n2_i8_attn_kv_batch_nf5";
        d.cu.check(d.run(d.gpu.get_fn(fn),2,output?9:8,1,128,1,1,0,d.gpu.stream,output?o:kv,nullptr),"test case");
        d.wait();
        Measures metrics;
        for (int m=0;m<cnt;++m) {
            auto buf=d.get<U>(y[m]-32*4,rows*tokens+64);
            for (int j=0;j<32;++j)
                expect(buf[j]==Device::sentinel && buf[buf.size()-1-j]==Device::sentinel,"output overrun");
            Matrix mat(d,"stress",nf,rows,cols,pay[m],sc[m],0,0,tokens);
            for (int t=0;t<tokens;++t) {
                int off=t*stride+(output?0:2304*(m+1));
                d.call(d.fn("observe_"+std::to_string(cols)+"_"+std::to_string(nf)),n/32,32,
                       pay[m],sc[m],packed+4*off,dot,code,gain,product);
                d.wait();
                mat.trace.dots=d.get<int>(dot,n);
                mat.trace.codes=d.get<Byte>(code,rows*cols);
                mat.trace.gains=d.get<float>(gain,n);
                mat.trace.terms=d.get<float>(product,n);
                for (int r=0;r<rows;++r) {
                    float got=as_float(buf[32+t*rows+r]);
                    mat.compare(r,t,in,off,metrics,got,got,0.f,false,true);
                }
                if (!m && t<2) {
                    int peak=(nf==4?104:118)*127*nc*(t?-1:1);
                    expect(mat.trace.dots[0]==-peak && mat.trace.dots[ng]==peak,"signed extremes");
                }
            }
        }
        expect(metrics.traced==long(n*tokens*cnt) && metrics.peak_dot==(nf==4?104:118)*127*nc,"coverage");
        metrics.report(string(output?"O":"KV")+std::to_string(nf));
    }
};
int main(int argc,char** argv) try {
    expect(argc==2 && getenv("N2_EXCLUSIVE_GPU"),"stress SIDECAR.cubin in slot");
    setvbuf(stdout,nullptr,_IOLBF,0);
    GpuContext gpu;
    gpu.init();gpu.load_module(g_n2_native,g_n2_native_len,nullptr,0);
    Device dev(gpu,argv[1]);
    Adversary check(dev);
    check.evaluate(2304,4);check.evaluate(2304,5);check.evaluate(3072,4);
    check.quant.print("stress");
    puts("PASS synthetic rows, all terms, extrema and dispatch tails");
    return 0;
} catch (const std::exception& err) {
    fprintf(stderr,"FAIL %s\n",err.what()); return 1;
}
