// Intercept direct launches on public prompt tokens. Read the actual projections
// before their consumer. Replay only onto disjoint buffers. Never replace a result.
#include "projection.h"
#include <sstream>
using namespace audit;

static int arg_int(void** a,int k) { int v; std::memcpy(&v,a[k],4);return v; }
static Ptr arg(void** a,int k) { Ptr v; std::memcpy(&v,a[k],8);return v; }
static constexpr int widths[]={3072,3072,384,1024,1024,2304};
static constexpr const char* tags[]={"query","gate","relative","key","value","output"};

struct Checker {
    Engine& e;
    Device& d;
    Ptr orig,raw,ordinary,dots,codes,gains,terms;
    std::map<string,Measures> metrics;
    QuantStats quantities;
    int width=0, quant_count=0, pass=-1, mask=0, o_done=0;
    bool selected=false, fused=false, deep=false;
    Inputs current;
    Ptr base=0;
    long launches=0, dispatch=0, controls=0, fused_rows=0;
    static constexpr int max_t=257, guard=32;
    static constexpr int pitch=(3072*max_t+2*guard)*4;
    explicit Checker(Engine& engine, Device& dev):e(engine),d(dev) {
        orig=d.gpu.alloc(6912*max_t*4,"unpacked");
        raw=d.gpu.alloc(6*pitch,"raw");
        ordinary=d.gpu.alloc(6*3072*4,"ordinary");
        int n=3072*36*4;
        dots=d.gpu.alloc(n,"observed sums");codes=d.gpu.alloc(3072*3072,"observed weights");
        gains=d.gpu.alloc(n,"observed gains");terms=d.gpu.alloc(n,"observed terms");
    }
    void observe(Matrix& mat, Ptr input) {
        int n=mat.rows*mat.ng;
        d.call(d.fn("observe_"+std::to_string(mat.cols)+"_"+std::to_string(mat.nf)),n/32,32,
               mat.pay,mat.sc,input,dots,codes,gains,terms);
        d.wait();
        mat.trace.dots=d.get<int>(dots,n);
        mat.trace.codes=d.get<Byte>(codes,mat.rows*mat.cols);
        mat.trace.gains=d.get<float>(gains,n);
        mat.trace.terms=d.get<float>(terms,n);
    }
    void regular(const LayerWeights& L,int which,int offset,int stride) {
        Ptr x=orig+offset*4,p=ordinary,zero=0;
        if (which==5) {
            d.call(e.fn_oproj[1],36,256,L.o_pay,L.o_sc,x,zero,zero,p+5*3072*4);
        } else {
            d.call(e.fn_qkv[L.kv_is_nf5][1],136,64,L.q_pay,L.q_sc,L.og_pay,L.og_sc,L.rel_pay,L.rel_sc,
                   L.k_pay,L.k_sc,L.v_pay,L.v_sc,x,zero,zero,p,p+3072*4,p+2*3072*4,p+3*3072*4,p+4*3072*4,
                   int(stride==2304),stride,1);
        }
        d.wait();
    }
    void new_pass(bool last=false) {
        if (selected && (mask!=63 || o_done<=0))
            throw std::runtime_error("incomplete projections at pass "+std::to_string(pass)+", mask "+std::to_string(mask));
        selected=false;
        if (last) return;
        pass=quant_count/2;
        mask=0; o_done=0;
        // Cover all layers and every occurrence of a repeated layer for the
        // one-token and boundary paths. Thin other widths by pass, not by value.
        selected=deep || pass==0 || pass==5 || pass==6 || pass==11 || pass==47;
    }
    void inspect(const LayerWeights& l,int k,int t,int stride,Ptr x,Ptr a,Ptr u,Ptr y,Ptr raw_y,bool fused_o) {
        auto w=widths[k];
        Ptr pays[]={l.q_pay,l.og_pay,l.rel_pay,l.k_pay,l.v_pay,l.o_pay};
        Ptr scs[]={l.q_sc,l.og_sc,l.rel_sc,l.k_sc,l.v_sc,l.o_sc};
        int nf=(k==3 || k==4) && l.kv_is_nf5 ? 5:4;
        int cols=k==5?3072:2304;
        int delta=(stride==6912 && (k==3 || k==4))?(k-2)*2304:0;
        int start=(x-base)/4;
        expect(x>=base && start%stride==0 && start+t*stride<=int(current.x.size()),"stride or source bounds");
        expect(t>0 && t<=max_t,"T");
        expect(bool(a)==(l.has_eora && (k==0 || k==5)),"EoRA dispatch");
        if (a) expect(a==(k==0?l.q_eora_A:l.o_eora_A),"A address");
        Matrix mat(d,tags[k],nf,w,cols,pays[k],scs[k],a,u,t);
        auto& stats=metrics[mat.name+std::to_string(nf)];
        auto untouched=d.get<U>(raw_y-guard*4,w*t+2*guard);
        for (int i=0;i<guard;++i)
            expect(untouched[i]==Device::sentinel && untouched[guard+w*t+i]==Device::sentinel,"projection guard");
        auto updated=d.get<float>(y,w*t*(fused_o?3:1));
        if (fused_o) fused_rows+=w;
        for (int i=0;i<t*w;++i)
            if (untouched[guard+i]==Device::sentinel || !std::isfinite(as_float(untouched[guard+i])) || !std::isfinite(updated[fused_o?i*3+2:i]))
                throw std::runtime_error("invalid output");
        std::set<int> tokens={0,t-1};
        if (t>8) for (int j:{1,7,8,11,12,13,14,15,16,17,25,26,31,32,63,64,127,128,255}) if (j<t) tokens.insert(j);
        for (int j:tokens) {
            int offset=start+j*stride;
            bool all=(j==0 && deep) || (j==t-1 && width==257);
            bool traced=(all || j==t-1 || (j==0 && width<=17));
            if (traced) observe(mat,x+4*(j*stride+delta));
            regular(l,k,offset,stride);
            auto ordinary_row=d.get<float>(ordinary+k*3072*4,w);
            for (int r=0;r<w;++r) {
                if (!all && !(r<3 || r>=w-3 || r%127==0 || r%127==1 ||
                           (r%32==31 && r/32<4) || (r%32==0 && r/32<=4))) continue;
                int i=j*w+r;
                mat.compare(r,j,current,offset+delta,stats,as_float(untouched[guard+i]),updated[fused_o?3*i+2:i],
                            ordinary_row[r],true,traced);
            }
        }
        mask|=1<<k;
        if (k==5) {
            expect(start==o_done*stride,"O token partition");
            o_done+=t;
        }
    }
    CUresult capture(CUfunction f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,
                     unsigned sm,CUstream st,void** a,void** extra) {
        auto run=[&](void** z) {return d.run(f,gx,gy,gz,bx,by,bz,sm,st,z,extra);};
        const auto& kernels=e.fn_i8;
        if (f==kernels.quant) {
            if (!(quant_count%2)) new_pass();
            const bool o=quant_count++%2;
            if (!selected) return run(a);
            base=arg(a,0);
            int groups=arg_int(a,1);
            expect(gx==unsigned((groups+3)/4) && bx==128 && st==d.gpu.stream,"quant launch");
            expect(groups>0 && groups<=max_t*54,"group count");
            d.wait();
            auto src=d.get<float>(base,128*groups);
            d.cu.check(run(a),"quantize");
            d.wait();
            current=d.quantize(src,quantities,base);
            d.put(orig,src);
            if (o) expect(groups%24==0 && groups/24<=width,"O groups");
            else expect(groups==width*18 || groups==width*54,"QKV groups");
            return CUDA_SUCCESS;
        }
        if (!selected) return run(a);
        auto& l=e.W.layers[e.pass_layer[pass]];
        bool five=l.kv_is_nf5;
        int nt=0,stride=0,first=0,end=0,argc=0,xi=0,ai=-1,yi=0;
        bool fused_o=f==kernels.oproj_resid;
        if (width<=8 && f==kernels.qkv[five][width]) {
            nt=arg_int(a,20);stride=arg_int(a,19);end=5;argc=21;xi=10;ai=11;yi=13;
            expect(nt==width && (stride==2304)==bool(arg_int(a,18)),"small dispatch");
        } else if (f==kernels.q_batch) {
            nt=arg_int(a,13);stride=arg_int(a,12);end=3;argc=14;xi=6;ai=7;yi=9;
            expect(width>8 && gx==unsigned((nt+15)/16),"wide Q");
        } else if (f==kernels.kv_batch[five]) {
            nt=arg_int(a,9);stride=arg_int(a,8);first=3;end=5;argc=10;xi=4;yi=5;
            expect(nt==width && width>8 && gx==unsigned((nt+12)/13) && (stride==2304)==bool(arg_int(a,7)),"wide KV");
        } else {
            bool batch=f==kernels.o_batch;
            if (batch) nt=arg_int(a,6);
            else if (fused_o) nt=1;
            else for (int t=1;t<=4;++t) if (f==kernels.oproj[t]) nt=t;
            if (!nt) return run(a);
            first=5;end=6;stride=3072;argc=batch?7:6;xi=2;ai=3;yi=fused_o?6:5;
            expect(fused_o==fused && (batch?nt>8:nt<=4),"O dispatch");
        }
        expect(st==d.gpu.stream && !extra && nt>0 && nt<=width,"stream/count");
        expect((quant_count%2==0)==(first==5),"projection without adjacent quantization");
        expect(stride==(first==5?3072:(l.is_sliding && !e.pass_loop_idx[pass]?2304:6912)),"shared vs separate streams");
        Ptr null=0, temp[6]{}, x=arg(a,xi), A=0,u=0;
        void* args[21];
        std::copy(a,a+argc,args);
        if (ai>=0) {
            A=arg(a,ai);u=arg(a,ai+1);
            args[ai]=&null; args[ai+1]=&null;
        }
        for (int k=first;k<end;++k) {
            temp[k]=raw+k*pitch+guard*4;
            d.cu.check(d.cu.cuMemsetD8Async(temp[k]-guard*4,90,4*(widths[k]*nt+2*guard),st),"raw pad");
            if (!fused_o) args[yi+k-first]=&temp[k];
        }
        if (fused_o) d.call(kernels.oproj[1],36,256,l.o_pay,l.o_sc,x,null,null,temp[5]);
        else d.cu.check(run(args),"raw replay");
        d.cu.check(run(a),"actual");
        d.wait();
        for (int k=first;k<end;++k) {
            try {
                bool low=k==0 || k==5;
                inspect(l,k,nt,stride,x,low?A:0,low?u:0,arg(a,yi+k-first),temp[k],fused_o);
            } catch(...) {
                fprintf(stderr,"at width %d pass %d layer %d field %s t %d\n",
                        width,pass,e.pass_layer[pass],tags[k],nt);
                throw;
            }
        }
        launches++;
        return CUDA_SUCCESS;
    }
    void report() {
        quantities.print("live");
        for (auto& [k,m]:metrics) m.report(k);
        expect(metrics.size()==8,"all matrices, both KV precisions");
        printf("checked launches %ld fused O rows %ld\n",launches,fused_rows);
    }
};
static Checker* checker;
static CUresult hook(CUfunction f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,
                     unsigned sm,CUstream st,void** a,void** extra) {
    return checker->capture(f,gx,gy,gz,bx,by,bz,sm,st,a,extra);
}

int main(int argc,char** argv) try {
    expect(argc>=5 && getenv("N2_EXCLUSIVE_GPU"),"native SIDECAR.cubin WEIGHTS FIXTURE widths... (0=fused) in slot");
    setvbuf(stdout,nullptr,_IOLBF,0);
    std::ifstream stream(argv[3]); string input;
    std::getline(stream,input,'\0');
    std::replace(input.begin(),input.end(),',',' ');
    std::istringstream in(input); vector<U> ids;
    for (U v;in>>v;) ids.push_back(v);
    expect(in.eof() && ids.size()>=800,"fixture");
    Engine engine;
    engine.int8_passes=48;
    engine.use_cuda_graphs=false;
    engine.prefill_chunk=512;
    engine.init(argv[2],4096,KV_Q8,0,0,true);
    expect(engine.chunk_cap>=257,"capacity");
    Device dev(engine.gpu,argv[1]);
    Checker c(engine,dev); checker=&c;
    size_t at=244;
    engine.prefill(vector<U>(ids.begin(),ids.begin()+at));
    dev.wait();
    for (int i=4;i<argc;++i) {
        int t=std::stoi(argv[i]);
        c.fused=t==0; c.width=std::max(1,t);
        c.deep=c.fused || t==9;
        expect(t>=0 && c.width<=Checker::max_t && at+c.width<=ids.size(),"width");
        printf("begin %s %d at %zu\n",c.fused?"decode":"chunk",c.width,at);
        c.quant_count=0;
        engine.gpu.cu.cuLaunchKernel=hook;
        if (c.fused) engine.forward_1tok(ids[at],true);
        else engine.forward_chunk(ids.data()+at,t,true);
        engine.gpu.cu.cuLaunchKernel=dev.run;
        dev.wait();
        c.new_pass(true);
        expect(c.quant_count==96,"expected two quantizers per pass");
        printf("PASS %s %d at %zu launches %ld\n",c.fused?"decode":"chunk",c.width,at,c.launches);
        at+=c.width;
    }
    c.report();
    puts("PASS all observed group sums, codes, gains, raw FP32, raw INT8 and final projections");
    return 0;
} catch (const std::exception& err) {
    fprintf(stderr,"FAIL %s\n",err.what());
    return 1;
}
