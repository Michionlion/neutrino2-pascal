// Independent T=1 reference against the paired FP16 and packed global Q8 groups.
// Use the same absolute K/V rows on both sides, including the entire new suffix.
#define main unused_sweep_driver
#include "../gqawave/sweep.cpp"
#undef main

namespace {
constexpr int T = 67;
struct Results {
    Buffer out{P*T+GUARD*2}, m{HS*T+GUARD*2}, l{HS*T+GUARD*2};
    void reset() { out.fill(0xff); m.fill(0xff); l.fill(0xff); }
    static V read(Buffer &b, size_t n) {
        auto x=b.get(b.n);
        constant(x.data(), GUARD, QNAN, "prefix");
        constant(x.data()+n+GUARD, b.n-GUARD-n, QNAN, "suffix");
        for(size_t i=0;i<n;i++) if(!std::isfinite(fl(x[i+GUARD]))) throw std::runtime_error("unset or nonfinite");
        return V(x.begin()+GUARD,x.begin()+GUARD+n);
    }
};
size_t check(Module& mod,int mode,bool varied){
    const int words=mode?256:512;
    Buffer k{CAP*size_t(words)},v{CAP*size_t(words)},ks{CAP*8},vs{CAP*8};
    Buffer queries{T*HD},packed{T*QP},rel{T*384},projections{16384},bias{T*R},pos{T};
    V q(T*HD), pack(T*QP), rs(T*384),rp(16384),table(T*R);
    for(int r=0;r<T*24;r++){
        for(int j=0;j<D;j++){
            int a=j==0 ? 127 : (varied ? int(rnd()%255)-127:0);
            q[D*r+j]=bits(a/32.f);
            pack[(r/H)*QP+(r%H)*32+j/4]|=U(a&255)<<(8*(j&3));
        }
        pack[(r/H)*QP+24*32+(r%H)]=bits(1.f/32);
        rs[16*r]=bits(1.f+(r%13)/16.f);
        for(int i=0;i<1024;i++){
            rp[16*i]=bits(-(i+1)/1024.f);
            table[r*1024+i]=bits(fl(rs[16*r])*fl(rp[16*i]));
        }
    }
    queries.put(q); packed.put(pack); rel.put(rs); projections.put(rp); bias.put(table);
    // Populate once. Repeated, strictly increasing runs of 128 keys include
    // keys 64–68 of the first 69-key split at base 1088.
    constexpr int batch=4096;
    V x(words*batch),y(x.size()),sc(batch*8),sv(batch*8);
    auto block=[](Buffer& b,const V& data,int i){
        CK(hipMemcpy(b.p+i*data.size(),data.data(),4*data.size(),hipMemcpyHostToDevice));
    };
    for(int i=0;i<CAP/batch;i++){
        for(int u=0;u<batch;u++){
            for(int h=0;h<8;h++){
                sc[u*8+h]=bits((1+h/8.f+(u%128)/128.f)/256.f);
                sv[u*8+h]=scale();
            }
            for(int j=0;j<words;++j){
                auto half=[](){return ((rnd()%12000)+3000)|((rnd()&1)<<15);};
                int idx=u*words+j;
                if(mode) {
                    x[idx]=varied?rnd():U(0x20202020);
                    y[idx]=rnd();
                } else {
                    const U k0=0x3800+8*(u%128);
                    x[idx]=varied?(half()|(half()<<16)):(k0|(k0<<16));
                    y[idx]=half()|(half()<<16);
                }
            }
        }
        block(k,x,i);block(v,y,i);block(ks,sc,i);block(vs,sv,i);
    }
    Results full,step;
    U *nil=nullptr;
    size_t count=0;
    for(auto [base,n]:{std::pair(1088,18),{1104,33},{2048,18},{4096,67},{32768,17},{130960,19}}){
        V positions(n);
        for(int j=0;j<n;j++)positions[j]=base+j;
        pos.put(positions);
        full.reset(); step.reset();
        if(!mode){
            Kernel(mod,"n2_gqa_chunk_stage1",8,16,n,128,
                   queries.p,k.p,v.p,nil,nil,k.p+base*words,v.p+base*words,nil,nil,rel.p,projections.p,
                   full.out.p+GUARD,full.m.p+GUARD,full.l.p+GUARD,base,0,CAP,mode).run();
        }else{
            Kernel(mod,"n2_gqa_batch_stage1",8,16,(n+15)/16,256,
                   packed.p,k.p,v.p,ks.p,vs.p,k.p+base*words,v.p+base*words,ks.p+base*8,vs.p+base*8,
                   bias.p,nil,full.out.p+GUARD,full.m.p+GUARD,full.l.p+GUARD,base,0,CAP,mode,base,base+n,
                   nil,nil,nil,nil,INT32_MAX,nil).run();
        }
        for(int j=0;j<n;j++)
            Kernel(mod,"n2_gqa_splitk_stage1",8,16,1,128,
                   queries.p+j*HD,k.p,v.p,ks.p,vs.p,rel.p+j*384,projections.p,
                   step.out.p+GUARD+P*j,step.m.p+GUARD+HS*j,step.l.p+GUARD+HS*j,pos.p+j,0,CAP,mode).run();
        CK(hipDeviceSynchronize());
        auto verify=[&](Buffer& a,Buffer& b,int width,const char* what){
            auto got=Results::read(a,n*width);
            auto want=Results::read(b,n*width);
            checkeq(got,want,what);
            count+=n*width;
            if(&a==&full.l) {
                if(std::any_of(got.begin(),got.end(),[](U w){return fl(w)<1;}))throw std::runtime_error("bad denominator");
                if(base==1088&&!varied&&!(1.0f<fl(got[0]) && fl(got[0])<69.f)) throw std::runtime_error("nonfractional case");
            }
        };
        verify(full.m,step.m,HS,"maximum");
        verify(full.l,step.l,HS,"denominator");
        verify(full.out,step.out,P,"partial");
        printf("PASS mode=%d varied=%d base=%d n=%d\n",mode,int(varied),base,n);
    }
    return count;
}
}
int main(int argc,char**argv)try {
    setbuf(stdout,nullptr);
    if(argc!=2)return 2;
    CK(hipInit(0));
    Module mod(argv[1]);
    size_t count=0;
    for(int mode:{0,1})for(bool varied:{false,true})count+=check(mod,mode,varied);
    printf("PASS global split-vs-single, 24 shapes, %zu words\n",count);
    return 0;
}catch(const std::exception& e){
    fprintf(stderr,"FAIL %s\n",e.what());return 1;
}
