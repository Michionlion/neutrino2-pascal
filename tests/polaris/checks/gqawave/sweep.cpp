#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
using U=uint32_t;
using V=std::vector<U>;
using Null=std::nullptr_t;
constexpr U PAD=0xA5A5A5A5u, QNAN=0xffffffffu, STALE=0x5a5a5a5au;
constexpr int H=24, S=16, D=128, HS=H*S, HD=H*D, P=HS*D, QP=792, R=H*1024;
constexpr int CAP=131072, CHUNK=1024, MAX=128, GUARD=16;
#define CK(call) do {auto err=(call); if(err!=hipSuccess)throw std::runtime_error(std::string(#call)+": "+hipGetErrorString(err));} while(0)
inline U bits(float x){return std::bit_cast<U>(x);}
inline float fl(U x){return std::bit_cast<float>(x);}
U rnd() { static U x=832919u; x^=x<<13; x^=x>>17; x^=x<<5; return x; }
U real(){return bits((int(rnd()%131071u)-65535)/65536.f);}
U scale(){return bits((rnd()%61000u+3000)/3900000.f);}
U q4scale(){return (rnd() & 0x1f1f1f1fu) + 0x60606060u;}
struct Buffer {
    U* p;
    size_t n;
    Buffer(size_t len):n(len){ CK(hipMalloc((void**)&p,len*4)); }
    ~Buffer(){hipFree(p);}
    void put(const V& v){if(v.size()>n)throw std::runtime_error("upload too long"); CK(hipMemcpy(p,v.data(),v.size()*4,hipMemcpyHostToDevice));}
    void init(U (*f)()){ V v(n); for(U& x:v)x=f(); put(v); }
    void fill(int byte,size_t words=0){CK(hipMemset(p,byte,(words?words:n)*4));}
    V get(size_t words,int ofs=0) { V v(words); CK(hipMemcpy(v.data(),p+ofs,words*4,hipMemcpyDeviceToHost)); return v; }
};
#include <filesystem>
#include <fstream>
#include <set>
struct Module {
    inline static Module* original=nullptr;
    std::set<std::string> names;
    hipModule_t module;
    Module(const char* file) {CK(hipModuleLoad(&module,file));
        if(!original)original=this;
        else {
          std::ifstream f(std::filesystem::path(file).parent_path()/"names");
          std::string n;while(f>>n)names.insert(n);if(!f.eof()||names.empty())throw std::runtime_error("names missing");
        }}
    ~Module() {hipModuleUnload(module);}
    hipFunction_t get(const char* name) {if(original!=this&&!names.contains(name))return original->get(name);hipFunction_t f; CK(hipModuleGetFunction(&f,module,name));return f;}
};
struct Kernel {
    hipFunction_t fn;
    unsigned x,y,z,b;
    std::vector<uint64_t> vals;
    template<class T> void add(T value){uint64_t r=0; static_assert(sizeof(value)<=8);memcpy(&r,&value,sizeof(value));vals.push_back(r);}
    template<class ...T>
    Kernel(Module& m,const char* name,unsigned xx,unsigned yy,unsigned zz,unsigned bb,T... args):fn(m.get(name)),x(xx),y(yy),z(zz),b(bb){(add(args),...);}
    void run(){void* params[32]; for(size_t i=0; i<vals.size();++i)params[i]=&vals[i]; CK(hipModuleLaunchKernel(fn,x,y,z,b,1,1,0,nullptr,params,nullptr));}
};
bool route_prefix=false, skip_window=false;
Module *reference=nullptr;
unsigned global_threads=256;
struct Shape {int start,n; bool window=false,q4=false; int offset=0,tail=-1;};
struct Input {
    Buffer k{(CAP+CHUNK)*256},v{(CAP+CHUNK)*256},ks{(CAP+CHUNK)*8},vs{(CAP+CHUNK)*8};
    Buffer q{CHUNK*QP},rel{CHUNK*R},sink{H*MAX},gate{HD*MAX},sign{HD},rot{9};
    Buffer part{P*CHUNK+GUARD*2},m{HS*CHUNK+GUARD*2},l{HS*CHUNK+GUARD*2};
    Buffer outputs{3*MAX*HD+2*GUARD},count{MAX};
    Input(){
        k.init(rnd);v.init(rnd);ks.init(scale);vs.init(scale);
        V tmp(q.n);
        for(size_t i=0;i<tmp.size();++i)tmp[i]=i%QP<768?rnd():scale();
        q.put(tmp);
        rel.init(real);sink.init(real);gate.init(real);rot.init(real);
        sign.init([]{return bits((rnd()&1u)?-1.f:1.f);});
        count.fill(0);
    }
    void scales(bool four){ks.init(four?q4scale:scale);vs.init(four?q4scale:scale);}
    U* po(int off){return part.p+GUARD+off*P;}
    U* pm(int off){return m.p+GUARD+off*HS;}
    U* pl(int off){return l.p+GUARD+off*HS;}
    Kernel stage(Module& mod,Shape t){
        int pb=t.start-t.offset, first=t.start&~15, end=t.start+t.n;
        if(pb<0||t.offset+t.n>CHUNK||t.n>MAX||end>CAP||(t.offset&&first!=t.start))throw std::runtime_error("bad shape");
        int tail=t.tail<0?INT32_MAX:t.tail;
        int row=t.q4?128:256;
        U* nil=nullptr;
        const bool route=route_prefix && (&mod!=reference) && t.window && !t.q4 && end<=1024;
        return Kernel(mod,(t.window&&!route)?"n2_gqa_batch_stage1_window":t.q4?"n2_gqa_batch_stage1_q4":"n2_gqa_batch_stage1",
                 8,16,(end-first+15)/16,(&mod!=reference && !t.window && !t.q4) ? global_threads : 256,
                 q.p,k.p,v.p,ks.p,vs.p,k.p+CAP*row,v.p+CAP*row,ks.p+CAP*8,vs.p+CAP*8,rel.p,nil,
                 po(0),pm(0),pl(0),pb,t.window?1024:0,t.window?1024:CAP,t.q4?2:1,first,end,
                 t.tail<0?nil:v.p,t.tail<0?nil:k.p,t.tail<0?nil:vs.p,t.tail<0?nil:ks.p,tail,nil);
    }
    Kernel reduce(Module& mod,Shape t, int kind){
        U* out=outputs.p+GUARD;
        if(kind==0)return Kernel(*reference,"n2_gqa_reduce",24,t.n,1,128,
                po(t.offset),pm(t.offset),pl(t.offset),sink.p,gate.p,sign.p,out,out+t.n*HD);
        return Kernel(mod,"n2_gqa_reduce_h8q3",24,t.n,1,128,
                po(t.offset),pm(t.offset),pl(t.offset),sink.p,gate.p,sign.p,rot.p,out,out+t.n*HD,
                kind==1?out+2*t.n*HD:nullptr,count.p);
    }
};
void compare(const U* a,const U* b,size_t size,const char* reason){
    if(!memcmp(a,b,size*4))return;
    for(size_t i=0;i<size;++i)if(a[i]!=b[i]){
        fprintf(stderr,"FAIL %s at %zu: %08x vs %08x\n",reason,i,a[i],b[i]);throw std::runtime_error(reason);
    }
}
void checkeq(const V& a,const V& b,const char* reason){if(a.size()!=b.size())throw std::runtime_error(reason);compare(a.data(),b.data(),a.size(),reason);}
void constant(const U* p,int n,U value,const char* reason){
    for(int i=0;i<n;i++)if(p[i]!=value){
        fprintf(stderr,"FAIL %s at %d: %08x vs %08x\n",reason,i,p[i],value);throw std::runtime_error(reason);
    }
}
V checked(Buffer& b,int n,U sentinel,int offset=0) {
    V v=b.get(n+GUARD*2,offset);
    constant(v.data(),GUARD,sentinel,"prefix");
    constant(v.data()+n+GUARD,GUARD,sentinel,"suffix");
    v.resize(n+GUARD); v.erase(v.begin(),v.begin()+GUARD);
    return v;
}
int nreductions=0,nstage=0;
size_t nlive=0,nskip=0,npartial=0,nreduced=0;
V run_reducers(Input& in,Module& mod,Shape t,bool checkZero=false){
    V result;
    for(int kind=0;kind<3;++kind){
        int n=t.n*HD*(kind==1?3:2);
        in.outputs.fill(0xff,3*t.n*HD+GUARD*2);
        auto reducer=in.reduce(mod,t,kind);
        reducer.run();
        V out=checked(in.outputs,n,QNAN);
        V count=in.count.get(t.n);
        constant(count.data(),t.n,0,"sync count");
        for(U x:out)if(!std::isfinite(fl(x))||(checkZero&&fl(x)!=0))throw std::runtime_error("reduction nonfinite or wrong all-idle result");
        if(kind!=0)compare(result.data(),out.data(),2*HD*t.n,"generic vs fused");
        if(kind==1)result=std::move(out);
        if(!kind)result=std::move(out);
        nreductions++;nreduced+=n;
    }
    return result;
}
void check_stage(Input& in,Module& a,Module& b,Shape t,U sentinel) {
    V p0,m0,l0,y0;
    for(int kind=0;kind<2;++kind){
        auto& mod=kind?b:a;
        in.part.fill(sentinel&255,(t.n+t.offset)*P+2*GUARD);
        in.m.fill(0xa5,(t.n+t.offset)*HS+2*GUARD);
        in.l.fill(0xa5,(t.n+t.offset)*HS+2*GUARD);
        auto stage=in.stage(mod,t);stage.run();
        V p=checked(in.part,t.n*P,sentinel,t.offset*P);
        V m=checked(in.m,t.n*HS,PAD,t.offset*HS);
        V l=checked(in.l,t.n*HS,PAD,t.offset*HS);
        V y=run_reducers(in,mod,t);
        if(!kind){p0=std::move(p);m0=std::move(m);l0=std::move(l);y0=std::move(y);continue;}
        checkeq(m0,m,"maxima");checkeq(l0,l,"denominators");checkeq(y0,y,"stage+reducers");
        for(int i=0;i<t.n*HS;i++){
            int tok=t.start+i/HS, sp=i%S, p0idx=tok&~15;
            int length=t.window?64:std::max(64,p0idx/16+1);
            int first=t.window?std::max(0,p0idx+1-1024):0;
            int end=std::min(t.start+t.n,p0idx+16);
            bool skip=(!t.q4 || t.window)&&first+sp*length>=end&&(!t.window || skip_window || (route_prefix&&t.start+t.n<=1024));
            bool live=sp*length<(t.window?std::min(tok+1,1024):tok+1);
            if(!std::isfinite(fl(l[i]))||!std::isfinite(fl(m[i]))||(fl(l[i])>0.0f)!=live)
                throw std::runtime_error("unexpected split validity");
            if(!live&&(l[i]!=0||m[i]!=bits(-1e30f)))throw std::runtime_error("inactive metadata");
            if(skip){
                if(live)throw std::runtime_error("skipped active");
                constant(p0.data()+i*D,D,t.window?0:sentinel,"baseline dead partial");
                constant(p.data()+i*D,D,sentinel,"candidate dead partial touched");
                ++nskip;
            }else{
                compare(p0.data()+i*D,p.data()+i*D,D,"non-skipped partial");
                ++npartial;
            }
            nlive+=live;
        }
        ++nstage;
    }
}
void synthetic(Input& in,Module& a,Module& b){
    constexpr int n=5;
    Shape t{0,n};
    for(int k=0;k<5;++k){
        V m(n*HS),l(n*HS),p(n*P);
        int inactive=0;
        for(int i=0;i<n*HS;++i){
            int sp=i%S, head=i/S;
            bool live=k==0?false:k==1?((sp+head)%3==1):k==2?(sp==(head%16)):true;
            m[i]=live?(k==4 && sp%3 ? bits(-200.f) : real()):bits(-1e30f);
            l[i]=live?bits(1.f+std::abs(fl(real()))):0;
            for(int j=0;j<D;++j)p[i*D+j]=live?real():0;
            inactive+=!live;
        }
        auto upload=[](U* dst,const V& val){CK(hipMemcpy(dst,val.data(),val.size()*4,hipMemcpyHostToDevice));};
        upload(in.pm(0),m);upload(in.pl(0),l);upload(in.po(0),p);
        V ref=run_reducers(in,a,t,k==0);
        for(U poison:{QNAN,STALE}){
            for(int i=0;i<n*HS;++i)if(!l[i])std::fill_n(p.data()+i*D,D,poison);
            upload(in.po(0),p);
            V test=run_reducers(in,b,t,k==0);
            checkeq(ref,test,"inactive poison vs zeros");
        }
        printf("PASS synthetic k=%d inactive=%d poison=NaN+stale\n",k,inactive);
    }
}
void verify(Input& in,Module& a,Module& b) {
    synthetic(in,a,b);
    for(bool q4:{false,true}){
        in.scales(q4);
        for(bool win:{false,true}){
            int i=0;
            for(auto t:std::vector<Shape>{
                    {0,1},{0,9},{0,16},{0,128},{1,31},{15,2},{31,33},{47,17},{62,5},{63,1},{63,17},
                    {64,15},{65,40},{127,82},{192,1,false,false,128},{256,128,false,false,256},
                    {384,13,false,false,384},{505,17},{895,128},{959,19},{1009,15},{1019,22},{1023,17},
                    {894,128},{896,128},{897,127},{897,128},{997,27},{1008,16},{1022,2},{1023,1},
                    {1024,1},{1024,2},{1024,3},{1024,4},{1024,5},{1024,6},{1024,7},{1024,8},
                    {1024,9},{1024,10},{1024,11},{1024,12},{1024,13},{1024,14},{1024,15},
                    {1024,16},{1024,128,false,false,384},{1120,128,false,false,287},{1025,31},{1039,18},{2047,33},{4099,9},{16373,18}}){
                t.window=win;t.q4=q4;U poison=(i++&1)?QNAN:STALE;
                check_stage(in,a,b,t,poison);
            }
            if(!win)for(auto t:std::vector<Shape>{{201,19,false,q4,0,121},{1021,18,false,q4,0,994},{4059,25,false,q4,0,1123}})
                check_stage(in,a,b,t,QNAN);
            printf("PASS %s %s\n",q4?"Q4":"Q8",win?"window":"global");
        }
    }
    printf("PASS stage_cases=%d live_splits=%zu identical_partial_rows=%zu skipped_rows=%zu reducer_runs=%d reducer_floats=%zu\n",
            nstage,nlive,npartial,nskip,nreductions,nreduced);
}
bool reduce_only=false;
struct Timer {
    hipEvent_t start,end;
    Timer(){ CK(hipEventCreate(&start));CK(hipEventCreate(&end)); }
    ~Timer(){hipEventDestroy(start);hipEventDestroy(end);}
    double time(Kernel& stage,Kernel& reduce,bool chain,int iters){
        CK(hipEventRecord(start,nullptr));
        for(int i=0;i<iters;++i){if(!reduce_only)stage.run();if(chain)reduce.run();}
        CK(hipEventRecord(end,nullptr));CK(hipEventSynchronize(end));
        float dt; CK(hipEventElapsedTime(&dt,start,end));
        return dt*1000./iters;
    }
};
double median(std::vector<double> v){std::sort(v.begin(),v.end());return .5*(v[v.size()/2]+v[(v.size()-1)/2]);}
void time_case(Input& in,Module& a,Module& b,Shape t,bool chain,int npairs=12){
    Timer tm;
    auto s0=in.stage(a,t),s1=in.stage(b,t),r0=in.reduce(a,t,1),r1=in.reduce(b,t,1);
    auto run=[&](int ab,int n){return tm.time(ab?s1:s0,ab?r1:r0,chain,n);};
    if(reduce_only)s0.run();
    run(0,2);run(1,2);
    double dt=std::min(run(0,3),run(1,3));
    int iters=std::clamp(int(2800./dt+.5),1,96);
    std::vector<double> va,vb,diff,ratio;
    int wins=0;
    for(int i=0;i<npairs;++i){
        double z[2];int which=i&1;
        z[which]=run(which,iters);z[which^1]=run(which^1,iters);
        va.push_back(z[0]);vb.push_back(z[1]);
        diff.push_back(z[0]-z[1]);ratio.push_back(100*(1.-z[1]/z[0]));
        wins+=z[1]<z[0];
    }
    printf("TIME %s %s%s start=%d n=%d reps=%d a=%.3f b=%.3f saved_us=%.3f saved_pct=%.3f wins=%d/%d pairs=",
           reduce_only?"reduce":chain?"chain":"stage",t.window?"W":"G",t.q4?"4":"8",t.start,t.n,iters,median(va),median(vb),median(diff),median(ratio),wins,npairs);
    for(size_t i=0;i<va.size();++i)printf("%.2f/%.2f,",va[i],vb[i]);
    puts("");
}

int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IOLBF,0);
    if(argc<4){
        fprintf(stderr,"usage: screen BASE.hsaco CASE.hsaco check|q8w|q4w|q8g|q4g|red|quick|deep|long|around|win512|win1024|win4-1024 [192|256] [prefix] [empty]\n");
        return 1;
    }
    for(int i=4;i<argc;i++){
        if(!strcmp(argv[i],"192"))global_threads=192;
        else if(!strcmp(argv[i],"256"))global_threads=256;
        else if(!strcmp(argv[i],"prefix"))route_prefix=true;
        else if(!strcmp(argv[i],"empty"))skip_window=true;
        else throw std::runtime_error("unexpected option");
    }
    const auto path=std::filesystem::path(argv[2]).parent_path().filename().string();
    if(path.starts_with("trio") && global_threads!=192)throw std::runtime_error("trio needs an explicit 192");
    if(!path.starts_with("trio") && global_threads!=256)throw std::runtime_error("only trio takes 192");
    CK(hipInit(0));CK(hipSetDevice(0));
    Module a(argv[1]),b(argv[2]);
    reference=&a;
    Input in;
    std::string mode(argv[3]);
    if(mode=="check")verify(in,a,b);
    else if(mode=="deep"||mode=="quick"){
        in.scales(false);
        std::vector<Shape> cases={{0,9},{0,128},{1,31},{15,2},{47,79},{63,1},{196,9,false,false,0,127},
            {384,128,false,false,384},{505,17},{1009,15},{1019,22},{1023,17},{1024,128},{1027,13},
            {1040,128,false,false,256,531},{2047,33},{4099,9,false,false,0,3017},{8192,128},
            {16373,18},{32767,128,false,false,0,20493}};
        if(mode=="deep"){
            for(int j=1;j<=16;++j)cases.push_back({1120,j,false,false,496,72});
            for(int j:{32768,65536,131072}){
                cases.push_back({j-128,128});
                cases.push_back({j-128,128,false,false,384,j-1847});
                cases.push_back({j-31,31,false,false,0,j-91});
            }
        }
        int i=0;
        for(auto t:cases)check_stage(in,a,b,t,i++%2?QNAN:STALE);
        printf("PASS global Q8 cases=%d live=%zu partial=%zu skipped=%zu reducers=%d reduced=%zu candidate_threads=%u\n",nstage,nlive,npartial,nskip,nreductions,nreduced,global_threads);
    }else if(mode=="around"||mode=="win512"||mode=="win1024"||mode=="win4-1024"){
        const bool win=mode!="around",four=mode=="win4-1024";
        if(!b.names.contains(win?"n2_gqa_batch_stage1_window":"n2_gqa_batch_stage1"))
            throw std::runtime_error("candidate does not contain the measured symbol");
        const int chunk=mode=="win512"?512:1024;
        in.scales(four);
        const int first=win?0:15360;
        for(int start=first;start<first+2048;start+=128)
            time_case(in,a,b,{start,128,win,four,start%chunk},false,8);
    }else if(mode=="long"){
        in.scales(false);
        for(int n:{8192,16384,32768,65536,131072})time_case(in,a,b,{n-128,128},false,6);
    }
    else if(mode=="red"){
        reduce_only=true;
        for(int start:{0,128,384,768,1024,4096})time_case(in,a,b,{start,128,true},true,24);
    }else{
        if(mode!="q8w"&&mode!="q4w"&&mode!="q8g"&&mode!="q4g")throw std::runtime_error("unexpected mode");
        bool win=mode[2]=='w',q4=mode[1]=='4';
        in.scales(q4);
        for(int start:{0,128,384,768,896,1024,2048,4096,8192,16256}){
            if(win && start>4096)continue;
            if(!win && (start==128||start==768||start==896))continue;
            time_case(in,a,b,{start,128,win,q4},false,12);
        }
    }
    CK(hipDeviceSynchronize());
}
