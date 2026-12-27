// Timing and identity check on public prompts. Usage:
// test_draft_speed WEIGHTS DRAFTER ID_DIR [--no-graph] [--plain] [--greedy] [--int8-passes N] [--save FILE] [--sweep]
// The timer covers 192 next() calls after the first generated token.
// --save writes TSV rows with all 193 tokens followed by 624 words from a copy of the final generator.
// --sweep times four draft policies on every case and checks tokens and generator words against the
// baseline policy. It writes no files and excludes --save and --plain. Exit status: 0 all match,
// 2 a policy did not match, 1 any other error.
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include "n2_engine.h"
#include "state_store.h"

namespace {
using Ids = std::vector<uint32_t>;
Ids prompt(const std::filesystem::path& dir, const char* name, size_t count) {
    std::ifstream f(dir/(std::string(name)+".txt"));
    std::string s;
    if (!f || !std::getline(f,s)) throw std::runtime_error("cannot read prompt " + std::string(name));
    std::replace(s.begin(),s.end(),',',' ');
    std::istringstream in(s);
    Ids p;
    for (uint32_t v; in >> v;) {
        if (v >= Neutrino2Engine::VOCAB) throw std::runtime_error("bad token ID");
        p.push_back(v);
    }
    if (!in.eof() || p.size() != count || (f >> s)) throw std::runtime_error("unexpected prompt");
    return p;
}
template<class C> unsigned long long digest(const C& words) {
    StateStore::Hash h;
    h.update(words.data(),words.size()*sizeof(uint32_t));
    return (unsigned long long)h.finish();
}

constexpr int NEXT_CALLS=192;
struct SweepPolicy {
    const char* name;
    int max_draft;
    float min_conf;
};
struct TimedRun {
    std::array<uint32_t,NEXT_CALLS+1> ids;
    std::array<uint32_t,std::mt19937::state_size> stream;
    double seconds;
    unsigned long long rounds, drafted, copied;
};
// A null policy leaves the decoder's own defaults in place.
TimedRun run_case(Neutrino2Engine& e,const Ids& input,uint32_t seed,float temp,const SweepPolicy* policy) {
    TimedRun r{};
    e.reset_cache();
    e.spec_stats={};
    std::mt19937 rng(seed);
    TokenDecoder d(e,temp,0.95f,64,rng,~0u);
    if (policy) {
        d.max_draft=policy->max_draft;
        d.min_conf=policy->min_conf;
    }
    r.ids[0]=d.start(input,false,nullptr);
    const auto begin=std::chrono::steady_clock::now();
    for (int j=0;j<NEXT_CALLS;++j) r.ids[j+1]=d.next(r.ids[j],NEXT_CALLS-j);
    r.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    if (d.pending()) throw std::runtime_error("unreturned token");
    auto copy=rng;
    for (auto& x:r.stream) x=(uint32_t)copy();
    r.rounds=(unsigned long long)e.spec_stats.rounds;
    r.drafted=(unsigned long long)e.spec_stats.drafted;
    r.copied=(unsigned long long)e.spec_stats.copied;
    return r;
}
// Prints the first difference, if any, and returns whether the arrays are equal.
template<class C> bool same(const C& expected,const C& got,const char* kind,const char* policy,const char* name,uint32_t seed) {
    for (size_t i=0;i<expected.size();++i) if (expected[i]!=got[i]) {
        printf("sweep_mismatch policy %s prompt %s seed %u kind %s index %zu expected %u got %u\n",
               policy,name,(unsigned)seed,kind,i,(unsigned)expected[i],(unsigned)got[i]);
        return false;
    }
    return true;
}
int sweep(Neutrino2Engine& e,const std::array<Ids,4>& prompts,const std::array<const char*,4>& names,float temp) {
    // Policy 0 is the baseline.
    const SweepPolicy policies[4]={{"d7_c0.50",7,0.5f},{"d7_c0.25",7,0.25f},{"d7_c0.75",7,0.75f},{"d3_c0.50",3,0.5f}};
    // Over the eight cases each policy runs twice in each position and twice right after each other policy.
    // Seed 12 runs each prompt in the reverse of its seed 11 order.
    const size_t order[4][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    double totals[4]={};
    int matched[4]={}, failed=0;
    for (size_t k=0;k<8;++k) {
        const size_t i=k%4;
        const uint32_t seed=k<4 ? 11u : 12u;
        const size_t* row=order[(i+(k<4 ? 0 : 2))%4];
        std::array<TimedRun,4> runs{};
        size_t position[4]={};
        for (size_t n=0;n<4;++n) {
            const size_t p=row[n];
            position[p]=n;
            try {
                runs[p]=run_case(e,prompts[i],seed,temp,&policies[p]);
            } catch (const std::exception& ex) {
                throw std::runtime_error("sweep policy "+std::string(policies[p].name)+" prompt "+names[i]+
                                         " seed "+std::to_string(seed)+": "+ex.what());
            }
        }
        const TimedRun& base=runs[0];
        for (size_t p=0;p<4;++p) {
            const TimedRun& r=runs[p];
            const bool ids_ok=same(base.ids,r.ids,"token",policies[p].name,names[i],seed);
            const bool rng_ok=same(base.stream,r.stream,"rng",policies[p].name,names[i],seed);
            const bool ok=ids_ok && rng_ok;
            totals[p]+=r.seconds;
            if (ok) ++matched[p];
            else ++failed;
            printf("sweep policy %s prompt %s seed %u position %zu seconds %.6f baseline_seconds %.6f rounds %llu drafted %llu copied %llu tokens %016llx rng %016llx match %s\n",
                   policies[p].name,names[i],(unsigned)seed,position[p],r.seconds,base.seconds,r.rounds,r.drafted,r.copied,
                   digest(r.ids),digest(r.stream),p==0 ? "baseline" : ok ? "yes" : "NO");
        }
        fflush(stdout);
    }
    for (size_t p=0;p<4;++p)
        printf("sweep_total policy %s seconds %.6f baseline_seconds %.6f matched %d/8\n",policies[p].name,totals[p],totals[0],matched[p]);
    fflush(stdout);
    if (failed) {
        fprintf(stderr,"ERROR: %d of 24 candidate runs did not match the baseline\n",failed);
        return 2;
    }
    return 0;
}
}

int main(int argc,char** argv) try {
    if (argc < 4) throw std::runtime_error("usage: test_draft_speed WEIGHTS DRAFTER ID_DIR [--no-graph] [--plain] [--greedy] [--int8-passes N] [--save FILE] [--sweep]");
    bool graphs=true, draft=true, sweeping=false;
    float temp=0.6f;
    int int8_passes=0;
    const char* save_path=nullptr;
    std::ofstream save;
    for (int i=4; i<argc; ++i) {
        const std::string arg=argv[i];
        if (arg=="--no-graph") graphs=false;
        else if (arg=="--plain") draft=false;
        else if (arg=="--greedy") temp=0;
        else if (arg=="--int8-passes" && i+1<argc) int8_passes=Neutrino2Engine::parse_int8_passes(argv[++i]);
        else if (arg=="--sweep") sweeping=true;
        else if (arg=="--save" && !save_path && i+1<argc) {
            save_path=argv[++i];
            if (std::filesystem::exists(save_path)) throw std::runtime_error("output exists");
        } else throw std::runtime_error("unexpected option: "+arg);
    }
    if (sweeping && (save_path || !draft)) throw std::runtime_error("--sweep cannot be used with --save or --plain");
    if (save_path) {
        save.exceptions(std::ios::failbit | std::ios::badbit);
        save.open(save_path,std::ios::binary);
    }
    const std::array<const char*,4> names{"code","json","math","chat"};
    const std::array<size_t,4> lengths{67,65,89,59};
    std::array<Ids,4> prompts;
    for (size_t i=0;i<names.size();++i) prompts[i]=prompt(argv[3],names[i],lengths[i]);
    Neutrino2Engine e;
    e.use_cuda_graphs=graphs;
    e.int8_passes=int8_passes;
    if (draft) e.extra_reserve=e.draft_reserve(e.prefill_chunk);
    e.init(argv[1],4096,KV_Q8,0,0,true);
    if (draft) e.load_drafter(argv[2]);
    e.warm_up();
    if (sweeping) return sweep(e,prompts,names,temp);

    double total_s=0;
    for (uint32_t seed : {11u,12u}) for (size_t i=0;i<names.size();++i) {
        const TimedRun r=run_case(e,prompts[i],seed,temp,nullptr);
        total_s+=r.seconds;
        if (save.is_open()) {
            save<<names[i]<<'\t'<<seed;
            for (auto x:r.ids) save<<'\t'<<x;
            for (auto x:r.stream) save<<'\t'<<x;
            save<<'\n';
            save.flush();
        }
        printf("prompt %s seed %u input %016llx tokens %016llx rng %016llx seconds %.6f tps %.3f rounds %llu\n",
               names[i],seed,digest(prompts[i]),digest(r.ids),digest(r.stream),r.seconds,NEXT_CALLS/r.seconds,r.rounds);
        fflush(stdout);
    }
    if (save.is_open()) save.close();
    printf("total %d seconds %.6f tps %.3f\n",8*NEXT_CALLS,total_s,8*NEXT_CALLS/total_s);
    return 0;
} catch (const std::exception& ex) {
    fprintf(stderr,"ERROR: %s\n",ex.what());
    return 1;
}
