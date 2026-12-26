// Timing and identity check on public prompts. Usage:
// test_draft_speed WEIGHTS DRAFTER ID_DIR [--no-graph] [--plain] [--greedy] [--save FILE]
// The timer covers 192 next() calls after the first generated token.
// --save writes TSV rows with all 193 tokens followed by 624 words from a copy of the final generator.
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
}

int main(int argc,char** argv) try {
    if (argc < 4) throw std::runtime_error("usage: test_draft_speed WEIGHTS DRAFTER ID_DIR [--no-graph] [--plain] [--greedy] [--save FILE]");
    bool graphs=true, draft=true;
    float temp=0.6f;
    std::ofstream save;
    for (int i=4; i<argc; ++i) {
        const std::string arg=argv[i];
        if (arg=="--no-graph") graphs=false;
        else if (arg=="--plain") draft=false;
        else if (arg=="--greedy") temp=0;
        else if (arg=="--save" && !save.is_open() && i+1<argc) {
            if (std::filesystem::exists(argv[++i])) throw std::runtime_error("output exists");
            save.exceptions(std::ios::failbit | std::ios::badbit);
            save.open(argv[i],std::ios::binary);
        } else throw std::runtime_error("unexpected option: "+arg);
    }
    const std::array<const char*,4> names{"code","json","math","chat"};
    const std::array<size_t,4> lengths{67,65,89,59};
    std::array<Ids,4> prompts;
    for (size_t i=0;i<names.size();++i) prompts[i]=prompt(argv[3],names[i],lengths[i]);
    Neutrino2Engine e;
    e.use_cuda_graphs=graphs;
    if (draft) e.extra_reserve=e.draft_reserve(e.prefill_chunk);
    e.init(argv[1],4096,KV_Q8,0,0,true);
    if (draft) e.load_drafter(argv[2]);
    e.warm_up();

    constexpr int count=192;
    double total_s=0;
    for (uint32_t seed : {11u,12u}) for (size_t i=0;i<names.size();++i) {
        e.reset_cache();
        e.spec_stats={};
        std::mt19937 rng(seed);
        TokenDecoder d(e,temp,0.95f,64,rng,~0u);
        std::array<uint32_t,count+1> ids;
        ids[0]=d.start(prompts[i],false,nullptr);
        const auto begin=std::chrono::steady_clock::now();
        for (int j=0;j<count;++j) ids[j+1]=d.next(ids[j],count-j);
        const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        if (d.pending()) throw std::runtime_error("unreturned token");
        total_s+=seconds;
        auto copy=rng;
        std::array<uint32_t,std::mt19937::state_size> stream;
        for (auto& x:stream) x=(uint32_t)copy();
        if (save.is_open()) {
            save<<names[i]<<'\t'<<seed;
            for (auto x:ids) save<<'\t'<<x;
            for (auto x:stream) save<<'\t'<<x;
            save<<'\n';
            save.flush();
        }
        printf("prompt %s seed %u input %016llx tokens %016llx rng %016llx seconds %.6f tps %.3f rounds %llu\n",
               names[i],seed,digest(prompts[i]),digest(ids),digest(stream),seconds,count/seconds,(unsigned long long)e.spec_stats.rounds);
        fflush(stdout);
    }
    if (save.is_open()) save.close();
    printf("total %d seconds %.6f tps %.3f\n",8*count,total_s,8*count/total_s);
    return 0;
} catch (const std::exception& ex) {
    fprintf(stderr,"ERROR: %s\n",ex.what());
    return 1;
}
