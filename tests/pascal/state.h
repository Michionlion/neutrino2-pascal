#pragma once
// Byte for byte comparison of live, resident Q8 rows and all convolution history.
// Store only generated public-fixture activations in the private temporary area.
// Capture immediately after the head. There is no snapshot hook in the request.
#include "probe.h"
#include <array>
#include <cstdlib>
#include <fstream>

namespace pp {
static void check_state(Engine& e,const string& prefix,int n,bool record) {
    require(e.pos==n && !e.tail.on() && !e.kv_vram_rows && e.max_seq==16384,"state plan");
    auto& cu=e.gpu.cu;
    e.gpu.wait(e.gpu.stream,"state boundary");
    string name=prefix+"-"+std::to_string(n)+".bin";
    std::fstream io;
    if(record)io.open(name,std::ios::binary|std::ios::out|std::ios::trunc);
    else io.open(name,std::ios::binary|std::ios::in);
    require(bool(io),"state open");
    vector<uint32_t> v(size_t(n)*256),w(v.size());
    int pass=0,regions=0,global=0;
    size_t bytes=0;
    auto one=[&](P d,size_t words,const char* label) {
        require(d && words && words<=v.size(),"state length");
        cu.check(cu.cuMemcpyDtoH_v2(v.data(),d,words*4),"state transfer");
        if (record) io.write(reinterpret_cast<const char*>(v.data()),words*4);
        else {
            io.read(reinterpret_cast<char*>(w.data()),words*4);
            require(bool(io),"state short read");
            auto i=std::mismatch(v.begin(),v.begin()+words,w.begin()).first-v.begin();
            if(size_t(i)<words) {
                fprintf(stderr,"state mismatch n %d pass %d %s word %td %08x %08x\n",n,pass,label,i,w[i],v[i]);
                throw std::runtime_error("mismatched recurrent state");
            }
        }
        require(bool(io),"state write");
        ++regions;bytes+=words*4;
    };
    for (auto& p:e.passes) {
        require(p.mode==KV_Q8 && p.cap==(p.is_sliding?1024:16384),"KV mode");
        size_t count=std::min(n,p.cap);
        if (!p.is_sliding)++global;
        one(p.k_sconv,1024*3,"conv K");one(p.v_sconv,1024*3,"conv V");
        one(p.o_sconv,2304*3,"conv O");one(p.mlp_sconv,2304*3,"conv MLP");
        one(p.k_cache,count*256,"K");one(p.v_cache,count*256,"V");
        one(p.k_sc,count*8,"K scale");one(p.v_sc,count*8,"V scale");
        ++pass;
    }
    require(pass==48 && global==8 && regions==384,"state coverage");
    if(!record)require(io.peek()==std::char_traits<char>::eof()&&io.eof()&&!io.bad(),"state trailing data");
    io.close();
    require(!io.fail(),"state close");
    printf("state %s %d regions %d bytes %zu\n",record?"recorded":"matched",n,regions,bytes);
}
} // namespace pp
