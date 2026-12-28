#pragma once
#include "device.h"
#include <map>
#include <set>

namespace audit {
struct Trace {
    vector<int> dots;
    vector<Byte> codes;
    vector<float> gains,terms;
};
struct Measures {
    long rows=0, eora=0, groups=0, traced=0, signed_codes=0, fp_checked=0;
    double base=0,act=0,weights=0,cross=0,both=0,floating=0,raw_delta=0,updated_delta=0,updated_base=0,alt=0;
    double max_error=0,peak_code_error=0;
    long peak_dot=0,negative=0,positive=0;
    void report(const string& name) const {
        printf("measure %s rows %ld eora %ld groups %ld dp4a_groups %ld signed_codes %ld fp_checked %ld "
               "peak_dot %ld neg %ld pos %ld base2 %.16g act2 %.16g weight2 %.16g cross2 %.16g both2 %.16g "
               "floating2 %.16g raw2 %.16g residual2 %.16g corrected_base2 %.16g alt2 %.16g "
               "max_error %.8g peak_code_error %.9g\n",
               name.c_str(),rows,eora,groups,traced,signed_codes,fp_checked,peak_dot,negative,positive,base,act,
               weights,cross,both,floating,raw_delta,updated_delta,updated_base,alt,max_error,peak_code_error);
    }
};
struct Matrix {
    const string name;
    int nf,rows,cols,nc,ng;
    Ptr pay,sc;
    vector<uint8_t> bytes;
    vector<uint16_t> scales,correction;
    vector<float> up;
    Trace trace;
    // Flatten output rows independently of the warp assignment in the kernel.
    Matrix(Device& dev,string tag,int n,int height,int width,Ptr payload,Ptr scale,Ptr a,Ptr u,int nt)
      :name(tag),nf(n),rows(height),cols(width),nc(n==4?128:64),ng(cols/nc),pay(payload),sc(scale),
       bytes(dev.get<uint8_t>(pay,size_t(rows)*cols*nf/8)),scales(dev.get<uint16_t>(sc,rows*ng)) {
        expect(bool(a)==bool(u),"unpaired EoRA");
        if (a) {
            correction=dev.get<uint16_t>(a,rows*32);
            up=dev.get<float>(u,nt*32);
        }
    }
    int decode(int row,int g,int c) const {
        const int base=(row/32*ng+g)*(nc*nf*4);
        const int lane=row%32;
        int b=bytes[base+512*(c/32)+lane*16+(c%32)/2];
        int code=(b>>(4*(c%2)))&15;
        if (nf==5) code+=((bytes[base+1024+lane*8+c/8]>>(c%8))&1)*16;
        return code;
    }
    float corrected(int row,int token,float y) const {
        if (correction.empty()) return y;
        for (int c=0;c<32;++c) {
            int j=(row/32)*1024+(c/4)*128+row%32*4+c%4;
            y=std::fma(half(correction[j]),up[token*32+c],y);
        }
        return y;
    }
    // An alternate NF5 scalar quantizer used only for error attribution on the host.
    // Hardware always sees the published scale and codebook.
    void compare(int row,int token,const Inputs& x,int start,Measures& m,float actual,float updated,
                 float ordinary, bool check_fp,bool traced) const {
        float y=0, fp=0, partial=0, fpart=0;
        double ref=0,only_x=0,only_w=0,both=0,other=0;
        for (int g=0;g<ng;++g) {
            const int idx=row*ng+g, j=start+g*nc;
            const float sw=half(scales[(row/32*ng+g)*32+row%32]), sx=x.gain[j/128];
            const float gain=sw*(1.f/divisor(nf));
            float dotfp=0;
            int dot=0,adot=0;
            double exact=0,wd=0,xd=0;
            const double alt=nf==5?29.707044652087017:38.16;
            for (int c=0;c<nc;++c) {
                int code=decode(row,g,c), w=weight(nf,code), xx=x.q[j+c];
                if (traced && trace.codes[idx*nc+c]!=w) throw std::runtime_error("weight code"+name);
                float v=level(nf,code), a=x.x[j+c];
                dot+=w*xx;
                adot+=int(std::nearbyint(v*alt))*xx;
                dotfp=std::fma(v,a,dotfp);
                exact+=double(v)*a;
                xd+=double(v)*xx;
                wd+=double(w)*a;
                m.peak_code_error=std::max(m.peak_code_error,std::abs(w/double(divisor(nf))-v));
            }
            double unit=nf==4?38.16:36.139;
            ref+=exact*sw;
            only_w+=wd*sw/unit;
            only_x+=xd*sw*sx;
            both+=double(dot)*sw*sx/unit;
            other+=double(adot)*sw*sx/alt;
            if (traced) {
                if (trace.dots[idx]!=dot) throw std::runtime_error("int32 group sum "+name+" at "+std::to_string(idx));
                equal(trace.gains[idx],gain,"group scale",idx);
                equal(trace.terms[idx],std::fma(float(dot)*sx,gain,0.f),"reconstruction",idx);
                m.traced++; m.signed_codes+=nc;
            }
            m.groups++; m.peak_dot=std::max(m.peak_dot,long(std::abs(dot)));
            m.negative+=dot<0; m.positive+=dot>0;
            partial=std::fma(float(dot)*sx,gain,partial);
            fpart=std::fma(dotfp,sw,fpart);
            if ((g+1)*nc%384==0) {
                y=g*nc<384?partial:y+partial;
                fp=g*nc<384?fpart:fp+fpart;
                partial=0; fpart=0;
            }
        }
        equal(actual,y,("raw "+name).c_str(),row);
        float cy=corrected(row,token,y), cfp=corrected(row,token,fp);
        equal(updated,cy,("corrected "+name).c_str(),row);
        if (check_fp) {equal(ordinary,fp,("ordinary "+name).c_str(),row); m.fp_checked++;}
        auto sq=[](double u){return u*u;};
        m.rows++; m.eora+=!correction.empty();
        m.base+=sq(ref); m.act+=sq(only_x-ref); m.weights+=sq(only_w-ref);
        m.cross+=sq(both-only_x-only_w+ref); m.both+=sq(both-ref);
        m.alt+=sq(other-ref); m.floating+=sq(double(y)-both);
        m.raw_delta+=sq(double(y)-fp); m.updated_delta+=sq(double(cy)-cfp);
        m.updated_base+=sq(cfp); m.max_error=std::max(m.max_error,std::abs(double(y)-fp));
    }
};
} // namespace audit
