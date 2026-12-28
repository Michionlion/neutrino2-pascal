#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace oracle {
using std::vector;
using std::string;
using U = uint32_t;
using Byte = int8_t;

inline void expect(bool v, const string& why) {
    if (!v) throw std::runtime_error(why);
}
inline U bits(float f) { return std::bit_cast<U>(f); }
inline float as_float(U x) { return std::bit_cast<float>(x); }
inline int signed_byte(U word, int i) {
    int b = (word >> (8*i)) & 255;
    return b < 128 ? b : b-256;
}
inline void equal(float got, float want, const char* name, int i) {
    if (bits(got) != bits(want) || !std::isfinite(got)) {
        std::fprintf(stderr, "%s[%d] got %.9g (%08x) want %.9g (%08x)\n",
                     name, i, got, bits(got), want, bits(want));
        throw std::runtime_error(name);
    }
}

// Positive halves of the ordinary FP16 centroids in increasing order, no integer LUT.
inline float level(int nf, int code) {
    static constexpr float nf4[] = {.12841796875f,.387939453125f,.65673828125f,.9423828125f,
        1.255859375f,1.6181640625f,2.068359375f,2.732421875f};
    static constexpr float nf5[] = {.06597900390625f,.1983642578125f,.331787109375f,.46728515625f,
        .60546875f,.748046875f,.8955078125f,1.0498046875f,1.212890625f,1.3876953125f,1.5771484375f,
        1.7880859375f,2.029296875f,2.318359375f,2.69140625f,3.26171875f};
    int m = 1 << (nf-1);
    auto table = nf == 4 ? nf4 : nf5;
    return code >= m ? table[code-m] : -table[m-1-code];
}
inline float divisor(int nf) { return nf == 4 ? 38.16f : 36.139f; }
inline int weight(int nf, int code) {
    return int(std::nearbyint(double(level(nf,code)) * (nf == 4 ? 38.16 : 36.139)));
}
inline float half(uint16_t h) {
    int exponent = (h >> 10) & 31, fraction = h & 1023;
    if (exponent == 31) throw std::runtime_error("nonfinite half");
    float v = exponent ? std::ldexp(float(1024+fraction),exponent-25) : std::ldexp(float(fraction),-24);
    return h >> 15 ? -v : v;
}
inline float ftz(float x) { return std::abs(x) < std::numeric_limits<float>::min() ? std::copysign(0.f,x) : x; }
struct QuantStats {
    long groups=0, values=0, gt=0, ftz_inv=0, ties=0, div_diff=0, rcp_diff=0;
    long direct_bytes=0, rcp_bytes=0, double_bytes=0, ties_moved=0;
    long positive=0, negative=0, zeros=0;
    unsigned ulps=0;
    double closest=0, largest=0;
    void print(const char* scope) const {
        printf("quant %s groups %ld values %ld positive %ld negative %ld zero %ld max %.9g "
               "active %ld above_fast_range %ld inv_ULP_max %u inv_diff_div %ld inv_diff_rcp %ld "
               "byte_diff_div %ld byte_diff_rcp %ld byte_diff_double %ld half_ties %ld "
               "ties_moved %ld max_flip_distance %.9g\n",scope,groups,values,positive,negative,zeros,largest,
               gt,ftz_inv,ulps,div_diff,rcp_diff,direct_bytes,rcp_bytes,double_bytes,ties,ties_moved,closest);
    }
};
struct Inputs {
    vector<float> x, gain;
    vector<Byte> q;
    // The CPU chooses each maximum and scale. The measured CUDA reciprocal must
    // be close to correctly rounded division. Only near ties may change a byte.
    void check(const vector<float>& src, const vector<U>& packed, const vector<float>& meta, QuantStats& st) {
        expect(src.size()%128==0 && src.size()==packed.size() && meta.size()*64==src.size(), "quant sizes");
        x=src; gain.resize(x.size()/128); q.resize(x.size());
        for (size_t g=0;g<gain.size();++g) {
            auto at=g*128;
            float a=0;
            for (int j=0;j<128;++j) {
                float v=x[at+j];
                if (!std::isfinite(v)) throw std::runtime_error("nonfinite input");
                a=std::max(a,std::abs(ftz(v)));
            }
            st.groups++; st.largest=std::max(st.largest,double(a));
            equal(meta[g*2],a,"absmax",g);
            gain[g]=ftz(a*(1.f/127.f));
            equal(as_float(packed[at+32]),gain[g],"gain",g);
            for (int j=33;j<128;++j)
                if (packed[at+j]!=bits(x[at+j])) throw std::runtime_error("overwrote tail");
            const bool active=a>1.e-12f;
            float inv=meta[g*2+1], direct=active?127.f/a:0.f, recip=active?ftz(1.f/a)*127.f:0.f;
            double exact=active?127./double(a):0.;
            st.gt+=active;
            bool large=a>0x1p126f;
            if (large) ++st.ftz_inv;
            else {
                unsigned ulp=std::max(bits(direct),bits(inv))-std::min(bits(direct),bits(inv));
                st.ulps=std::max(ulp,st.ulps);
                if (ulp>2 || (!active && inv!=0.f)) throw std::runtime_error("inverse error over two ULP");
                st.div_diff+=direct!=inv;
                st.rcp_diff+=recip!=inv;
            }
            for (int j=0;j<128;++j) {
                float v=ftz(x[at+j]);
                int actual=signed_byte(packed[at+j/4],j%4);
                int want=int(std::nearbyint(v*inv));
                if (want!=actual || actual < -127 || actual > 127) {
                    fprintf(stderr,"quant mismatch group %zu input %d x %.9g a %.9g inv %.9g got %d want %d\n",g,j,v,a,inv,actual,want);
                    throw std::runtime_error("signed activation");
                }
                st.values++; st.positive+=actual>0; st.negative+=actual<0; st.zeros+=actual==0;
                q[at+j]=Byte(want);
                if (large) continue;
                int d=int(std::nearbyint(v*direct)), r=int(std::nearbyint(v*recip));
                int real=int(std::nearbyint(double(v)*exact));
                double eps=std::abs(std::abs(double(v)*exact-real)-.5);
                st.ties+=(eps==0);
                st.direct_bytes+=actual!=d; st.rcp_bytes+=actual!=r; st.double_bytes+=actual!=real;
                if (actual!=d || actual!=r || actual!=real) {
                    if (std::abs(actual-real)>1 || eps>4.e-5) throw std::runtime_error("activation changed away from a rounding boundary");
                    st.closest=std::max(st.closest,eps);
                    st.ties_moved+=eps==0;
                }
            }
        }
    }
};
} // namespace oracle
