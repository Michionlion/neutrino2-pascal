// Native Pascal arithmetic controls. The model is not needed for these tests.
#include "device.h"
using namespace audit;

static void boundaries(Device& d) {
    QuantStats tests;
    // Cover every maximum lane, all packed byte positions, both signs and extrema.
    for (int n:{1,2,3,4,5,7,8,9,13,16,17,18,23,24,25,53,54,55,127,128,129,255,256,257}) {
        vector<float> x(n*128);
        for (int g=0;g<n;++g) {
            float a=std::ldexp(1.f, (g%100)-25);
            for (int i=0;i<128;++i) x[g*128+i]=a*float((i*37+g)%251-125)/127;
            x[g*128+g%128]=(g&1)?a:-a;
        }
        d.quantize(x,tests);
    }
    const float threshold=1.e-12f;
    vector<float> peaks={0.f,-0.f,std::numeric_limits<float>::denorm_min(),std::numeric_limits<float>::min(),
        std::nextafter(threshold,0.f),threshold,std::nextafter(threshold,1.f),1.e-9f,1.e-4f,1.f,3.f,
        77.f,127.f,1023.f,1.e16f,1.e24f,1.e30f,0x1p125f,0x1p126f};
    vector<float> x(peaks.size()*128);
    for (size_t p=0;p<peaks.size();++p) {
        float a=peaks[p];
        x[128*p]=a; x[128*p+1]=-a;
        for (int i=2;i<128;++i) x[p*128+i]=float(double(a)*((i&1)?1.:-1.)/(i*2));
    }
    d.quantize(x,tests);
    tests.print("edges");
    // All halfway cases on a power-of-two multiplier, with neighbors on both sides.
    for (float a:{127.f, 1.f, 3.1415927f}) {
        QuantStats ties;
        vector<float> y(6*128);
        for (int k=0;k<6;++k) {
            y[k*128+127]=a;
            for (int i=0;i<127;++i) {
                float h=float((i+.5)*double(a)/127.);
                if (k%3==0) h=std::nextafter(h,0.f);
                if (k%3==2) h=std::nextafter(h,a);
                y[k*128+i]=k>=3?-h:h;
            }
        }
        auto got=d.quantize(y,ties);
        if (a==127.f) {
            for (int j=0;j<127;++j) {
                expect(got.q[128+j]==(j+(j&1)) && got.q[4*128+j]==-(j+(j&1)),"nearest-even ties");
                expect(got.q[j]==j && got.q[256+j]==j+1,"neighbors");
            }
        }
        printf("tie_max %.9g ",a); ties.print("ties");
    }
    QuantStats random;
    std::mt19937 rng(738);
    vector<float> z(128*16385);
    for (size_t i=0;i<z.size();++i) {
        int exponent=int((i/128)%141)-38;
        z[i]=std::ldexp(float(int(rng()%2000001)-1000000)/1000000,exponent);
        if (i%128==0 && (i/128)%3==1) z[i]*=100000;
    }
    d.quantize(z,random);
    random.print("random");
    QuantStats big;
    for (auto a:{std::nextafter(0x1p126f,std::numeric_limits<float>::infinity()),0x1p127f,std::numeric_limits<float>::max()}) {
        vector<float> u(128);
        u[0]=a; u[1]=-a; u[2]=a/2;
        auto got=d.quantize(u,big);
        printf("extreme a %.9g scale %.9g q=%d,%d,%d ideal=127,-127,64\n",a,got.gain[0],int(got.q[0]),int(got.q[1]),int(got.q[2]));
    }
    big.print("extreme");
}

int main(int argc,char** argv) try {
    expect(argc==2 && getenv("N2_EXCLUSIVE_GPU"),"edges SIDECAR.cubin in slot");
    setvbuf(stdout,nullptr,_IOLBF,0);
    GpuContext g;
    g.init();
    g.load_module(g_n2_native,g_n2_native_len,nullptr,0);
    Device dev(g,argv[1]);
    dev.check_tables();
    boundaries(dev);
    puts("PASS table, quantization, packing and guard checks in the normal reciprocal range");
    return 0;
} catch(const std::exception& err) {
    fprintf(stderr,"FAIL %s\n",err.what());
    return 1;
}
