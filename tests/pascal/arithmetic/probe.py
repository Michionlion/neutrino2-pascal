"""Make a sidecar with visible intermediate results, leaving stock binaries alone."""
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
import build
if os.getenv("CUDA_TOOL_ROOT"):
    build.ROOT=Path(os.environ["CUDA_TOOL_ROOT"])


def once(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


def source():
    s = (ROOT / 'src/n2_kernels.cu').read_text()
    p = s.index('__device__ __forceinline__ uint32_t prmt32(', s.index('constexpr int TRELLIS_SEL_BITS = 4;'))
    setup = s[:s.index('__device__ __forceinline__ uint16_t f2h(')] + '\n#endif\n' + s[p:s.index('\n}', p)+2]
    q = s[s.index('extern "C" __global__ void n2_dense_quant('):s.index('// Round NF4 centroids at')]
    q = once(q, 'n2_dense_quant(float* x, int groups)', 'observe_quant(float* x, int groups, float* meta)')
    q = once(q, '__syncwarp();', 'if (!lane) { meta[2*g]=a; meta[2*g+1]=inv; }\n    __syncwarp();')
    d = s[s.index('// Round NF4 centroids at'):s.index('// Stage three quantized groups')]
    d = once(d, 'float (*part)[NT])', 'float (*part)[NT], int* dots, int* codes, float* gains)')
    d = once(d, 'int v = sum[r][t];', '''if (codes && !t) {
                        int* row = codes + ((tile0*32 + lane)*NG + g)*(NC/4) + ch*8 + h*4;
                        for (int j=0;j<4;++j) row[j]=w[r][j];
                    }
                    int v = sum[r][t];''')
    d = once(d, 'for (int t = 0; t < NT; ++t) part[r][t] =', '''for (int t = 0; t < NT; ++t) {
            int i = (tile0*32 + lane)*NG + g;
            dots[i]=sum[r][t]; gains[i]=scale;
        }
        for (int t = 0; t < NT; ++t) part[r][t] =''')
    wrappers = ''
    for cols,nf in [(2304,4),(2304,5),(3072,4)]:
        groups = cols//(128 if nf == 4 else 64)
        wrappers += f'''
extern "C" __global__ void observe_{cols}_{nf}(const void* pay,const uint16_t* sc,const float* x,
                                              int* dots,int* codes,float* gains,float* terms) {{
    constexpr int groups={groups};
    int g=blockIdx.x%groups, tile=blockIdx.x/groups, lane=threadIdx.x;
    const float* a=x+128*(g/{1 if nf==4 else 2});
    __shared__ int4 inputs[1][8];
    reinterpret_cast<int*>(inputs)[lane]=reinterpret_cast<const int*>(a)[lane];
    __syncwarp();
    float sx[1]={{a[32]}},part[1][1]={{}};
    dense_i8_group<1,1,{cols},{str(nf==5).lower()}>(pay,sc,tile,g,inputs,sx,{0 if nf==4 else '(g&1)*4'},part,dots,codes,gains);
    terms[(tile*32+lane)*groups+g]=part[0][0];
}}
'''
    masks = [line for line in d.splitlines() if 'const uint32_t masks =' in line]
    assert len(masks)==1
    exhaustive = '''
extern "C" __global__ void observe_tables(int* outputs, int nf) {
    int i=blockIdx.x*32+threadIdx.x, lane=threadIdx.x;
    MASK
    outputs[i]=nf==4 ? dense_nf4_i8(i) : dense_nf5_i8(i,i>>16,masks);
}
'''.replace('    MASK',masks[0])
    return '\n'.join([setup,q,d,wrappers,exhaustive])


if __name__=='__main__':
    assert os.environ['N2_EXCLUSIVE_GPU']=='1'
    path=Path(os.environ['AUDIT'])
    shutil.copyfile(ROOT/'src/n2_launch.h',path/'n2_launch.h')
    (path/'probe.cu').write_text(source())
    build.compile_cuda_kernels(path/'probe.cu',path/'probe.ptx',path/'probe.cubin')
    ptx=(path/'probe.ptx').read_text()
    assert 'dp4a.s32.s32' in ptx and 'div.approx.ftz.f32' in ptx
    print('actual packed operations',ptx.count('dp4a.s32.s32'),flush=True)
