"""Find the exact least-squares signed-byte scale for equally weighted finite tables."""
import math
from pathlib import Path

def analyze(tbl, used):
    # At each half-integer breakpoint an integer assignment changes. Between two
    # breakpoints the objective is a quadratic in 1/s with a closed-form minimum.
    x = [v for v in tbl if v > 0]
    def info(s):
        w = [round(v * s) for v in x]
        return (math.sqrt(sum((v-i/s)**2 for v,i in zip(x,w))/sum(v*v for v in x)),s,w)
    upper = math.nextafter(127.5 / max(x), 0.0)
    edges = sorted({0.0,upper}|{(i+.5)/v for v in x for i in range(127) if (i+.5)/v < upper})
    best = limited = info(used)
    for lo,hi in zip(edges,edges[1:]):
        w = info((lo+hi)*0.5)[2]
        if any(w):
            opt = sum(i*i for i in w)/sum(i*v for i,v in zip(w,x))
            best = min(best,info(max(lo,min(hi,opt))))
            if hi>=30:
                limited = min(limited,info(max(30,lo,min(hi,opt))))
    print('chosen',info(used),'optimum',best,'fixed endpoint',info(127/max(x)))
    w = info(used)[2]
    print('fixed table optimum',sum(i*i for i in w)/sum(i*v for i,v in zip(w,x)),'best above 30',limited)
    assert best[0]<=info(used)[0]<info(127/max(x))[0]

if __name__=='__main__':
    text=Path('src/n2_kernels.cu').read_text()
    for n,s in [(4,38.16),(5,36.139)]:
        table=text.split(f'__constant__ float c_NF{n}[')[1].split('{')[1].split('}')[0]
        x=[float(v.strip().removesuffix('f')) for v in table.strip().split(',')]
        assert len(x)==1<<n and x==[-t for t in reversed(x)]
        print(f'NF{n} relative centroid L2, multiplier, positive levels')
        analyze(x,s)
