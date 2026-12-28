"""Verify native arithmetic coverage and aggregate squared projection errors."""
import json
import math
import re
import sys
from pathlib import Path

FIELDS={'query4','gate4','relative4','key4','key5','value4','value5','output4'}
EXPECTED={0,1,2,3,4,5,6,7,8,9,12,13,14,15,16,17,257}


def fields(line):
    words=line.split()[2:]
    assert len(words)%2==0
    return {k:float(v) if re.search('[.eE]',v) else int(v) for k,v in zip(words[::2],words[1::2])}


def totals(src):
    keys=next(iter(src.values())).keys()
    return {key:(max if key.startswith(('peak','max','inv_ULP')) else sum)(r[key] for r in src.values()) for key in keys}


def percentages(x):
    def ratio(k,base='base2'):
        return 100*math.sqrt(x[k]/x[base])
    return dict(activation=ratio('act2'),weight=ratio('weight2'),interaction=ratio('cross2'),
                all=ratio('both2'),roundoff=ratio('floating2'),vs_ordinary=ratio('raw2'),
                corrected=ratio('residual2','corrected_base2'),other=ratio('alt2'))


def native(paths,complete):
    data={k:{} for k in sorted(FIELDS)}
    widths=[]
    counts=[]
    for p in paths:
        lines=p.read_text().splitlines()
        assert lines[-1].startswith('PASS all observed')
        begin=[(k,int(w),int(a)) for k,w,a in re.findall(r'^begin (\w+) (\d+) at (\d+)$','\n'.join(lines),re.M)]
        success=[(k,int(w),int(a)) for k,w,a in re.findall(r'^PASS (\w+) (\d+) at (\d+) launches \d+$','\n'.join(lines),re.M)]
        assert begin and begin==success
        widths.extend(0 if k=='decode' else w for k,w,a in success)
        matrix={l.split()[1]:fields(l) for l in lines if l.startswith('measure ')}
        quant=[fields(l) for l in lines if l.startswith('quant live ')]
        assert len(quant)==1 and set(matrix)==FIELDS
        assert not quant[0]['above_fast_range'] and quant[0]['inv_ULP_max']<=2
        counts.append(quant[0])
        for k,metrics in matrix.items():
            n=64 if k.endswith('5') else 128
            assert metrics['rows']==metrics['fp_checked']>0
            assert metrics['groups']==metrics['rows']*(3072 if k=='output4' else 2304)//n
            assert metrics['groups']>=metrics['dp4a_groups']>0
            assert metrics['signed_codes']==metrics['dp4a_groups']*n
            assert bool(metrics['eora'])==(k in ('query4','output4'))
            assert metrics['pos'] and metrics['neg'] and metrics['peak_dot']<=(118 if n==64 else 104)*n*127
            data[k][p.name]=metrics
    if complete:
        assert set(widths)==EXPECTED and len(widths)==len(EXPECTED),widths
    stats={k:totals(v) for k,v in data.items()}
    stats['total']=totals(stats)
    quant=totals(dict(enumerate(counts)))
    quant['max']=max(c['max'] for c in counts)
    assert quant['positive']+quant['negative']+quant['zero']==quant['values']
    ratios={k:percentages(s) for k,s in stats.items()}
    print("projection     rows   DP4A groups   activation   weight   combined   rounding  updated  alternate")
    for k,m in stats.items():
        r=ratios[k]
        print(f"{k:10s} {m['rows']:9d} {m['dp4a_groups']:11d}     {r['activation']:8.5f}"
              f" {r['weight']:8.5f}  {r['all']:8.5f}   {r['roundoff']:8.6f} {r['corrected']:8.5f} {r['other']:8.5f}")
    print('input groups',quant['groups'],'values',quant['values'],'direct division byte changes',quant['byte_diff_div'])
    print('signed weights',stats['total']['signed_codes'],'corrected rows',stats['total']['eora'])
    return dict(widths=widths,quant=quant,metrics=stats,percent=ratios)


if __name__=='__main__':
    root,*logs=map(Path,sys.argv[1:])
    report=native([root/name for name in logs],True)
    (root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
