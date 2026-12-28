"""Inspect or compare Pascal V4 binary trace captures and strict proof sectors."""
import hashlib, struct, sys
from pathlib import Path


def parse(data):
    r=struct.unpack('<6969I',data)
    version,source,fixture,seed,picks,proposals,rounds,copies=r[:8]
    assert version==1 and picks==193 and rounds<=192 and proposals<=192*7
    ids=r[8:201]
    rng=r[201:825]
    start=825+192*7*3
    d=r[825:start]
    assert not any(d[proposals*3:])
    draft=[list(d[k:k+3]) for k in range(0,proposals*3,3)]
    assert all(k<7 for k,_,_ in draft)
    schedule=[]
    used=0
    for j in range(rounds):
        at=start+11*j
        n,accepted,nxt,*tokens=r[at:at+11]
        assert 1<=accepted<=n<=8 and not any(tokens[n:])
        assert list(ids[used:used+accepted])==tokens[:accepted]
        if accepted<n:assert tokens[accepted]!=nxt
        used+=accepted
        assert ids[used]==nxt
        schedule.append([n,accepted,nxt,*tokens[:n]])
    assert used==192 and not any(r[start+rounds*11:])
    return dict(source=source,fixture=fixture,seed=seed,copied=copies,
                ids=list(ids),rng=list(rng),draft=draft,schedule=schedule)


def proof(p):
    with p.open('rb') as f:
        parts={}
        for k,n in [('draft',12*(2304*5+6*512)),('logits',152*200058),('sample',152),('rng',624)]:
            h=hashlib.sha256()
            size=n*4
            while size:
                b=f.read(min(1<<20,size))
                assert b,k
                h.update(b)
                size-=len(b)
            parts[k]=h.hexdigest()
        assert not f.read(1)
        return parts


def main(kind,a,b):
    if kind=='proof':
        import json
        expected=json.loads(a.read_bytes())['sha256']
        actual=proof(b)
        assert expected==actual,actual
    else:
        assert kind=='record'
        r,s=[parse(p.read_bytes()) for p in (a,b)]
        for k in ('ids','rng','draft','schedule'):
            for i,(x,y) in enumerate(zip(r[k],s[k],strict=True)):
                assert x==y,(k,i,x,y)
        assert r['copied']==s['copied']
        if r!=s:print('header metadata differs',[(k,r[k],s[k]) for k in r if r[k]!=s[k]])
    print('PASS',kind,a,b)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
