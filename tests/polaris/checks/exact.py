"""Integer and grid invariants for policy17. Single-process, no devices."""
from random import Random
import struct, math
def i24(h): return (h&0x7fffff)-(h&0x800000)
def original(h):
    x=h*34997
    m=x ^ ((x>>7)&511)
    w=(m*56109)&65535
    return (w^(w>>9))&1023,1024+(w>>9)
def new(h,high):
    masks=(0x1fc<<16)|34997
    first=((h>>16)*(masks&0xffff) if high else (h&0xffffff)*34997)&0xffffffff
    mixed=first^((first>>7)&0x1ff)
    z=(i24(mixed)*(-9427*512))&0xffffffff
    top=(z>>16)&(masks>>16);lo=(z>>7)&0xfff
    assert ((lo|top)&3)==0
    return (lo^top)>>2,1024+(top>>2)
for h in range(65536):
    ref=original(h)
    for other in (0,0x80,0x7fff,0xffff):
        assert new(h|(other<<16),False)==new((h<<16)|other,True)==ref
print('All 65,536 trellis inputs agree across low/high packed halves and four neighbor patterns.')
def floatval(b):return struct.unpack('<f',struct.pack('<I',b))[0]
def key(b):
    x=floatval(b)
    if not x>floatval(0xf149f2ca):return 0xfffffffe
    return ((-b)&0xffffffff) if b>>31 else b^0x80000000
rng=Random(191)
for run in range(512):
    if run<256:
        bits=[0,0x80000000]*64
        off=(run*7)%128
        for j in range(9):bits[(off+j)%128]=[0x3f800000,0xbf800000][run%2]
        bits[off]+=1 if not run%2 else -1
        if run%4>=2:bits[(off+66)%128]=0x7f800000
        if run%2:
            for j in range(9,128):bits[(off+j)%128]=0xc0400000
    else: bits=[rng.getrandbits(32) for _ in range(128)]
    keys=list(map(key,bits)); ring=keys+[x+1 for x in keys]; top=[None]*8
    for e,v in enumerate(keys):
        n=sum(x>v for x in ring[e:e+128])
        if n<8:
            assert top[n] is None
            top[n]=e
    if 0xfffffffe in keys:
        assert keys[top[0]]==0xfffffffe
    else:
        assert top==sorted(range(128),key=lambda e:(-floatval(bits[e]),e))[:8]
print('Router rank and fallback agree on 512 vectors including rotated one-ULP ties of both signs.')
for r in [2,3,4]:
    lanes=32 if r==3 else 64
    step=4*(256//lanes)
    count=4*(32*r//lanes)
    tokens=64 if r>2 else 32
    reads=2 if r==4 else 4
    loads=set();stores=set()
    for t in range(256):
        rx=t//reads
        wc=t%reads*(8//reads)
        loads.update((rx,wc+j) for j in range(8//reads))
        if r==3:loads.add((64+t//8,t&7))
        row=t%lanes & ~3
        for k in range(count):
            out=lanes*(k//4)+row+k%4
            assert out==(k//4*(lanes//32)+row//32)*32+(row%32)+(k%4)
            for n in range(tokens//step):stores.add((out,t//lanes*4+t%4+n*step))
    assert loads=={(i,j) for i in range(32*r) for j in range(8)}
    assert stores=={(i,j) for i in range(32*r) for j in range(tokens)}
    assert len(stores)==256*count*(tokens//step)
print('64, 96 INT8 and 128 FP32 row tiles all cover their input weight and output coordinates exactly.')
