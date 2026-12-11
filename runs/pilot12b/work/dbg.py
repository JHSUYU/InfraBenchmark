import sys
from alloc import Alloc
from parse import parse, owned_in_bucket
from buckets import numel
r=int(sys.argv[1]); mm=int(sys.argv[2])
M=parse(r)
A=Alloc()
prev=None
B0=1<<40
def show(A):
    out=[]
    for small in (True,False):
        segs={}
        for b in A.pools[small]:
            segs.setdefault(b.seg,[]).append((b.ptr,b.size))
        out.append((small,{k:sorted((p-B0,s) for p,s in v) for k,v in segs.items()}))
    return out
for m in range(18):
    if m%3==0 and m!=0: continue
    for b,f in enumerate(M[m]['flushes']):
        for p in owned_in_bucket(r,b):
            if m==mm: print('  free pools before alloc:',show(A)[0])
            blk=A.malloc(numel[p]*4)
            if m==mm: print(f"ALLOC {p:30s} {numel[p]*4:8d} -> seg{blk.seg} off {blk.ptr-B0}")
            if prev is not None: A.free(prev)
            prev=blk
