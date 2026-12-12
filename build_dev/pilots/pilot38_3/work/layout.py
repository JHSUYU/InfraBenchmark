import sys, alloc
from sim import run
r=int(sys.argv[1]); ks=[int(x) for x in sys.argv[2].split(',')]
# wrap allocator to log
logs=[]
om,orl=alloc.Allocator.malloc,alloc.Allocator.release
def m(self,nb,tag):
    b=om(self,nb,tag); logs.append(('A',tag,b.seg,b.ptr,b.size,self)); return b
def rl(self,b):
    logs.append(('F',b.tag,b.seg,b.ptr,b.size,self)); orl(self,b)
alloc.Allocator.malloc=m; alloc.Allocator.release=rl
A,stg,al=run(r)
base={}
for kind,tag,seg,ptr,sz,_ in logs:
    base.setdefault(seg,None)
segbase={}
for kind,tag,seg,ptr,sz,_ in logs:
    if seg not in segbase: segbase[seg]=ptr
for kind,tag,seg,ptr,sz,_ in logs:
    k,n=tag
    if k in ks:
        e=stg[(k,n)]
        where = 'pre' if e['pre'] else 'f%d'%e['flush']
        print(kind,'k=%d'%k,where,n,'seg%d off=%d size=%d'%(seg,ptr-segbase[seg],sz))
