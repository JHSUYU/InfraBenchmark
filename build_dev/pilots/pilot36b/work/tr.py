import sys; sys.path.insert(0,'.')
import run as R
from sim import Pool
r=int(sys.argv[1]); s=int(sys.argv[2]); v=sys.argv[3]
orig_malloc=Pool.malloc
logs=[]
def m(self,name,size,t):
    b=orig_malloc(self,name,size,t)
    if name.startswith(f's{s}_'):
        fl=[(sz,p-(1<<30)) for (sz,p,_,bb) in self.fl if sz>=size][:6]
        logs.append(f"{t:12.1f} ALLOC {name:40s} ptr={b.ptr-(1<<30):9d} bsz={b.size:8d} free>={fl}")
    return b
orig_free=Pool.free
def f(self,name,t):
    b=self.byname[name]
    if name.startswith(f's{s}_'): logs.append(f"{t:12.1f} FREE  {name:40s} ptr={b.ptr-(1<<30):9d} bsz={b.size}")
    orig_free(self,name,t)
orig_fp=Pool.free_pending
def fp(self,name,t,complete):
    b=self.byname[name]
    if name.startswith(f's{s}_'): logs.append(f"{t:12.1f} FREEP {name:40s} ptr={b.ptr-(1<<30):9d} bsz={b.size} until {complete:.1f}")
    orig_fp(self,name,t,complete)
Pool.malloc=m; Pool.free=f; Pool.free_pending=fp
R.run(r,v)
print('\n'.join(logs))
