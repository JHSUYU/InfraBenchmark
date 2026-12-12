import alloc_sim as A
from alloc_sim import *
import collections
GPB=20971520-2*OPTSZ-X
BASE=[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',GPB)]}]
asked_local=[(3,2,'blocks.4.fc2.weight'),(0,3,'blocks.3.fc1.weight'),(1,6,'blocks.1.fc1.weight'),(2,4,'blocks.2.fc1.weight'),(2,7,'blocks.1.fc2.weight'),(0,1,'blocks.4.fc1.weight')]
asked_app=[(4,'blocks.3.fc1.weight'),(0,'blocks.4.fc2.weight'),(7,'blocks.4.fc1.weight'),(4,'blocks.5.fc2.weight')]
orig_process=A.Alloc.process
def run_variant(tag, delta=0.0, segdir=1):
    def process(self,t):
        return orig_process(self,t+delta)
    A.Alloc.process=process
    orig_malloc=A.Alloc.malloc
    if segdir<0:
        def malloc(self,nm,size,t):
            # emulate decreasing segment addresses
            self.process(t)
            best=None
            for si,seg in enumerate(self.segs):
                for bi,b in enumerate(seg):
                    if b[2]=='free' and b[1]>=size:
                        key=(b[1],b[0])
                        if best is None or key<best[0]: best=(key,si,bi)
            if best is None:
                base=-(len(self.segs)+1)*(SEG+(1<<30))
                self.segs.append([[base,SEG,'free',None]])
                si=len(self.segs)-1; bi=0
            else: _,si,bi=best
            seg=self.segs[si]; b=seg[bi]; rem=b[1]-size
            if rem>KSMALL:
                seg.insert(bi+1,[b[0]+size,rem,'free',None]); b[1]=size
            b[2]='alloc'; b[3]=nm
            return (b[0],b[1])
        A.Alloc.malloc=malloc
    res={r:analyze(r,BASE) for r in range(4)}
    A.Alloc.malloc=orig_malloc; A.Alloc.process=orig_process
    cnt=collections.Counter((k[1].split('.')[-2],v[0]) for r in res for k,v in res[r].items())
    line=[res[r][(s,n)][0][0] for (r,s,n) in asked_local]+['|']+[''.join(res[r][(s,n)][0][0] for r in range(4)) for (s,n) in asked_app]
    print(f"{tag:12s}",dict(cnt),' '.join(line))
    return res
for d in [0,-50,-20,-5,5,20,50,200]:
    run_variant(f"delta={d}",delta=d)
run_variant("segrev",segdir=-1)
