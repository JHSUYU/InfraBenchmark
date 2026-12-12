import sys
import alloc_sim as A
from alloc_sim import *
GPB=20971520-2*OPTSZ-X
BASE=[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',GPB)]}]
rank=int(sys.argv[1]); step=int(sys.argv[2]); blk=int(sys.argv[3]); segrev = len(sys.argv)>4
R,P,ev=build_events(rank)
if segrev:
    def malloc(self,nm,size,t):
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
Al=A.Alloc(BASE)
curF='F0'; fc=0
names={f's{step}.blocks.{blk}.fc2.weight',f's{step}.blocks.{blk}.fc1.weight',f's{step}.blocks.{blk}.attn.in_proj_weight'}
show=False
def state():
    out=[]
    for si,seg in enumerate(Al.segs):
        for b in seg:
            if b[1]>=X and b[2]!='alloc' or (b[3] and b[1]>=X):
                out.append(f"S{si}+{(b[0]-seg[0][0])//512}:{b[1]}:{b[2]}:{b[3] or ''}")
    return '  '.join(out)
for (t,o,kind,args) in ev:
    if kind=='alloc':
        nm,size,op=args; a=Al.malloc(nm,size,t); tag=f"alloc {nm} size={size} -> {a}"
    elif kind=='free':
        nm=args[0]; Al.free(nm,t); tag=f"free {nm}"
    elif kind=='defer':
        nm,c=args; Al.defer(nm,c); tag=f"defer {nm} until {c:.0f}"
    elif kind=='realloc':
        c=args[0]; fc+=1; nf=f'F{fc}'; a=Al.malloc(nf,X,t); Al.defer(curF,c); tag=f"realloc {nf} -> {a}; defer {curF} until {c:.0f}"; curF=nf
    if kind in('alloc','free') and args[0]==f's{step}.blocks.{blk}.fc2.weight' and kind=='alloc': show=True
    if show:
        print(f"t={t:.0f} {tag}\n     {state()}")
    if kind=='alloc' and args[0]==f's{step}.blocks.{blk}.attn.in_proj_weight': break
