import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import alloc_sim
from alloc_sim import *
class Alloc2(alloc_sim.Alloc):
    def __init__(self, init):
        self.segs=[]; self.next_addr=0; self.pending=[]
        self.add_segment(init[1]); self.add_segment(init[0])
def trace(rank, AllocCls, steps_show):
    recs, acts = extract(rank)
    A = AllocCls(default_init())
    out=[]
    for x in acts:
        k=x['kind']
        if k=='malloc':
            b=A.malloc(x['size'],x['tag'],x['t'])
            if x['step'] in steps_show: out.append(f"{x['t']:.1f} MALLOC {x['tag']:<38s} -> {b.addr} sz{b.size}")
        elif k=='free':
            b=A.find(x['tag']); a=b.addr; m=A.free(x['tag'],x['t'])
            if x['step'] in steps_show: out.append(f"{x['t']:.1f} FREE {x['tag']:<38s} {a} -> {m.addr}+{m.size}")
        else:
            b=A.find(x['tag']); A.dfree(x['tag'],x['t'],x['done'])
            if x['step'] in steps_show: out.append(f"{x['t']:.1f} DFREE {x['tag']:<38s} {b.addr} done {x['done']}")
    return out
r=int(sys.argv[1]); s=[int(v) for v in sys.argv[2].split(',')]
a=trace(r, alloc_sim.Alloc, s); b=trace(r, Alloc2, s)
open(f'cmp_v1_r{r}.txt','w').write('\n'.join(a)); open(f'cmp_v2_r{r}.txt','w').write('\n'.join(b))
