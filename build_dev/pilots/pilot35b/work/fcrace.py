from parse import *
from names import names
N=names()
R={r:load(r) for r in range(4)}
P={r:pushes(R[r]) for r in range(4)}
def rel(C,x):
    if x['t_end_us']<=C['t_start_us']: return 'BEFORE'
    if x['t_start_us']>=C['t_end_us']: return 'after'
    return 'OVERLAP'
for r in range(4):
    recs=R[r]
    for idx,(i,nxt) in enumerate(P[r]):
        step,k=divmod(idx,82)
        if not N[k].endswith(('fc1.weight','fc2.weight')): continue
        C=recs[nxt]
        # stream-7 S-writers after push: mm with 'nt' or 'tn'? list all mm and copy_ on stream 7 until C end
        later=[x for x in recs[i+1:] if x['type']=='op' and x['stream']==7 and x['name'] in ('aten::mm','aten::copy_','aten::cat','aten::add','aten::clone') ]
        out=[]
        for x in later[:12]:
            rl=rel(C,x)
            if rl=='after': break
            out.append(f"{x['seq']}:{x['name'][6:]}:{rl}")
        print(f"r{r} s{step} {N[k]:20s} C={C['t_start_us']:.0f}-{C['t_end_us']:.0f}", ' '.join(out))
