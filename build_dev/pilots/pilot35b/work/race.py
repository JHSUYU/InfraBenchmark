from parse import *
from names import names
N=names()
for r in range(4):
    recs=load(r)
    p=pushes(recs)
    for idx,(i,nxt) in enumerate(p):
        step=idx//82; k=idx%82
        n=recs[nxt]
        if not (n['type']=='op' and n['name']=='aten::copy_' and n['stream']==22): continue
        C=n
        tpush=recs[i]['t_us']
        later=[x for x in recs[i+1:] if x['type']=='op' and x['stream']==7 and x['t_start_us']<C['t_end_us']]
        if later:
            print(f"r{r} s{step} {N[k]:30s} C=[{C['t_start_us']},{C['t_end_us']}]", [(x['seq'],x['name'],x['t_start_us'],x['t_end_us']) for x in later][:6], len(later))
