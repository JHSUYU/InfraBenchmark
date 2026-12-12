from parse import load, pushes
from names import names
import collections
N=names()
for r in range(4):
    recs=load(r); P=pushes(recs)
    d=collections.defaultdict(list)
    for j,(i,nxt) in enumerate(P):
        n=N[j%82]; c=recs[nxt]
        if c['type']=='op' and c['name']=='aten::copy_':
            kind='fc' if ('fc1.weight' in n or 'fc2.weight' in n) else ('outw' if 'out_proj.weight' in n else 'small')
            d[kind].append(c['t_end_us']-c['t_start_us'])
    print(r,{k:(min(v),sorted(v)[len(v)//2],max(v)) for k,v in d.items()})
