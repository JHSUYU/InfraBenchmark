import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
from lab import *
qs=[(3,5,'blocks.2.attn.in_proj_weight'),(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
for st in (5,3,1,2):
    for t in ('blocks.4.fc2.weight','blocks.0.fc2.weight','blocks.4.fc1.weight','blocks.5.fc1.weight'):
        for r in range(4): qs.append((r,st,t))
cache={}
for rank,st,name in qs:
    if rank not in cache: cache[rank]=load(rank)
    recs=cache[rank]
    a,b=steps(recs)[st]
    ps=pushes(recs,a,b)
    idx=NAMES.index(name)
    pi,ci=ps[idx]
    if ci is None:
        print(rank,st,name,'no copy'); continue
    c=recs[ci]
    print(f'== r{rank} s{st} {name} push@{recs[pi]["seq"]} copy seq {c["seq"]} [{c["t_start_us"]},{c["t_end_us"]}]')
    # list subsequent s7 large ops: mm (second of pair), copy_ elementwise, cat (first of pair in MHA)
    n=0
    for k in range(pi+2,b):
        q=recs[k]
        if q['type']=='op' and q['stream']==7 and q['name'] in ('aten::mm','aten::copy_','aten::cat','aten::embedding_dense_backward','aten::add'):
            rel = 'BEFORE' if q['t_end_us']<c['t_start_us'] else ('AFTER' if q['t_start_us']>c['t_end_us'] else 'OVERLAP')
            print(f'    {q["seq"]} {q["name"]} [{q["t_start_us"]},{q["t_end_us"]}] {rel} k={",".join(x[:25] for x in q["kernels"])}')
            n+=1
            if q['t_start_us']>c['t_end_us']: break
