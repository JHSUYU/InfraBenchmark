import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/work')
from layout import *
from extract import extract
from collections import defaultdict
order=push_order(); CH=chunks(order)
d=defaultdict(list)
for r in range(4):
    for s,st in extract(r).items():
        if s==1: continue
        for k,c in enumerate(st['chunks'][:9]):
            for p,op in zip(CH[k],c['push']):
                d[p].append(op['t_end_us']-op['t_start_us'])
for p in order[:-1]:
    v=d[p]; print(f'{p:34s} {SIZE[p]:8d} mean={sum(v)/len(v):5.2f} min={min(v)} max={max(v)}')
