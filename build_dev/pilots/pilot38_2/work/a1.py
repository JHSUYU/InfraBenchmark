import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
from lab import *
for rank in range(4):
    recs=load(rank)
    for st,(a,b) in enumerate(steps(recs)):
        ps=pushes(recs,a,b)
        for n,(pi,ci) in zip(NAMES,ps):
            if not (n.endswith('fc1.weight') or n.endswith('fc2.weight')): continue
            c=recs[ci]
            # s7 ops issued after push that start before copy end
            early=[]
            for k in range(pi+2,b):
                q=recs[k]
                if q['type']=='op' and q['stream']==7:
                    if q['t_start_us']<=c['t_end_us']:
                        early.append((q['seq'],q['name'],q['t_start_us'],q['t_end_us']))
                    if q['t_start_us']>c['t_end_us']+1e6: break
            print(rank,st,n,'copy',c['seq'],c['t_start_us'],c['t_end_us'],'early s7:',[(e[0],e[1].split('::')[1]) for e in early][:8], len(early))
