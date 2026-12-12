import json,sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
from pushes import load,steps,pushes
from names import push_names
NAMES=push_names()
want=sys.argv[1] if len(sys.argv)>1 else 'fc'
for r in range(4):
    recs=load(r)
    for k,(a,b) in enumerate(steps(recs)):
        ps=pushes(recs,a,b)
        for n,(i,j,opn) in enumerate(ps):
            name=NAMES[n]
            if want not in name: continue
            if opn!='aten::copy_': continue
            c=recs[j]
            # s7 ops issued after the copy (host order) that started before the copy ended
            later=[x for x in recs[j+1:b] if x['type']=='op' and x['stream']==7 and x['t_start_us']<c['t_end_us']]
            first7=next((x for x in recs[j+1:b] if x['type']=='op' and x['stream']==7),None)
            print(f"r{r} s{k} {name:28s} copy[{c['t_start_us']:.0f},{c['t_end_us']:.0f}] next7start={first7['t_start_us'] if first7 else None} n_s7_before_copy_end={len(later)}")
