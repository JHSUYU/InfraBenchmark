import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse2 import *
po=push_order()
for r in range(4):
    recs,pushes,flushes=analyze(r)
    s7=[d for d in recs if d['type']=='op' and d['stream']==7]
    for j,p in enumerate(pushes):
        if p['copy'] is None: continue
        c=recs[p['copy']]
        name=po[j%82]; step=j//82
        cands=[d for d in s7 if d['t_submit_us']>c['t_submit_us'] and d['t_start_us']<c['t_end_us']]
        if cands:
            print(f"r{r} step{step} {name:28s} copy seq{c['seq']} sub={c['t_submit_us']:.0f} [{c['t_start_us']:.0f},{c['t_end_us']:.0f}] ->", ' | '.join(f"{d['name'][6:]}#{d['seq']}[{d['t_start_us']:.0f},{d['t_end_us']:.0f}]" for d in cands))
