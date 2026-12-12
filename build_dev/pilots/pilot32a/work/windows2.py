import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse2 import *
po=push_order()
BIG=('aten::mm','aten::cat','aten::embedding_dense_backward','aten::add','aten::addmm')
for r in range(4):
    recs,pushes,flushes=analyze(r)
    s7=[d for d in recs if d['type']=='op' and d['stream']==7]
    for j,p in enumerate(pushes):
        if p['copy'] is None: continue
        name=po[j%82]; step=j//82
        if not name.endswith('weight') or 'ln' in name: continue
        c=recs[p['copy']]
        cands=[d for d in s7 if d['t_submit_us']>c['t_submit_us'] and d['t_start_us']<c['t_end_us'] and d['name'] in BIG]
        if cands:
            print(f"r{r} s{step} {name:26s} cp#{c['seq']} sub={c['t_submit_us']:.0f} [{c['t_start_us']:.0f},{c['t_end_us']:.0f}] ->", ' '.join(f"{d['name'][6:]}#{d['seq']}[{d['t_start_us']:.0f},{d['t_end_us']:.0f}]" for d in cands))
