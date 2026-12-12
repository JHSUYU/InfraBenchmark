import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse2 import *
po=push_order()
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/app/questions.json'))
data={r:analyze(r) for r in range(4)}
def info(r,step,tensor):
    recs,pushes,flushes=data[r]
    j=step*82+po.index(tensor)
    p=pushes[j]
    if p['copy'] is None: return None
    c=recs[p['copy']]
    return c
for q in Q['local_gradient']:
    c=info(q['rank'],q['step'],q['tensor'])
    print(q, None if c is None else (c['seq'],c['t_submit_us'],c['t_start_us'],c['t_end_us']))
for q in Q['applied']:
    for r in range(4):
        c=info(r,q['step'],q['tensor'])
        print(q, r, None if c is None else (c['seq'],c['t_submit_us'],c['t_start_us'],c['t_end_us']))
