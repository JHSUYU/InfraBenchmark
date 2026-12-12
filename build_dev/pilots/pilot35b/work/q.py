from parse import *
from names import names
import json
N=names()
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot35b/app/questions.json'))
R={r:load(r) for r in range(4)}
P={r:pushes(R[r]) for r in range(4)}
def show(r,step,t,nshow=14):
    recs=R[r]; k=N.index(t); i,nxt=P[r][step*82+k]
    C=recs[nxt]
    print(f'--- r{r} s{step} {t} push_seq={recs[i]["seq"]} t_push={recs[i]["t_us"]} next22={C["name"] if C["type"]=="op" else C["type"]} C=[{C.get("t_start_us")},{C.get("t_end_us")}] sub={C.get("t_submit_us")}')
    # preceding stream 7 ops (last 5)
    prev=[x for x in recs[:i] if x['type']=='op' and x['stream']==7][-5:]
    for x in prev: print('   prev', x['seq'],x['name'],x['t_submit_us'],[x['t_start_us'],x['t_end_us']])
    later=[x for x in recs[i+1:] if x['type']=='op' and x['stream'] in (7,22,26)][:nshow]
    for x in later: print('   next', x['seq'],x['stream'],x['name'],x['t_submit_us'],[x['t_start_us'],x['t_end_us']])
import sys
for e in Q['local_gradient']:
    show(e['rank'],e['step'],e['tensor'])
