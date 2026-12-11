import sys,json
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/work')
from parse import *
from model_layout import *
Q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/app/questions.json'))
DATA={}
for r in range(4):
    L=load(r); segs=micro_segments(L); own=owned_order(r)
    for si,seg in enumerate(segs):
        cps,ads=accum_pairs(seg)
        if not cps: continue
        s,m=divmod(si,3)
        for i,n in enumerate(own):
            a=ads[i]
            before=[own[k] for k in range(i+1,len(own)) if cps[k]['t_end_us']<a['t_start_us']]
            inter=[own[k] for k in range(i+1,len(own)) if not(cps[k]['t_end_us']<a['t_start_us'] or cps[k]['t_start_us']>a['t_end_us'])]
            DATA[(r,s,m,n)]=(before,inter)
def show(r,s,t,ms):
    for m in ms:
        v=DATA.get((r,s,m,t))
        print(f"   r{r} s{s}m{m} {t}: ", "no accumulate" if v is None else f"copies finished before add: {v[0]}  intersecting: {v[1]}")
for q in Q['kept']: print('kept',q); show(q['rank'],q['step'],q['tensor'],range(q['micro_batch']+1))
for q in Q['handed_over']: print('handed',q); show(q['rank'],q['step'],q['tensor'],range(3))
for q in Q['applied']:
    print('applied',q)
    for r,_,_ in owners(q['tensor']): show(r,q['step'],q['tensor'],range(3))
