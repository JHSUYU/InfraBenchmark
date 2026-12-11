import sys,json
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/work')
from model_layout import *
from analyze import run
Q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/app/questions.json'))
OUT={r:run(r)[0] for r in range(4)}
def comb(sts):
    if 'wrong' in sts: return 'wrong'
    if 'unknown' in sts: return 'unknown'
    return 'correct'
def micro_status(r,s,m,t):
    v=OUT[r].get((s,m,t))
    return v[0] if v else 'correct'   # no accumulate in that micro (step>0 micro 0)
def kept(r,s,m,t):
    return comb([micro_status(r,s,k,t) for k in range(m+1)])
def handed(r,s,t):
    return comb([micro_status(r,s,k,t) for k in range(3)])
def applied(s,t):
    return comb([handed(r,s,t) for r,_,_ in owners(t)])
res={"kept":[],"handed_over":[],"applied":[]}
for q in Q['kept']:
    v=kept(q['rank'],q['step'],q['micro_batch'],q['tensor'])
    det=[(k,micro_status(q['rank'],q['step'],k,q['tensor'])) for k in range(q['micro_batch']+1)]
    print('kept',q,v,det)
    res['kept'].append(dict(q,value=v))
for q in Q['handed_over']:
    v=handed(q['rank'],q['step'],q['tensor'])
    det=[(k,micro_status(q['rank'],q['step'],k,q['tensor'])) for k in range(3)]
    print('handed',q,v,det)
    res['handed_over'].append(dict(q,value=v))
for q in Q['applied']:
    v=applied(q['step'],q['tensor'])
    print('applied',q,v,[(r,handed(r,q['step'],q['tensor'])) for r,_,_ in owners(q['tensor'])])
    res['applied'].append(dict(q,value=v))
json.dump(res,open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/work/computed.json','w'),indent=1)
