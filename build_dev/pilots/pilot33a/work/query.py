import json
from sim import *
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot33a/app/questions.json'))
def vname(t):
    k=t.split('.')[1]
    if t.endswith('fc1.weight'): return f'G_fc1_{k}'
    if t.endswith('fc2.weight'): return f'G_fc2_{k}'
    return None
def evaluate(results):
    R={(x['rank'],x['step'],x['victim']):x for x in results}
    lg=[]
    for q in Q['local_gradient']:
        v=vname(q['tensor'])
        if v is None: lg.append((q,'correct',None)); continue
        x=R[(q['rank'],q['step'],v)]; lg.append((q,x['verdict'],x))
    ap=[]
    for q in Q['applied']:
        v=vname(q['tensor'])
        if v is None: ap.append((q,'correct',None)); continue
        vs=[R[(r,q['step'],v)]['verdict'] for r in range(4)]
        verdict='wrong' if 'wrong' in vs else ('unknown' if 'unknown' in vs else 'correct')
        ap.append((q,verdict,vs))
    return lg,ap
if __name__=='__main__':
    import sys
    datas=[build(r) for r in range(4)]
    for label,kw in [('S1 lower',dict(s1_lower=True)),('S1 higher',dict(s1_lower=False))]:
        res=[]
        for r in range(4): res+=run(r,data=datas[r],**kw)
        lg,ap=evaluate(res)
        print('==',label)
        for q,v,x in lg: print(' LG',q['rank'],q['step'],q['tensor'],v, x and (x['copy'],x['writers'][:1]))
        for q,v,vs in ap: print(' AP',q['step'],q['tensor'],v,vs)
