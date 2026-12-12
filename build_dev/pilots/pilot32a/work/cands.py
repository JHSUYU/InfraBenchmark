import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
import events, sim
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/app/questions.json'))
po=events.push_order()
cache={}
def get(r):
    if r not in cache:
        ev,copies,recs,st=events.build(r)
        cache[r]=(ev,copies)
    return cache[r]
def cands(r,s,t):
    ev,copies=get(r)
    tag=f"s{s}.b{t.split('.')[1]}.{'fc1' if 'fc1' in t else 'fc2'}.G"
    cs,ce,cseq,_,_,_=copies[tag]
    tf=[e[0] for e in ev if e[2]=='free' and e[3]['tag']==tag][0]
    out=[]
    for e in ev:
        if e[2]=='alloc' and e[0]>tf and e[3]['w'] is not None and e[3]['w'][0]<ce:
            out.append((e[3]['tag'],e[3]['wseq'],'before' if e[3]['w'][1]<=cs else 'overlap'))
    return (cs,ce,cseq),out
for q in Q['local_gradient']:
    if 'in_proj' in q['tensor']: continue
    print('L',q, cands(q['rank'],q['step'],q['tensor']))
for q in Q['applied']:
    if 'in_proj' in q['tensor']: continue
    for r in range(4):
        print('A',q,r,cands(r,q['step'],q['tensor']))
