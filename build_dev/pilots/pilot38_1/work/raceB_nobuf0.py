import raceB
orig=raceB.reuse_flags
import functools
@functools.lru_cache(None)
def rf(r,k):
    f=list(orig(r,k)); f[0]='yes'; return f
raceB.reuse_flags=rf
import json
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_1/app/questions.json'))
for q in Q['handed_over']:
    r,k,n=q['rank'],q['step'],q['tensor']
    if k<2: continue
    print('B-nobuf0',q, raceB.handedB(r,k,n))
for q in Q['applied']:
    k,n=q['step'],q['tensor']
    if k<2: continue
    s,outs=raceB.appliedB(k,n); print('B-nobuf0',q,s,set(outs))
