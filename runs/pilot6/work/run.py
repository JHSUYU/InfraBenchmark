from analyze import *
import json
Q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot6/app/questions.json'))
for q in Q['handed_over']:
    r,s,t=q['rank'],q['step'],q['tensor']
    if s not in R[r].bops or any(s not in R[x].bops for x in range(4)):
        print('HANDED',q,'not_recorded'); continue
    res=handed(r,s,t)
    print('HANDED',q,summarize(res))
    for x in res: print('    ',x)
for q in Q['applied']:
    s,t=q['step'],q['tensor']
    if any(s not in R[x].bops for x in range(4)):
        print('APPLIED',q,'not_recorded'); continue
    res=applied(s,t)
    sts=[x[1] for x in res]
    v='wrong' if 'wrong' in sts else ('unknown' if 'unknown' in sts else 'correct')
    print('APPLIED',q,v)
    for x in res: print('    ',x[0],x[1],x[2][:6])
