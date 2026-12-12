import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from sim import run
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/app/questions.json'))
def answers(order):
    R={r:run(r,order)[0] for r in range(4)}
    def loc(r,s,t):
        if 'in_proj' in t: return 'correct'
        return R[r][(s,t)][0]
    out=[]
    for q in Q['local_gradient']:
        out.append(('L',q['rank'],q['step'],q['tensor'],loc(q['rank'],q['step'],q['tensor'])))
    for q in Q['applied']:
        v=[loc(r,q['step'],q['tensor']) for r in range(4)]
        a='wrong' if 'wrong' in v else ('unknown' if 'unknown' in v else 'correct')
        out.append(('A',q['step'],q['tensor'],a,v))
    return out
for order in ('AB','BA'):
    print(order)
    for o in answers(order): print('  ',o)
