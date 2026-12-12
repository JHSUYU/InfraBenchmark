import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
import sim
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/app/questions.json'))
def answers(**kw):
    R={r:sim.run(r,**kw)[0] for r in range(4)}
    def loc(r,s,t):
        if 'in_proj' in t: return 'correct'
        return R[r][(s,t)][0]
    out=[]
    for q in Q['local_gradient']:
        out.append(loc(q['rank'],q['step'],q['tensor'])[0])
    for q in Q['applied']:
        v=[loc(r,q['step'],q['tensor']) for r in range(4)]
        a='wrong' if 'wrong' in v else ('unknown' if 'unknown' in v else 'correct')
        out.append(a[0]+'('+''.join(x[0] for x in v)+')')
    return out
for kw in [dict(order='AB'),dict(order='AB',noT=True),dict(order='BA',noT=True),dict(order='AB',sbsize=40*1048576),dict(order='BA',sbsize=40*1048576)]:
    print(kw, answers(**kw))
