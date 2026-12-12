import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from branch import explore_step
from parse import ORDER
fc=[p for p in ORDER if p.endswith('fc1.weight') or p.endswith('fc2.weight')]
for init in ('A','B'):
    out={}
    for r in range(4):
        for s in range(8):
            o,n=explore_step(r,s,init)
            for k,v in o.items(): out[(r,)+k]=v
    print('== init',init)
    cnt={'W':0,'C':0,'?':0}
    for s in range(8):
        line=[]
        for p in fc:
            vs=[out[(r,s,p)] for r in range(4)]
            loc=''.join(('w' if v=={'wrong'} else 'c' if v=={'correct'} else '?') for v in vs)
            app='W' if any(v=={'wrong'} for v in vs) else ('C' if all(v=={'correct'} for v in vs) else '?')
            cnt[app]+=1
            line.append(f"{p.replace('blocks.','b').replace('.weight','')}:{loc}{app}")
        print(f' s{s} '+' '.join(line))
    print(cnt)
