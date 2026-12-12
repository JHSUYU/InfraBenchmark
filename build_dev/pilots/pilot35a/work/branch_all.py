import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from branch import explore_step
Q=[(1,4,'blocks.2.fc1.weight'),(0,5,'blocks.1.fc1.weight'),(2,3,'blocks.2.fc2.weight'),(2,6,'blocks.4.fc1.weight'),(2,5,'blocks.4.fc2.weight'),(0,7,'blocks.1.fc2.weight')]
A=[(2,'blocks.4.fc1.weight'),(1,'blocks.2.fc1.weight'),(1,'blocks.5.fc1.weight'),(4,'blocks.0.fc2.weight'),(6,'blocks.4.fc2.weight')]
cache={}
def get(r,s,init):
    if (r,s,init) not in cache: cache[(r,s,init)]=explore_step(r,s,init)
    return cache[(r,s,init)]
for init in ('A','B'):
    print('== init',init)
    for r,s,p in Q:
        out,n=get(r,s,init); print(f'  local r{r} s{s} {p}: {sorted(out[(s,p)])} leaves={n}')
    for s,p in A:
        row=[]
        for r in range(4):
            out,n=get(r,s,init); row.append(('/'.join(sorted(out[(s,p)])),n))
        print(f'  applied s{s} {p}: {row}')
