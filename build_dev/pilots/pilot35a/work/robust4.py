import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim2 import run2, MiB
from events import FB
D=6262080
realA=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]]
Q=[(1,4,'blocks.2.fc1.weight'),(0,5,'blocks.1.fc1.weight'),(2,3,'blocks.2.fc2.weight'),(2,6,'blocks.4.fc1.weight'),(2,5,'blocks.4.fc2.weight'),(0,7,'blocks.1.fc2.weight')]
A=[(2,'blocks.4.fc1.weight'),(1,'blocks.2.fc1.weight'),(1,'blocks.5.fc1.weight'),(4,'blocks.0.fc2.weight'),(6,'blocks.4.fc2.weight')]
for rd in (-20000,-5000,-2000,-1000,-500,0,500,1000,2000,5000,20000,10**9):
    res={r:run2(r,realA,ready_delay=rd) for r in range(4)}
    loc=''.join(res[r][(s,p)][0][0] for r,s,p in Q)
    app=' '.join(''.join(res[r][(s,p)][0][0] for r in range(4)) for s,p in A)
    print(f'{rd:>11} local={loc}  applied={app}')
