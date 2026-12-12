import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim2 import run2, MiB
from events import FB
D=6262080
realA=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]]
realB=[[(20*MiB,'free',None)],[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')]]
realN=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')]]
V={}
for iname,init in [('A',realA),('B',realB),('N',realN)]:
    for nl in (False,True):
        for rd in (0.0,200.0,-200.0):
            for me in (False,True):
                V[f'{iname}{"L" if nl else "H"}{int(rd)}{"m" if me else ""}']=dict(init=init,newseg_low=nl,ready_delay=rd,m_early=me)
Q=[(1,4,'blocks.2.fc1.weight'),(0,5,'blocks.1.fc1.weight'),(2,3,'blocks.2.fc2.weight'),(2,6,'blocks.4.fc1.weight'),(2,5,'blocks.4.fc2.weight'),(0,7,'blocks.1.fc2.weight')]
A=[(2,'blocks.4.fc1.weight'),(1,'blocks.2.fc1.weight'),(1,'blocks.5.fc1.weight'),(4,'blocks.0.fc2.weight'),(6,'blocks.4.fc2.weight')]
rows={}
for vn,kw in V.items():
    res={r:run2(r,**kw) for r in range(4)}
    loc=''.join(res[r][(s,p)][0][0] for r,s,p in Q)
    app=' '.join(''.join(res[r][(s,p)][0][0] for r in range(4)) for s,p in A)
    print(f'{vn:10s} local={loc}  applied={app}')
