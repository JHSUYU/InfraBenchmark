import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim import run, MiB
from events import FB
D=6262080
inits={
 'real_A<B': [[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]],
 'real_B<A': [[(20*MiB,'free',None)],[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')]],
 'real_noB': [[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')]],
}
Q=[(1,4,'blocks.2.fc1.weight'),(0,5,'blocks.1.fc1.weight'),(2,3,'blocks.2.fc2.weight'),(2,6,'blocks.4.fc1.weight'),(2,5,'blocks.4.fc2.weight'),(0,7,'blocks.1.fc2.weight')]
A=[(2,'blocks.4.fc1.weight'),(1,'blocks.2.fc1.weight'),(1,'blocks.5.fc1.weight'),(4,'blocks.0.fc2.weight'),(6,'blocks.4.fc2.weight')]
allres={}
for nm,init in inits.items():
    allres[nm]={r:run(r,init) for r in range(4)}
print('local:')
for r,s,p in Q:
    print(f'  r{r} s{s} {p:22s}', ' '.join(allres[nm][r][(s,p)][0][:4] for nm in inits), allres['real_A<B'][r][(s,p)][1])
print('applied (per-rank verdicts):')
for s,p in A:
    print(f'  s{s} {p:22s}', ' | '.join(''.join(allres[nm][r][(s,p)][0][0] for r in range(4)) for nm in inits))
print(list(inits))
